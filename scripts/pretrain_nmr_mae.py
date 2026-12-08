"""
NMR-Encoder 自监督预训练脚本（NMRBridge蒸馏就绪版）

功能：
1. 从 train.jsonl / val.jsonl 读取 NMR 数据
2. 训练 NMR-MAE（encoder + decoder）
3. 保存最优完整模型
4. 单独保存最优 encoder（后续作为 frozen NMR teacher 使用）

运行方式：
    python scripts/pretrain_nmr_mae.py
    python scripts/pretrain_nmr_mae.py --debug
    python scripts/pretrain_nmr_mae.py --resume checkpoint/nmr_mae/last_nmr_mae.pt
"""

import os
import sys
import time
import json
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from src.nmr_tokenizer import collate_tokens
from src.nmr_mae_dataset import NMRMAEDataset
from src.nmr_mae_model import NMRMAE


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def create_loader(path, batch_size, shuffle, num_workers, max_samples=None):
    dataset = NMRMAEDataset(path, max_samples=max_samples)

    def collate_fn(batch):
        return collate_tokens(batch, max_tokens=Config.NMR_MAE_MAX_TOKENS)

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=shuffle,
        persistent_workers=(num_workers > 0),
    )


def move_batch_to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_one_epoch(model, loader, optimizer, scheduler, scaler, device, use_amp):
    model.train()

    total_loss = 0.0
    total_mask = 0.0
    total_restore = 0.0
    total_mod = 0.0
    n = 0
    nan_count = 0

    for step, batch in enumerate(loader):
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad()

        try:
            with torch.cuda.amp.autocast(enabled=use_amp):
                output = model(batch)
                loss = output['loss']
        except RuntimeError as e:
            print(f"  [!] Step {step} 前向失败: {e}")
            optimizer.zero_grad()
            nan_count += 1
            continue

        if torch.isnan(loss) or torch.isinf(loss):
            if nan_count < 10:
                print(f"  [!] Step {step}: loss is nan/inf, skip")
            nan_count += 1
            optimizer.zero_grad()
            continue

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), Config.NMR_MAE_GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += output['loss'].item()
        total_mask += output['loss_mask_attr'].item()
        total_restore += output['loss_restore_attr'].item()
        total_mod += output['loss_modality'].item()
        n += 1

        if step % Config.LOG_EVERY_STEPS == 0:
            lr = optimizer.param_groups[0]['lr']
            gpu_str = ""
            if torch.cuda.is_available():
                gpu_mem = torch.cuda.max_memory_allocated() / 1024**3
                gpu_str = f" | GPU: {gpu_mem:.1f}GB"
            print(
                f"  Step {step:5d} | "
                f"Loss: {output['loss'].item():.4f} | "
                f"Mask: {output['loss_mask_attr'].item():.4f} | "
                f"Restore: {output['loss_restore_attr'].item():.4f} | "
                f"Mod: {output['loss_modality'].item():.4f} | "
                f"MR: {output['mask_ratio_actual'].item():.2f} | "
                f"LR: {lr:.2e}{gpu_str}"
            )

    n = max(n, 1)
    return {
        'loss': total_loss / n,
        'mask_loss': total_mask / n,
        'restore_loss': total_restore / n,
        'mod_loss': total_mod / n,
        'nan_count': nan_count,
    }


@torch.no_grad()
def evaluate(model, loader, device, use_amp):
    model.eval()

    total_loss = 0.0
    total_mask = 0.0
    total_restore = 0.0
    total_mod = 0.0
    n = 0

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        try:
            with torch.cuda.amp.autocast(enabled=use_amp):
                output = model(batch)
        except RuntimeError:
            continue

        if not torch.isnan(output['loss']) and not torch.isinf(output['loss']):
            total_loss += output['loss'].item()
            total_mask += output['loss_mask_attr'].item()
            total_restore += output['loss_restore_attr'].item()
            total_mod += output['loss_modality'].item()
            n += 1

    n = max(n, 1)
    return {
        'loss': total_loss / n,
        'mask_loss': total_mask / n,
        'restore_loss': total_restore / n,
        'mod_loss': total_mod / n,
    }


def build_model(device):
    model = NMRMAE(
        d_model=Config.NMR_MAE_D_MODEL,
        nhead=Config.NMR_MAE_NHEAD,
        encoder_layers=Config.NMR_MAE_ENCODER_LAYERS,
        decoder_layers=Config.NMR_MAE_DECODER_LAYERS,
        num_rbf=Config.NMR_MAE_NUM_RBF,
        max_tokens=Config.NMR_MAE_MAX_TOKENS,
        mask_ratio=Config.NMR_MAE_MASK_RATIO,
        dropout=Config.NMR_MAE_DROPOUT,
        lambda_mask=Config.NMR_MAE_LAMBDA_MASK,
        lambda_restore=Config.NMR_MAE_LAMBDA_RESTORE,
        lambda_modality=Config.NMR_MAE_LAMBDA_MODALITY,
    ).to(device)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--debug', action='store_true', help='调试模式')
    parser.add_argument('--resume', type=str, default=None, help='恢复训练checkpoint路径')
    parser.add_argument('--fresh', action='store_true', help='忽略已有checkpoint，从头训练')
    args = parser.parse_args()

    os.makedirs(Config.NMR_MAE_DIR, exist_ok=True)

    device = torch.device(Config.DEVICE if torch.cuda.is_available() else 'cpu')
    use_amp = (device.type == 'cuda')
    print(f"设备: {device}, AMP: {use_amp}")

    if args.debug:
        max_samples = 2000
        batch_size = 32
        num_epochs = 5
        num_workers = 0
    else:
        max_samples = None
        batch_size = Config.NMR_MAE_BATCH_SIZE
        num_epochs = Config.NMR_MAE_NUM_EPOCHS
        num_workers = Config.NUM_WORKERS

    print("\n" + "=" * 60)
    print("NMR-Encoder 自监督预训练（最终可落地版）")
    print("=" * 60)
    print(f"Train path: {Config.TRAIN_PATH}")
    print(f"Val path:   {Config.VAL_PATH}")
    print(f"Output dir: {Config.NMR_MAE_DIR}")
    print(f"Debug:      {args.debug}")
    print("=" * 60)

    # 1. Data
    train_loader = create_loader(
        Config.TRAIN_PATH,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        max_samples=max_samples
    )
    val_loader = create_loader(
        Config.VAL_PATH,
        batch_size=batch_size,
        shuffle=False,
        num_workers=min(num_workers, 4),
        max_samples=max_samples
    )

    print(f"训练集样本数: {len(train_loader.dataset)}")
    print(f"验证集样本数: {len(val_loader.dataset)}")
    print(f"训练 batches/epoch: {len(train_loader)}")

    # 2. Model
    model = build_model(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = count_parameters(model)
    encoder_params = sum(p.numel() for p in model.encoder.parameters())
    decoder_params = sum(p.numel() for p in model.decoder.parameters())

    print("\n模型参数:")
    print(f"  总参数量:       {total_params:,}")
    print(f"  可训练参数量:   {trainable_params:,}")
    print(f"  Encoder参数量: {encoder_params:,}")
    print(f"  Decoder参数量: {decoder_params:,}")
    print(f"  d_model:       {Config.NMR_MAE_D_MODEL}")
    print(f"  Encoder层数:   {Config.NMR_MAE_ENCODER_LAYERS}")
    print(f"  Decoder层数:   {Config.NMR_MAE_DECODER_LAYERS}")
    print(f"  Mask ratio:    {Config.NMR_MAE_MASK_RATIO}")

    # 3. Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=Config.NMR_MAE_LR,
        weight_decay=Config.NMR_MAE_WEIGHT_DECAY,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    total_steps = num_epochs * len(train_loader)
    warmup_steps = Config.NMR_MAE_WARMUP_EPOCHS * len(train_loader)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # 4. Resume
    start_epoch = 0
    best_val_loss = float('inf')
    training_log = []

    resume_path = None
    if not args.fresh:
        if args.resume and os.path.exists(args.resume):
            resume_path = args.resume
        elif os.path.exists(Config.NMR_MAE_LAST_MODEL_PATH):
            resume_path = Config.NMR_MAE_LAST_MODEL_PATH

    if resume_path:
        print(f"\n恢复训练: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        if 'optimizer_state_dict' in ckpt:
            try:
                optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            except Exception:
                print("  [!] 优化器状态加载失败，忽略")
        start_epoch = ckpt.get('epoch', 0)
        best_val_loss = ckpt.get('best_val_loss', float('inf'))
        training_log = ckpt.get('training_log', [])

        global_step = start_epoch * len(train_loader)
        for _ in range(global_step):
            scheduler.step()

        print(f"  从 epoch {start_epoch + 1} 继续训练")
        print(f"  当前 best_val_loss = {best_val_loss:.4f}")
    else:
        if args.fresh:
            print("\n使用 --fresh，从头训练")
        else:
            print("\n未找到可恢复的checkpoint，从头训练")

    # 5. Train
    remaining = num_epochs - start_epoch
    if remaining <= 0:
        print(f"\n训练已完成 {num_epochs} 个 epoch，无需继续")
        return

    print(f"\n开始训练: epoch {start_epoch + 1} → {num_epochs}")
    print(f"总 steps: {total_steps}")
    print(f"warmup steps: {warmup_steps}")

    for epoch in range(start_epoch, num_epochs):
        epoch_start = time.time()
        print(f"\n--- Epoch {epoch + 1}/{num_epochs} ---")

        train_metrics = train_one_epoch(
            model, train_loader, optimizer, scheduler, scaler, device, use_amp
        )
        val_metrics = evaluate(
            model, val_loader, device, use_amp
        )

        epoch_time = time.time() - epoch_start

        log_entry = {
            'epoch': epoch + 1,
            'train_loss': train_metrics['loss'],
            'train_mask_loss': train_metrics['mask_loss'],
            'train_restore_loss': train_metrics['restore_loss'],
            'train_mod_loss': train_metrics['mod_loss'],
            'train_nan_count': train_metrics['nan_count'],
            'val_loss': val_metrics['loss'],
            'val_mask_loss': val_metrics['mask_loss'],
            'val_restore_loss': val_metrics['restore_loss'],
            'val_mod_loss': val_metrics['mod_loss'],
            'time_seconds': epoch_time,
            'lr': optimizer.param_groups[0]['lr'],
        }
        training_log.append(log_entry)
        save_json(training_log, Config.NMR_MAE_LOG_PATH)

        print(
            f"Train Loss: {train_metrics['loss']:.4f} "
            f"(Mask: {train_metrics['mask_loss']:.4f}, "
            f"Restore: {train_metrics['restore_loss']:.4f}, "
            f"Mod: {train_metrics['mod_loss']:.4f})"
        )
        print(
            f"Val   Loss: {val_metrics['loss']:.4f} "
            f"(Mask: {val_metrics['mask_loss']:.4f}, "
            f"Restore: {val_metrics['restore_loss']:.4f}, "
            f"Mod: {val_metrics['mod_loss']:.4f})"
        )
        print(f"Time: {epoch_time:.1f}s")

        # Save best
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']

            # 1) 完整模型
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'val_loss': val_metrics['loss'],
                'config': {
                    'd_model': Config.NMR_MAE_D_MODEL,
                    'nhead': Config.NMR_MAE_NHEAD,
                    'encoder_layers': Config.NMR_MAE_ENCODER_LAYERS,
                    'decoder_layers': Config.NMR_MAE_DECODER_LAYERS,
                    'num_rbf': Config.NMR_MAE_NUM_RBF,
                    'max_tokens': Config.NMR_MAE_MAX_TOKENS,
                    'mask_ratio': Config.NMR_MAE_MASK_RATIO,
                    'dropout': Config.NMR_MAE_DROPOUT,
                },
            }, Config.NMR_MAE_BEST_MODEL_PATH)

            # 2) 单独保存 encoder（后续蒸馏直接调用）
            torch.save({
                'epoch': epoch + 1,
                'encoder_state_dict': model.encoder.state_dict(),
                'val_loss': val_metrics['loss'],
                'config': {
                    'd_model': Config.NMR_MAE_D_MODEL,
                    'nhead': Config.NMR_MAE_NHEAD,
                    'encoder_layers': Config.NMR_MAE_ENCODER_LAYERS,
                    'num_rbf': Config.NMR_MAE_NUM_RBF,
                    'max_tokens': Config.NMR_MAE_MAX_TOKENS,
                    'dropout': Config.NMR_MAE_DROPOUT,
                },
                'tokenizer_meta': {
                    'num_modalities': 5,
                    'token_attr_dim': 2,
                    'modality_mapping': {
                        'c13': 0,
                        'h1': 1,
                        'hc': 2,
                        'hh': 3,
                        'hmbc': 4,
                    }
                },
                'usage': {
                    'teacher_api': [
                        'get_global_feature',
                        'get_modality_features',
                        'extract_features'
                    ],
                    'distillation_style': 'NMRBridge cross-modal distillation ready'
                }
            }, Config.NMR_MAE_BEST_ENCODER_PATH)

            print(f"★ 最优模型已保存")
            print(f"  完整模型: {Config.NMR_MAE_BEST_MODEL_PATH}")
            print(f"  Encoder:  {Config.NMR_MAE_BEST_ENCODER_PATH}")

        # Save last
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_loss': best_val_loss,
            'training_log': training_log,
        }, Config.NMR_MAE_LAST_MODEL_PATH)

    # 6. Finish
    total_time = sum(x['time_seconds'] for x in training_log)
    print("\n" + "=" * 60)
    print("NMR-Encoder 预训练完成")
    print(f"最优 Encoder: {Config.NMR_MAE_BEST_ENCODER_PATH}")
    print(f"最优 Val Loss: {best_val_loss:.4f}")
    print(f"总耗时: {total_time:.0f}s ({total_time/60:.1f} min)")
    print("=" * 60)

    print("\n后续 NMRBridge蒸馏调用示例:")
    print("------------------------------------------------------------")
    print("from src.nmr_mae_model import NMRMAEEncoder")
    print(
        f"teacher = NMRMAEEncoder("
        f"d_model={Config.NMR_MAE_D_MODEL}, "
        f"nhead={Config.NMR_MAE_NHEAD}, "
        f"num_layers={Config.NMR_MAE_ENCODER_LAYERS}, "
        f"num_rbf={Config.NMR_MAE_NUM_RBF}, "
        f"max_tokens={Config.NMR_MAE_MAX_TOKENS}, "
        f"dropout={Config.NMR_MAE_DROPOUT})"
    )
    print(f"ckpt = torch.load('{Config.NMR_MAE_BEST_ENCODER_PATH}', map_location='cpu')")
    print("teacher.load_state_dict(ckpt['encoder_state_dict'])")
    print("teacher.eval()")
    print("for p in teacher.parameters():")
    print("    p.requires_grad = False")
    print("")
    print("feat_dict = teacher.extract_features(token_attrs, modality_ids, token_mask)")
    print("z_global = feat_dict['global_feat']          # (B, d_model)")
    print("z_c13 = feat_dict['modality_feat']['c13']   # (B, d_model)")
    print("z_h1 = feat_dict['modality_feat']['h1']     # (B, d_model)")
    print("------------------------------------------------------------")


if __name__ == '__main__':
    main()