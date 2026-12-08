"""
第3步：训练 NMR 对比分子表示
"""

import sys
import os
import argparse
import time
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from src.contrastive_model import NMRMolCLR
from src.dataset import create_dataloader
from src.utils import compute_retrieval_metrics, save_training_log, count_parameters


def train_one_epoch(model, loader, optimizer, scheduler, device, log_every, scaler, use_amp):
    model.train()
    if model.freeze_mol:
        model.mol_encoder.eval()

    total_loss = 0.0
    num_batches = 0
    nan_count = 0
    consecutive_nan = 0

    for step, (nmr_batch, mol_batch) in enumerate(loader):
        nmr_batch = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in nmr_batch.items()
        }
        mol_batch = mol_batch.to(device)

        optimizer.zero_grad(set_to_none=True)

        # ===== 前向 =====
        try:
            with torch.cuda.amp.autocast(enabled=use_amp):
                output = model(nmr_batch, mol_batch)
                loss = output['loss']
        except RuntimeError as e:
            nan_count += 1
            consecutive_nan += 1
            if nan_count <= 10:
                print(f"    ⚠️ Step {step}: 前向异常: {e}")
            optimizer.zero_grad(set_to_none=True)

            if consecutive_nan >= 50:
                print(f"    ❌ 连续 {consecutive_nan} 个 step 异常，提前终止本 epoch")
                break
            continue

        # ===== 检查 loss =====
        if torch.isnan(loss) or torch.isinf(loss):
            nan_count += 1
            consecutive_nan += 1
            if nan_count <= 10:
                print(f"    ⚠️ Step {step}: Loss={loss.item()}, 跳过")
            optimizer.zero_grad(set_to_none=True)

            if consecutive_nan >= 50:
                print(f"    ❌ 连续 {consecutive_nan} 个 step Loss 异常，提前终止本 epoch")
                break
            continue

        # ===== 反向 =====
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        # ===== 检查梯度 =====
        trainable_params = [
            p for p in model.parameters()
            if p.requires_grad and p.grad is not None
        ]

        if len(trainable_params) > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, Config.GRAD_CLIP)

            if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                nan_count += 1
                consecutive_nan += 1
                if nan_count <= 10:
                    print(f"    ⚠️ Step {step}: 梯度 norm={grad_norm.item()}, 跳过")
                optimizer.zero_grad(set_to_none=True)
                scaler.update()

                if consecutive_nan >= 50:
                    print(f"    ❌ 连续 {consecutive_nan} 个 step 梯度异常，提前终止本 epoch")
                    break
                continue

        # ===== 参数更新 =====
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item()
        num_batches += 1
        consecutive_nan = 0

        # ===== 日志 =====
        if step % log_every == 0:
            lr = optimizer.param_groups[0]['lr']
            nan_info = f" | NaN: {nan_count}" if nan_count > 0 else ""
            print(f"    Step {step:5d} | Loss: {loss.item():.4f} | "
                  f"Temp: {output['temperature']:.4f} | LR: {lr:.2e}{nan_info}")

    total_steps = len(loader)
    if nan_count > 0:
        print(f"  本 epoch NaN/跳过: {nan_count}/{total_steps} ({nan_count / total_steps * 100:.1f}%)")

    return total_loss / max(num_batches, 1)


@torch.no_grad()
def evaluate(model, loader, device, use_amp, max_batches=100):
    model.eval()
    total_loss = 0.0
    num_batches = 0
    all_z_nmr, all_z_mol = [], []

    for i, (nmr_batch, mol_batch) in enumerate(loader):
        if i >= max_batches:
            break

        nmr_batch = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in nmr_batch.items()
        }
        mol_batch = mol_batch.to(device)

        try:
            with torch.cuda.amp.autocast(enabled=use_amp):
                output = model(nmr_batch, mol_batch)

            if not torch.isnan(output['loss']) and not torch.isinf(output['loss']):
                total_loss += output['loss'].item()
                num_batches += 1
                all_z_nmr.append(output['z_nmr'].float().cpu())
                all_z_mol.append(output['z_mol'].float().cpu())

        except RuntimeError:
            continue

    avg_loss = total_loss / max(num_batches, 1)

    if len(all_z_nmr) > 0:
        all_z_nmr = torch.cat(all_z_nmr, dim=0)
        all_z_mol = torch.cat(all_z_mol, dim=0)
        metrics = compute_retrieval_metrics(all_z_nmr, all_z_mol, ks=[1, 5, 10])
    else:
        metrics = {'top1': 0.0, 'top5': 0.0, 'top10': 0.0}

    metrics['loss'] = avg_loss
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--no-pretrain', action='store_true')
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--fresh', action='store_true')
    parser.add_argument('--no-amp', action='store_true', help='禁用 AMP')
    args = parser.parse_args()

    os.makedirs(Config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(Config.OUTPUT_DIR, exist_ok=True)

    device = torch.device(Config.DEVICE if torch.cuda.is_available() else 'cpu')
    use_amp = (device.type == 'cuda') and (not args.no_amp)
    print(f"设备: {device}, AMP: {use_amp}")

    max_samples = 1000 if args.debug else None
    batch_size = 32 if args.debug else Config.BATCH_SIZE
    num_epochs = 3 if args.debug else Config.NUM_EPOCHS

    use_pretrain = not args.no_pretrain
    if use_pretrain and not os.path.exists(Config.MOL_PRETRAIN_BEST_PATH):
        print(f"未找到预训练分子编码器: {Config.MOL_PRETRAIN_BEST_PATH}")
        print("将使用随机初始化分子编码器")
        use_pretrain = False

    print("\n" + "=" * 60)
    print("第3步：训练 NMR 对比学习编码器")
    if use_pretrain:
        print(" 使用预训练并冻结分子编码器")
    else:
        print(" 不使用预训练，联合训练")
    print(f" AMP: {'开启' if use_amp else '关闭'}")
    print("=" * 60)

    train_loader = create_dataloader(
        Config.TRAIN_PATH, batch_size=batch_size,
        shuffle=True, num_workers=0,
        max_samples=max_samples
    )
    val_loader = create_dataloader(
        Config.VAL_PATH, batch_size=batch_size,
        shuffle=False, num_workers=0,
        max_samples=max_samples
    )

    print("\n创建模型...")
    model = NMRMolCLR(
        d_model=Config.D_MODEL,
        proj_dim=Config.PROJ_DIM,
        mol_hidden_dim=Config.MOL_HIDDEN_DIM,
        mol_num_layers=Config.MOL_NUM_LAYERS,
        temperature=Config.TEMPERATURE,
        learnable_temp=Config.LEARNABLE_TEMP,
        modality_dropout=Config.MODALITY_DROPOUT,
        num_encoder_layers=Config.NUM_ENCODER_LAYERS,
        nhead=Config.NHEAD,
        num_rbf_centers=Config.NUM_RBF_CENTERS,
        freeze_mol_encoder=use_pretrain,
        symmetric_loss=not use_pretrain,
    ).to(device)

    if use_pretrain:
        model.load_pretrained_mol_encoder(Config.MOL_PRETRAIN_BEST_PATH)

    nmr_params = count_parameters(model.nmr_encoder)
    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  NMR Encoder 参数: {nmr_params:,}")
    print(f"  可训练参数: {total_trainable:,}")

    lr = Config.LEARNING_RATE

    if use_pretrain:
        trainable_params = model.get_trainable_params()
    else:
        trainable_params = model.parameters()

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=lr,
        weight_decay=Config.WEIGHT_DECAY
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    total_steps = num_epochs * len(train_loader)
    warmup_steps = min(500, max(50, total_steps // 10))

    def lr_lambda(step):
        if step < warmup_steps:
            return 0.1 + 0.9 * step / warmup_steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return max(0.01, 0.5 * (1 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ===== 恢复训练 =====
    start_epoch = 0
    best_val_loss = float('inf')
    training_log = []
    global_step = 0

    resume_path = None
    if not args.fresh:
        if args.resume and os.path.exists(args.resume):
            resume_path = args.resume
        elif os.path.exists(Config.LAST_MODEL_PATH):
            resume_path = Config.LAST_MODEL_PATH

    if resume_path:
        print(f"\n恢复 checkpoint: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])

        if 'optimizer_state_dict' in ckpt:
            try:
                optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            except Exception:
                print("  ⚠️ 优化器状态加载失败，重新初始化优化器")

        if use_amp and 'scaler_state_dict' in ckpt and ckpt.get('scaler_state_dict') is not None:
            try:
                scaler.load_state_dict(ckpt['scaler_state_dict'])
            except Exception:
                print("  ⚠️ scaler 状态加载失败，重新初始化 scaler")

        start_epoch = ckpt.get('epoch', 0)
        best_val_loss = ckpt.get('best_val_loss', ckpt.get('val_loss', float('inf')))
        global_step = ckpt.get('global_step', start_epoch * len(train_loader))
        training_log = ckpt.get('training_log', [])

        for _ in range(global_step):
            scheduler.step()

        print(f"  从 Epoch {start_epoch + 1} 开始继续训练")
        print(f"  当前 best_val_loss = {best_val_loss:.4f}")
    else:
        if args.fresh:
            print("\n使用 --fresh，从头开始训练")
        else:
            print("\n未找到 checkpoint，从头开始训练")

    print(f"\n训练配置:")
    print(f"  LR: {lr}")
    print(f"  Warmup steps: {warmup_steps}")
    print(f"  Step 0 LR: {lr * lr_lambda(0):.2e}")
    print(f"  Step {warmup_steps} LR: {lr * lr_lambda(warmup_steps):.2e}")
    print(f"  总 steps: {total_steps}")
    print(f"  Temperature: {Config.TEMPERATURE}")
    print(f"  Learnable Temp: {Config.LEARNABLE_TEMP}")
    print(f"  Modality Dropout: {Config.MODALITY_DROPOUT}")

    remaining = num_epochs - start_epoch
    if remaining <= 0:
        print(f"训练已完成，共 {num_epochs} epoch")
        return

    print(f"\n开始训练: 第 {start_epoch + 1} → {num_epochs} epoch")

    for epoch in range(start_epoch, num_epochs):
        epoch_start = time.time()
        print(f"\n--- Epoch {epoch + 1}/{num_epochs} ---")

        train_loss = train_one_epoch(
            model, train_loader, optimizer, scheduler,
            device, Config.LOG_EVERY_STEPS, scaler, use_amp
        )

        val_metrics = evaluate(model, val_loader, device, use_amp, max_batches=100)
        epoch_time = time.time() - epoch_start
        global_step = (epoch + 1) * len(train_loader)

        log_entry = {
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_metrics['loss'],
            'val_top1': val_metrics['top1'],
            'val_top5': val_metrics['top5'],
            'val_top10': val_metrics['top10'],
            'time_seconds': epoch_time,
        }
        training_log.append(log_entry)
        save_training_log(training_log, Config.LOG_PATH)

        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss:   {val_metrics['loss']:.4f}")
        print(f"  Val Top-1:  {val_metrics['top1']:.4f}")
        print(f"  Val Top-5:  {val_metrics['top5']:.4f}")
        print(f"  Val Top-10: {val_metrics['top10']:.4f}")
        print(f"  Time: {epoch_time:.1f}s")

        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'val_loss': val_metrics['loss'],
                'val_top1': val_metrics['top1'],
                'config': {
                    'd_model': Config.D_MODEL,
                    'proj_dim': Config.PROJ_DIM,
                    'nhead': Config.NHEAD,
                    'num_encoder_layers': Config.NUM_ENCODER_LAYERS,
                    'num_rbf_centers': Config.NUM_RBF_CENTERS,
                    'mol_hidden_dim': Config.MOL_HIDDEN_DIM,
                    'mol_num_layers': Config.MOL_NUM_LAYERS,
                    'freeze_mol_encoder': use_pretrain,
                }
            }, Config.BEST_MODEL_PATH)
            print(f"  ★ 保存最佳模型 → {Config.BEST_MODEL_PATH}")

        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scaler_state_dict': scaler.state_dict() if use_amp else None,
            'best_val_loss': best_val_loss,
            'global_step': global_step,
            'training_log': training_log,
        }, Config.LAST_MODEL_PATH)

    print("\n" + "=" * 60)
    print("训练完成")
    print(f"最佳模型: {Config.BEST_MODEL_PATH}")
    print(f"训练日志: {Config.LOG_PATH}")
    print("下一步: python scripts/extract_nmr_encoder.py")
    print("=" * 60)


if __name__ == '__main__':
    main()