"""
第2b步：分子图编码器预训练（加速版）

加速优化：
1. AMP混合精度训练（提速2-3倍，显存减少~30%）
2. 数据预缓存（首次解析后保存.pt，后续秒加载）
3. 缩小解码器（config中已修改，减少解码器计算量）

支持断点续训：
    自动检测上次训练的checkpoint，从断点继续
    手动指定：--resume checkpoints/mol_pretrain/last_diffae.pt
    强制从头：--fresh

运行方式（默认使用Diff-AE）：
    python scripts/pretrain_graph_encoder.py

使用GraphCL：
    python scripts/pretrain_graph_encoder.py --method graphcl

快速调试：
    python scripts/pretrain_graph_encoder.py --debug

从头训练（忽略已有checkpoint）：
    python scripts/pretrain_graph_encoder.py --fresh

输出文件：
    checkpoints/mol_pretrain/best_mol_encoder.pt
    checkpoints/mol_pretrain/best_graph_decoder.pt  (仅Diff-AE)
"""

import sys
import os
import argparse
import time
import torch
import torch.nn.functional as F
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from src.mol_encoder import MolecularGraphEncoder
from src.utils import save_training_log, count_parameters


def _find_resume_path(args, method):
    """
    确定要加载的checkpoint路径
    
    优先级：
    1. --fresh → 不加载任何checkpoint
    2. --resume xxx.pt → 加载指定路径
    3. 自动检测 Config.MOL_PRETRAIN_LAST_PATH
    """
    
    if args.resume:
        if os.path.exists(args.resume):
            return args.resume
        else:
            print(f"  ⚠️ 指定的checkpoint不存在: {args.resume}")
            return None
    
    # 自动检测
    if os.path.exists(Config.MOL_PRETRAIN_LAST_PATH):
        return Config.MOL_PRETRAIN_LAST_PATH
    
    return None


def _load_checkpoint(resume_path, model, optimizer, scaler, scheduler,
                     device, use_amp, expected_method):
    """
    加载checkpoint，恢复所有训练状态
    
    Returns:
        start_epoch, best_val_loss, training_log, global_step
    """
    print(f"\n{'=' * 60}")
    print(f"加载checkpoint: {resume_path}")
    checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
    
    # 检查方法是否匹配
    ckpt_config = checkpoint.get('config', {})
    ckpt_method = ckpt_config.get('method', 'unknown')
    if ckpt_method != expected_method:
        print(f"  ⚠️ Checkpoint方法为 '{ckpt_method}'，当前为 '{expected_method}'")
        print(f"  跳过checkpoint，从头训练")
        print(f"{'=' * 60}")
        return 0, float('inf'), [], 0
    
    # 加载模型权重
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"  ✓ 模型权重已加载")
    else:
        print(f"  ⚠️ checkpoint中无model_state_dict，从头训练")
        return 0, float('inf'), [], 0
    
    # 加载优化器状态
    if 'optimizer_state_dict' in checkpoint:
        try:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print(f"  ✓ 优化器状态已加载")
        except Exception as e:
            print(f"  ⚠️ 优化器状态加载失败({e})，使用新优化器")
    
    # 加载AMP scaler状态
    if use_amp and 'scaler_state_dict' in checkpoint and checkpoint['scaler_state_dict']:
        try:
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
            print(f"  ✓ AMP Scaler状态已加载")
        except Exception:
            print(f"  ⚠️ Scaler状态加载失败，使用新scaler")
    
    # 恢复训练进度
    start_epoch = checkpoint.get('epoch', 0)
    best_val_loss = checkpoint.get('best_val_loss', float('inf'))
    global_step = checkpoint.get('global_step', 0)
    training_log = checkpoint.get('training_log', [])
    
    # 恢复scheduler：快进到正确的step
    if global_step > 0:
        for _ in range(global_step):
            scheduler.step()
        print(f"  ✓ 学习率调度器已恢复 (step={global_step})")
    
    current_lr = optimizer.param_groups[0]['lr']
    print(f"  从 Epoch {start_epoch + 1} 继续训练")
    print(f"  当前最佳 Val Loss: {best_val_loss:.4f}")
    print(f"  当前学习率: {current_lr:.2e}")
    print(f"  已有训练日志: {len(training_log)} 条")
    print(f"{'=' * 60}")
    
    return start_epoch, best_val_loss, training_log, global_step


def train_diffae(args):
    """使用Diff-AE训练（论文方式，AMP加速版，支持断点续训）"""
    from src.diff_ae import DiffAE
    from src.mol_pretrain import MolGraphDiffAEDataset, diff_ae_collate_fn

    device = torch.device(Config.DEVICE if torch.cuda.is_available() else 'cpu')
    use_amp = (device.type == 'cuda')
    
    print(f"设备: {device}")
    print(f"AMP混合精度: {'启用' if use_amp else '禁用（仅GPU可用）'}")
    
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")

    # 调试模式参数
    if args.debug:
        max_samples = 2000
        batch_size = 8
        accum_steps = 1
        num_epochs = 3
    else:
        max_samples = None
        batch_size = Config.MOL_PRETRAIN_BATCH_SIZE
        accum_steps = Config.MOL_PRETRAIN_ACCUMULATION
        num_epochs = Config.MOL_PRETRAIN_EPOCHS

    effective_batch = batch_size * accum_steps

    # ========== 1. 加载数据 ==========
    print("\n" + "=" * 60)
    print("第2b步：分子图编码器预训练 (Diff-AE, 加速版)")
    print(f"  实际 batch_size:  {batch_size}")
    print(f"  梯度累积步数:      {accum_steps}")
    print(f"  等效 batch_size:  {effective_batch}")
    print(f"  编码器 hidden_dim: {Config.MOL_HIDDEN_DIM} (与后续对比学习一致)")
    print(f"  解码器 hidden_dim: {Config.DIFFAE_DECODER_HIDDEN_DIM} (仅预训练用)")
    print(f"  max_nodes:         {Config.DIFFAE_MAX_NODES}")
    print(f"  AMP混合精度:       {'是' if use_amp else '否'}")
    print("=" * 60)

    train_dataset = MolGraphDiffAEDataset(Config.TRAIN_PATH, max_samples=max_samples)
    val_dataset = MolGraphDiffAEDataset(Config.VAL_PATH, max_samples=max_samples)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=diff_ae_collate_fn,
        num_workers=Config.NUM_WORKERS, pin_memory=True,
        drop_last=True,
        persistent_workers=(Config.NUM_WORKERS > 0),
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=diff_ae_collate_fn,
        num_workers=min(Config.NUM_WORKERS, 4), pin_memory=True,
        persistent_workers=(min(Config.NUM_WORKERS, 4) > 0),
    )

    print(f"  训练集: {len(train_dataset)} 样本, {len(train_loader)} batches/epoch")
    print(f"  验证集: {len(val_dataset)} 样本")

    # ========== 2. 创建模型 ==========
    model = DiffAE(
        encoder_hidden_dim=Config.MOL_HIDDEN_DIM,
        encoder_num_layers=Config.MOL_NUM_LAYERS,
        encoder_proj_dim=Config.PROJ_DIM,
        encoder_num_heads=Config.MOL_NUM_HEADS,
        decoder_hidden_dim=Config.DIFFAE_DECODER_HIDDEN_DIM,
        decoder_num_layers=Config.DIFFAE_DECODER_LAYERS,
        decoder_num_heads=Config.DIFFAE_DECODER_HEADS,
        num_timesteps=Config.DIFFAE_NUM_TIMESTEPS,
        max_nodes=Config.DIFFAE_MAX_NODES,
        edge_loss_weight=Config.DIFFAE_NMRBridgeE_LOSS_WEIGHT,
        use_gradient_checkpoint=True,
    ).to(device)

    encoder_params = sum(p.numel() for p in model.encoder.parameters())
    decoder_params = sum(p.numel() for p in model.decoder.parameters())
    total_params = sum(p.numel() for p in model.parameters())

    print(f"\n模型参数量:")
    print(f"  分子编码器: {encoder_params:,}  (hidden={Config.MOL_HIDDEN_DIM})")
    print(f"  图解码器:   {decoder_params:,}  (hidden={Config.DIFFAE_DECODER_HIDDEN_DIM})")
    print(f"  总计:       {total_params:,}")

    # ========== 3. 优化器 + AMP ==========
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=Config.MOL_PRETRAIN_LR,
        weight_decay=Config.WEIGHT_DECAY
    )

    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    optimizer_steps_per_epoch = len(train_loader) // accum_steps
    total_optimizer_steps = num_epochs * optimizer_steps_per_epoch
    warmup_optimizer_steps = 2 * optimizer_steps_per_epoch

    def lr_lambda(step):
        if step < warmup_optimizer_steps:
            return step / max(warmup_optimizer_steps, 1)
        progress = (step - warmup_optimizer_steps) / max(total_optimizer_steps - warmup_optimizer_steps, 1)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ========== 4. 断点续训 ==========
    resume_path = _find_resume_path(args, method='diff_ae')
    
    if resume_path:
        start_epoch, best_val_loss, training_log, global_step = _load_checkpoint(
            resume_path, model, optimizer, scaler, scheduler,
            device, use_amp, expected_method='diff_ae'
        )
    else:
        start_epoch = 0
        best_val_loss = float('inf')
        training_log = []
        global_step = 0
      
       
        print("\n未找到checkpoint，从头开始训练")

    # ========== 5. 训练循环 ==========
    remaining_epochs = num_epochs - start_epoch
    if remaining_epochs <= 0:
        print(f"\n已完成全部 {num_epochs} 个epoch，无需继续训练。")
        print(f"如需继续，请增大 Config.MOL_PRETRAIN_EPOCHS 或使用 --fresh 重新训练。")
        return

    print(f"\n开始预训练: 第 {start_epoch + 1} → {num_epochs} epoch（剩余 {remaining_epochs} epochs）")
    print(f"  每epoch {len(train_loader)} forward steps, {optimizer_steps_per_epoch} optimizer steps")
    print(f"  总 optimizer steps: {total_optimizer_steps}")
    print(f"  warmup steps: {warmup_optimizer_steps}")

    for epoch in range(start_epoch, num_epochs):
        epoch_start = time.time()
        print(f"\n--- Epoch {epoch + 1}/{num_epochs} ---")

        # ===== 训练 =====
        model.train()
        total_loss = 0
        total_node_loss = 0
        total_edge_loss = 0
        num_forward_steps = 0
        num_oom = 0
        optimizer.zero_grad()

        for step, batch_data in enumerate(train_loader):
            batch_data = batch_data.to(device)

            try:
                with torch.amp.autocast('cuda', enabled=use_amp):
                    output = model(batch_data)
                    loss = output['loss'] / accum_steps

                scaler.scale(loss).backward()

            except RuntimeError as e:
                if 'out of memory' in str(e):
                    num_oom += 1
                    if num_oom <= 3:
                        print(f"    ⚠️ Step {step} OOM ({num_oom}次), 跳过此batch")
                    torch.cuda.empty_cache()
                    optimizer.zero_grad()
                    continue
                else:
                    raise e

            total_loss += output['loss'].item()
            total_node_loss += output['node_loss'].item()
            total_edge_loss += output['edge_loss'].item()
            num_forward_steps += 1

            if (step + 1) % accum_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), Config.GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

            if step % (Config.LOG_EVERY_STEPS * max(accum_steps, 1)) == 0:
                lr = optimizer.param_groups[0]['lr']
                if torch.cuda.is_available():
                    gpu_mem = torch.cuda.max_memory_allocated() / 1024**3
                    gpu_str = f" | GPU: {gpu_mem:.1f}GB"
                else:
                    gpu_str = ""
                print(f"    Step {step:5d} | Loss: {output['loss'].item():.4f} | "
                      f"Node: {output['node_loss'].item():.4f} | "
                      f"Edge: {output['edge_loss'].item():.4f} | "
                      f"LR: {lr:.2e}{gpu_str}")

        # 处理最后不足 accum_steps 的梯度
        if (step + 1) % accum_steps != 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), Config.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
            global_step += 1

        train_loss = total_loss / max(num_forward_steps, 1)
        train_node_loss = total_node_loss / max(num_forward_steps, 1)
        train_edge_loss = total_edge_loss / max(num_forward_steps, 1)

        # ===== 验证 =====
        model.eval()
        val_loss = 0
        val_node_loss = 0
        val_edge_loss = 0
        val_batches = 0

        with torch.no_grad():
            for batch_data in val_loader:
                batch_data = batch_data.to(device)
                try:
                    with torch.amp.autocast('cuda', enabled=use_amp):
                        output = model(batch_data)
                    val_loss += output['loss'].item()
                    val_node_loss += output['node_loss'].item()
                    val_edge_loss += output['edge_loss'].item()
                    val_batches += 1
                except RuntimeError:
                    torch.cuda.empty_cache()
                    continue

        val_loss = val_loss / max(val_batches, 1)
        val_node_loss = val_node_loss / max(val_batches, 1)
        val_edge_loss = val_edge_loss / max(val_batches, 1)
        epoch_time = time.time() - epoch_start

        # ===== 日志 =====
        log_entry = {
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_node_loss': train_node_loss,
            'train_edge_loss': train_edge_loss,
            'val_loss': val_loss,
            'val_node_loss': val_node_loss,
            'val_edge_loss': val_edge_loss,
            'time_seconds': epoch_time,
            'method': 'diff_ae',
            'amp_enabled': use_amp,
            'num_oom': num_oom,
            'global_step': global_step,
        }
        training_log.append(log_entry)
        save_training_log(training_log, Config.MOL_PRETRAIN_LOG_PATH)

        print(f"  Train Loss: {train_loss:.4f} (Node: {train_node_loss:.4f}, Edge: {train_edge_loss:.4f})")
        print(f"  Val Loss:   {val_loss:.4f} (Node: {val_node_loss:.4f}, Edge: {val_edge_loss:.4f})")
        print(f"  Time: {epoch_time:.1f}s" + (f" | OOM: {num_oom}次" if num_oom > 0 else ""))

        # ===== 保存最佳模型 =====
        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save({
                'epoch': epoch + 1,
                'encoder_state_dict': model.encoder.state_dict(),
                'val_loss': val_loss,
                'method': 'diff_ae',
                'config': {
                    'hidden_dim': Config.MOL_HIDDEN_DIM,
                    'num_layers': Config.MOL_NUM_LAYERS,
                    'proj_dim': Config.PROJ_DIM,
                    'num_heads': Config.MOL_NUM_HEADS,
                }
            }, Config.MOL_PRETRAIN_BEST_PATH)

            torch.save({
                'epoch': epoch + 1,
                'decoder_state_dict': model.decoder.state_dict(),
                'diffusion_state_dict': model.diffusion.state_dict(),
                'val_loss': val_loss,
                'config': {
                    'decoder_hidden_dim': Config.DIFFAE_DECODER_HIDDEN_DIM,
                    'decoder_num_layers': Config.DIFFAE_DECODER_LAYERS,
                    'decoder_num_heads': Config.DIFFAE_DECODER_HEADS,
                    'max_nodes': Config.DIFFAE_MAX_NODES,
                    'num_timesteps': Config.DIFFAE_NUM_TIMESTEPS,
                }
            }, Config.GRAPH_DECODER_PATH)

            print(f"  ★ 保存最佳模型 (val_loss={val_loss:.4f})")
            print(f"    编码器 → {Config.MOL_PRETRAIN_BEST_PATH}")
            print(f"    解码器 → {Config.GRAPH_DECODER_PATH}")

        # ===== 保存last checkpoint（包含完整恢复状态） =====
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'encoder_state_dict': model.encoder.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scaler_state_dict': scaler.state_dict() if use_amp else None,
            'best_val_loss': best_val_loss,
            'global_step': global_step,
            'training_log': training_log,
            'config': {
                'method': 'diff_ae',
                'encoder_hidden_dim': Config.MOL_HIDDEN_DIM,
                'encoder_num_layers': Config.MOL_NUM_LAYERS,
                'encoder_proj_dim': Config.PROJ_DIM,
                'encoder_num_heads': Config.MOL_NUM_HEADS,
                'decoder_hidden_dim': Config.DIFFAE_DECODER_HIDDEN_DIM,
                'decoder_num_layers': Config.DIFFAE_DECODER_LAYERS,
                'decoder_num_heads': Config.DIFFAE_DECODER_HEADS,
                'num_epochs': num_epochs,
            }
        }, Config.MOL_PRETRAIN_LAST_PATH)

    # ===== 最终统计 =====
    if torch.cuda.is_available():
        peak_mem = torch.cuda.max_memory_allocated() / 1024**3
        print(f"\nGPU峰值显存使用: {peak_mem:.1f} GB")

    total_time = sum(log['time_seconds'] for log in training_log)
    print("\n" + "=" * 60)
    print("Diff-AE预训练完成！（加速版）")
    print(f"最佳编码器: {Config.MOL_PRETRAIN_BEST_PATH}")
    print(f"最佳图解码器: {Config.GRAPH_DECODER_PATH}")
    print(f"最佳验证Loss: {best_val_loss:.4f}")
    print(f"总训练时间: {total_time:.0f}s ({total_time/60:.1f}min)")
    print(f"编码器维度: hidden_dim={Config.MOL_HIDDEN_DIM}, proj_dim={Config.PROJ_DIM}")
    print(f"加速配置: AMP={'是' if use_amp else '否'}, "
          f"解码器hidden={Config.DIFFAE_DECODER_HIDDEN_DIM}, "
          f"解码器layers={Config.DIFFAE_DECODER_LAYERS}")
    print("=" * 60)


def train_graphcl(args):
    """使用GraphCL训练（简化方式，AMP加速版，支持断点续训）"""
    from src.mol_pretrain import MolGraphPretrainDataset, mol_pretrain_collate_fn, GraphCL

    device = torch.device(Config.DEVICE if torch.cuda.is_available() else 'cpu')
    use_amp = (device.type == 'cuda')
    
    print(f"设备: {device}")
    print(f"AMP混合精度: {'启用' if use_amp else '禁用'}")

    if args.debug:
        max_samples = 2000
        batch_size = 64
        num_epochs = 3
    else:
        max_samples = None
        batch_size = Config.MOL_PRETRAIN_BATCH_SIZE * Config.MOL_PRETRAIN_ACCUMULATION
        num_epochs = Config.MOL_PRETRAIN_EPOCHS

    batch_size = min(batch_size, 256)

    print("\n" + "=" * 60)
    print("第2b步：分子图编码器预训练 (GraphCL, 加速版)")
    print(f"  batch_size: {batch_size}")
    print(f"  AMP混合精度: {'是' if use_amp else '否'}")
    print("=" * 60)

    train_dataset = MolGraphPretrainDataset(
        Config.TRAIN_PATH, max_samples=max_samples,
        drop_node_rate=Config.MOL_AUG_DROP_NODE_RATE,
        drop_edge_rate=Config.MOL_AUG_DROP_NMRBridgeE_RATE,
        mask_node_rate=Config.MOL_AUG_MASK_NODE_RATE,
    )
    val_dataset = MolGraphPretrainDataset(
        Config.VAL_PATH, max_samples=max_samples,
        drop_node_rate=Config.MOL_AUG_DROP_NODE_RATE,
        drop_edge_rate=Config.MOL_AUG_DROP_NMRBridgeE_RATE,
        mask_node_rate=Config.MOL_AUG_MASK_NODE_RATE,
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=mol_pretrain_collate_fn,
        num_workers=Config.NUM_WORKERS, pin_memory=True,
        drop_last=True,
        persistent_workers=(Config.NUM_WORKERS > 0),
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=mol_pretrain_collate_fn,
        num_workers=min(Config.NUM_WORKERS, 4), pin_memory=True,
        persistent_workers=(min(Config.NUM_WORKERS, 4) > 0),
    )

    print(f"  训练集: {len(train_dataset)} 样本")
    print(f"  验证集: {len(val_dataset)} 样本")

    encoder = MolecularGraphEncoder(
        hidden_dim=Config.MOL_HIDDEN_DIM,
        num_layers=Config.MOL_NUM_LAYERS,
        proj_dim=Config.PROJ_DIM,
        num_heads=Config.MOL_NUM_HEADS,
    )

    model = GraphCL(
        encoder=encoder,
        proj_dim=Config.PROJ_DIM,
        temperature=Config.MOL_PRETRAIN_TEMPERATURE,
    ).to(device)

    total_params = count_parameters(model)
    encoder_params = count_parameters(encoder)
    print(f"\n模型参数量:")
    print(f"  GraphCL总计: {total_params:,}")
    print(f"  其中编码器:  {encoder_params:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=Config.MOL_PRETRAIN_LR,
        weight_decay=Config.WEIGHT_DECAY
    )

    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    total_steps = num_epochs * len(train_loader)
    warmup_steps = 2 * len(train_loader)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ========== 断点续训 ==========
    resume_path = _find_resume_path(args, method='graphcl')
    
    if resume_path:
        start_epoch, best_val_loss, training_log, global_step = _load_checkpoint(
            resume_path, model, optimizer, scaler, scheduler,
            device, use_amp, expected_method='graphcl'
        )
    else:
        start_epoch = 0
        best_val_loss = float('inf')
        training_log = []
        global_step = 0
        print("\n未找到checkpoint，从头开始训练")

    # ========== 训练循环 ==========
    remaining_epochs = num_epochs - start_epoch
    if remaining_epochs <= 0:
        print(f"\n已完成全部 {num_epochs} 个epoch，无需继续训练。")
        return

    print(f"\n开始预训练: 第 {start_epoch + 1} → {num_epochs} epoch（剩余 {remaining_epochs} epochs）")

    for epoch in range(start_epoch, num_epochs):
        epoch_start = time.time()
        print(f"\n--- Epoch {epoch + 1}/{num_epochs} ---")

        model.train()
        total_loss = 0
        num_batches = 0

        for step, (batch1, batch2) in enumerate(train_loader):
            batch1 = batch1.to(device)
            batch2 = batch2.to(device)

            with torch.amp.autocast('cuda', enabled=use_amp):
                output = model(batch1, batch2)
                loss = output['loss']

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), Config.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            global_step += 1

            total_loss += loss.item()
            num_batches += 1

            if step % Config.LOG_EVERY_STEPS == 0:
                lr = optimizer.param_groups[0]['lr']
                if torch.cuda.is_available():
                    gpu_mem = torch.cuda.max_memory_allocated() / 1024**3
                    gpu_str = f" | GPU: {gpu_mem:.1f}GB"
                else:
                    gpu_str = ""
                print(f"    Step {step:5d} | Loss: {loss.item():.4f} | LR: {lr:.2e}{gpu_str}")

        train_loss = total_loss / max(num_batches, 1)

        # 验证
        model.eval()
        val_loss = 0
        val_batches = 0

        with torch.no_grad():
            for batch1, batch2 in val_loader:
                batch1 = batch1.to(device)
                batch2 = batch2.to(device)
                with torch.amp.autocast('cuda', enabled=use_amp):
                    output = model(batch1, batch2)
                val_loss += output['loss'].item()
                val_batches += 1

        val_loss = val_loss / max(val_batches, 1)
        epoch_time = time.time() - epoch_start

        log_entry = {
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'time_seconds': epoch_time,
            'method': 'graphcl',
            'amp_enabled': use_amp,
            'global_step': global_step,
        }
        training_log.append(log_entry)
        save_training_log(training_log, Config.MOL_PRETRAIN_LOG_PATH)

        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss:   {val_loss:.4f}")
        print(f"  Time: {epoch_time:.1f}s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch + 1,
                'encoder_state_dict': encoder.state_dict(),
                'val_loss': val_loss,
                'method': 'graphcl',
                'config': {
                    'hidden_dim': Config.MOL_HIDDEN_DIM,
                    'num_layers': Config.MOL_NUM_LAYERS,
                    'proj_dim': Config.PROJ_DIM,
                    'num_heads': Config.MOL_NUM_HEADS,
                }
            }, Config.MOL_PRETRAIN_BEST_PATH)
            print(f"  ★ 保存最佳模型 → {Config.MOL_PRETRAIN_BEST_PATH}")

        # 保存last checkpoint
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'encoder_state_dict': encoder.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scaler_state_dict': scaler.state_dict() if use_amp else None,
            'best_val_loss': best_val_loss,
            'global_step': global_step,
            'training_log': training_log,
            'config': {
                'method': 'graphcl',
                'hidden_dim': Config.MOL_HIDDEN_DIM,
                'num_layers': Config.MOL_NUM_LAYERS,
                'proj_dim': Config.PROJ_DIM,
                'num_heads': Config.MOL_NUM_HEADS,
                'num_epochs': num_epochs,
            }
        }, Config.MOL_PRETRAIN_LAST_PATH)

    total_time = sum(log['time_seconds'] for log in training_log)
    print("\n" + "=" * 60)
    print("GraphCL预训练完成！（加速版）")
    print(f"最佳模型: {Config.MOL_PRETRAIN_BEST_PATH}")
    print(f"最佳验证Loss: {best_val_loss:.4f}")
    print(f"总训练时间: {total_time:.0f}s ({total_time/60:.1f}min)")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description='分子图编码器预训练（加速版，支持断点续训）')
    parser.add_argument('--debug', action='store_true',
                        help='调试模式（少量数据+少量epoch）')
    parser.add_argument('--method', type=str, default='diffae',
                        choices=['diffae', 'graphcl'],
                        help='预训练方法: diffae(论文方式,推荐) 或 graphcl(简化备选)')
    parser.add_argument('--resume', type=str, default='./scripts/checkpoint/mol_pretrain/last_mol_encoder.pt',
                        help='指定checkpoint路径继续训练（默认自动检测）')
    args = parser.parse_args()

    os.makedirs(Config.MOL_PRETRAIN_DIR, exist_ok=True)

    print("=" * 60)
    print(f"预训练方法: {args.method.upper()}")
    print(f"调试模式:   {'是' if args.debug else '否'}")
    print(f"断点续训:   {'指定: ' + args.resume if args.resume else '自动检测'}")
   
    print("=" * 60)

    if args.method == 'diffae':
        train_diffae(args)
    else:
        train_graphcl(args)

    print("\n请运行第3步对比学习训练NMR编码器：")
    print("  python scripts/train_contrastive_alignment.py")


if __name__ == '__main__':
    main()