"""
第4步：从训练好的完整模型中提取NMR Encoder

运行方式：
    python scripts/extract_nmr_encoder.py

输出：
    output/nmr_encoder_final.pt
"""

import sys
import os
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from src.contrastive_model import NMRMolCLR
from src.nmr_encoder_full import NMREncoder


def main():
    print("=" * 60)
    print("第4步：提取NMR Encoder")
    print("=" * 60)
    
    if not os.path.exists(Config.BEST_MODEL_PATH):
        print(f"错误：找不到训练好的模型 {Config.BEST_MODEL_PATH}")
        print("请先运行第3步训练！")
        return
    
    print(f"\n加载完整模型: {Config.BEST_MODEL_PATH}")
    checkpoint = torch.load(Config.BEST_MODEL_PATH, map_location='cpu')
    
    saved_config = checkpoint.get('config', {})
    freeze_mol = saved_config.get('freeze_mol_encoder', True)
    
    print(f"  训练Epoch: {checkpoint['epoch']}")
    print(f"  验证Loss: {checkpoint['val_loss']:.4f}")
    print(f"  验证Top-1: {checkpoint['val_top1']:.4f}")
    print(f"  训练模式: {'冻结分子编码器' if freeze_mol else '联合训练'}")
    
    # 重建模型
    model = NMRMolCLR(
        d_model=saved_config.get('d_model', Config.D_MODEL),
        proj_dim=saved_config.get('proj_dim', Config.PROJ_DIM),
        mol_hidden_dim=saved_config.get('mol_hidden_dim', Config.MOL_HIDDEN_DIM),
        mol_num_layers=saved_config.get('mol_num_layers', Config.MOL_NUM_LAYERS),
        nhead=saved_config.get('nhead', Config.NHEAD),
        num_encoder_layers=saved_config.get('num_encoder_layers', Config.NUM_ENCODER_LAYERS),
        num_rbf_centers=saved_config.get('num_rbf_centers', Config.NUM_RBF_CENTERS),
        modality_dropout=0.0,
        freeze_mol_encoder=False,  # 加载时不需要冻结
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # 提取NMR Encoder
    nmr_encoder = model.nmr_encoder
    nmr_encoder.dropout_modality = 0.0
    nmr_encoder.eval()
    
    # 保存
    os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
    
    encoder_state = {
        'model_state_dict': nmr_encoder.state_dict(),
        'config': saved_config,
        'training_info': {
            'epoch': checkpoint['epoch'],
            'val_loss': checkpoint['val_loss'],
            'val_top1': checkpoint['val_top1'],
            'training_mode': 'frozen_mol' if freeze_mol else 'joint',
        }
    }
    
    torch.save(encoder_state, Config.FINAL_ENCODER_PATH)
    
    num_params = sum(p.numel() for p in nmr_encoder.parameters())
    file_size_mb = os.path.getsize(Config.FINAL_ENCODER_PATH) / (1024 * 1024)
    
    print(f"\n" + "=" * 60)
    print(f"★★★ NMR Encoder 已保存 ★★★")
    print(f"=" * 60)
    print(f"  文件路径: {os.path.abspath(Config.FINAL_ENCODER_PATH)}")
    print(f"  参数量: {num_params:,}")
    print(f"  文件大小: {file_size_mb:.1f} MB")
    print(f"")
    print(f"使用方法：")
    print(f"  from src.nmr_encoder_full import NMREncoder")
    print(f"  ")
    print(f"  encoder = NMREncoder(d_model=256, proj_dim=256, ...)")
    print(f"  ckpt = torch.load('{Config.FINAL_ENCODER_PATH}')")
    print(f"  encoder.load_state_dict(ckpt['model_state_dict'])")
    print(f"  encoder.eval()")
    print(f"  ")
    print(f"  z = encoder(nmr_batch)  # (B, {saved_config.get('proj_dim', 256)})")
    print(f"=" * 60)


if __name__ == '__main__':
    main()