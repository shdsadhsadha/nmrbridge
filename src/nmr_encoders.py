"""
各类NMR编码器

包含:
- C13Encoder: ¹³C NMR单峰编码器（化学位移）
- H1Encoder: ¹H NMR编码器（化学位移 + 积分）
- NMR2DEncoder: 2D NMR通用编码器（双化学位移）
        用于 HSQC / HMBC / ¹H-¹H COSY

修复:
- 禁用 Transformer 的 nested tensor 优化，避免 eval() 模式下的形状不匹配
- 添加 nan_to_num(0.0) 防止 AMP float16 下的 NaN
"""

import torch
import torch.nn as nn
from typing import Tuple
from .rbf_encoding import RBFEncoding


class C13Encoder(nn.Module):
    """
    ¹³C NMR编码器
    
    输入化学位移列表[16.5, 25.0, 29.1, 68.9, 111.8, ...]
    经过：RBF编码 → 线性投影 → 位置编码 → Transformer
    """
    
    def __init__(self, d_model: int = 256, nhead: int = 4,
                 num_layers: int = 2, num_rbf_centers: int = 128,
                 max_peaks: int = 128):
        super().__init__()
        
        # ¹³C化学位移范围0-230 ppm
        self.shift_rbf = RBFEncoding(0.0, 230.0, num_rbf_centers)
        self.proj = nn.Linear(num_rbf_centers, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, max_peaks, d_model) * 0.02)
        
        # 关键：设置 enable_nested_tensor=False 禁用优化
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1, batch_first=True,
            activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers,
            enable_nested_tensor=False  # ★ 关键修复
        )
    
    def forward(self, shifts, mask):
        """
        Args:
            shifts: (B, N) 化学位移值
            mask: (B, N) bool, True=有效位置
        Returns:
            (B, N, d_model)
        """
        x = self.shift_rbf(shifts)
        x = self.proj(x)
        x = x + self.pos_emb[:, :x.size(1), :]
        
        # 确保至少有一个有效位置，避免全 -inf 的 attention
        safe_mask = mask.clone()
        empty_rows = ~safe_mask.any(dim=1)
        if empty_rows.any():
            safe_mask[empty_rows, 0] = True
        
        # Transformer 前向（已禁用 nested tensor 优化）
        x = self.transformer(x, src_key_padding_mask=~safe_mask)
        
        # mask 无效位置 + 处理 NaN
        x = x * mask.unsqueeze(-1).float()
        x = x.nan_to_num(0.0)
        return x


class H1Encoder(nn.Module):
    """
    ¹H NMR编码器
    
    输入数据：
    shifts: [1.77, 2.80, 4.20, 6.89, 7.22, 7.44, 7.99]
    integrals: [4, 2, 2, 1, 1, 1, 1 ]
    
    处理：RBF编码化学位移 + 积分嵌入 → 融合 → 投影 → Transformer
    """
    
    def __init__(self, d_model: int = 256, nhead: int = 4,
                 num_layers: int = 2, num_rbf_centers: int = 128,
                 max_integral: int = 32, max_peaks: int = 64):
        super().__init__()
        
        # ¹H化学位移范围0-15 ppm
        self.shift_rbf = RBFEncoding(0.0, 15.0, num_rbf_centers)
        
        # 积分嵌入：0(padding), 1H, 2H, ..., max_integral_H
        self.integral_emb = nn.Embedding(max_integral + 1, d_model // 4, padding_idx=0)
        
        self.proj = nn.Linear(num_rbf_centers + d_model // 4, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, max_peaks, d_model) * 0.02)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1, batch_first=True,
            activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers,
            enable_nested_tensor=False  # ★ 关键修复
        )
    
    def forward(self, shifts, integrals, mask):
        shift_feat = self.shift_rbf(shifts)
        integrals = integrals.clamp(0, self.integral_emb.num_embeddings - 1)
        int_feat = self.integral_emb(integrals)
        x = torch.cat([shift_feat, int_feat], dim=-1)
        x = self.proj(x)
        x = x + self.pos_emb[:, :x.size(1), :]
        
        safe_mask = mask.clone()
        empty_rows = ~safe_mask.any(dim=1)
        if empty_rows.any():
            safe_mask[empty_rows, 0] = True
        
        x = self.transformer(x, src_key_padding_mask=~safe_mask)
        x = x * mask.unsqueeze(-1).float()
        x = x.nan_to_num(0.0)
        return x


class NMR2DEncoder(nn.Module):
    """
    2D NMR通用编码器
    
    处理所有2D NMR实验类型：
    - HSQC: (H_shift, C_shift) 如 (1.69, 25.0) 表 H-C相关
    - HMBC: (H_shift, C_shift) 如 (1.69, 68.9) 表 H-C远程
    - ¹H-¹H COSY: (H_shift, H_shift) 如 (1.69, 2.80) 表 H-H相邻
    
    两个维度独立RBF编码 → 拼接 → 投影 → Transformer
    """
    
    def __init__(self, d_model: int = 256, nhead: int = 4,
                 num_layers: int = 2, num_rbf_centers: int = 128,
                 dim1_range: Tuple[float, float] = (0.0, 15.0),
                 dim2_range: Tuple[float, float] = (0.0, 230.0),
                 max_peaks: int = 256):
        super().__init__()
        
        self.rbf_dim1 = RBFEncoding(dim1_range[0], dim1_range[1], num_rbf_centers)
        self.rbf_dim2 = RBFEncoding(dim2_range[0], dim2_range[1], num_rbf_centers)
        
        # 模态标识嵌入
        self.modality_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        
        self.proj = nn.Linear(num_rbf_centers * 2, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, max_peaks, d_model) * 0.02)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1, batch_first=True,
            activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers,
            enable_nested_tensor=False  # ★ 关键修复
        )
    
    def forward(self, dim1_vals, dim2_vals, mask):
        feat1 = self.rbf_dim1(dim1_vals)
        feat2 = self.rbf_dim2(dim2_vals)
        x = torch.cat([feat1, feat2], dim=-1)
        x = self.proj(x)
        x = x + self.modality_emb + self.pos_emb[:, :x.size(1), :]
        
        safe_mask = mask.clone()
        empty_rows = ~safe_mask.any(dim=1)
        if empty_rows.any():
            safe_mask[empty_rows, 0] = True
        
        x = self.transformer(x, src_key_padding_mask=~safe_mask)
        x = x * mask.unsqueeze(-1).float()
        x = x.nan_to_num(0.0)
        return x