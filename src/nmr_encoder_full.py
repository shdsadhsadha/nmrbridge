"""
完整NMR Encoder

功能：整合5种NMR模态编码器 + 跨模态注意力融合 + 全局聚合
输出：统一的NMR表示向量

修复：
- CrossModalAttention 在 mask 全空时跳过，防止 NaN
- 所有注意力输出后加 nan_to_num(0.0)
- 全局聚合前确保至少有一个有效 token
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .nmr_encoders import C13Encoder, H1Encoder, NMR2DEncoder


class CrossModalAttention(nn.Module):
    """双向交叉注意力：让两个模态互相增强"""

    def __init__(self, d_model: int = 256, nhead: int = 4):
        super().__init__()
        self.cross_attn_1to2 = nn.MultiheadAttention(
            d_model, nhead, batch_first=True, dropout=0.1
        )
        self.cross_attn_2to1 = nn.MultiheadAttention(
            d_model, nhead, batch_first=True, dropout=0.1
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, feat1, feat2, mask1, mask2):
        # 只在有有效 key 时才做交叉注意力，避免全 mask → NaN
        if mask2.any():
            attn1, _ = self.cross_attn_1to2(
                query=feat1, key=feat2, value=feat2, key_padding_mask=~mask2
            )
            attn1 = attn1.nan_to_num(0.0)
            feat1 = self.norm1(feat1 + attn1)

        if mask1.any():
            attn2, _ = self.cross_attn_2to1(
                query=feat2, key=feat1, value=feat1, key_padding_mask=~mask1
            )
            attn2 = attn2.nan_to_num(0.0)
            feat2 = self.norm2(feat2 + attn2)

        return feat1, feat2


class NMREncoder(nn.Module):
    """
    多模态NMR编码器（完整版）

    处理5种NMR光谱 → 跨模态融合 → 全局聚合 → 投影

    Args:
        d_model: 模型隐藏维度
        nhead: 注意力头数
        num_layers: 每个模态Transformer层数
        num_rbf_centers: RBF中心点数量
        proj_dim: 输出投影维度
        dropout_modality: 模态dropout概率（训练时随机丢弃模态）
    """

    def __init__(self, d_model: int = 256, nhead: int = 4,
                 num_layers: int = 2, num_rbf_centers: int = 128,
                 proj_dim: int = 256, dropout_modality: float = 0.3):
        super().__init__()
        self.d_model = d_model
        self.proj_dim = proj_dim
        self.dropout_modality = dropout_modality

        # ===== 5个模态编码器 =====
        self.c13_encoder = C13Encoder(d_model, nhead, num_layers, num_rbf_centers)
        self.h1_encoder = H1Encoder(d_model, nhead, num_layers, num_rbf_centers)

        self.hsqc_encoder = NMR2DEncoder(
            d_model, nhead, num_layers, num_rbf_centers,
            dim1_range=(0.0, 15.0), dim2_range=(0.0, 230.0)
        )
        self.cosy_encoder = NMR2DEncoder(
            d_model, nhead, num_layers, num_rbf_centers,
            dim1_range=(0.0, 15.0), dim2_range=(0.0, 15.0)
        )
        self.hmbc_encoder = NMR2DEncoder(
            d_model, nhead, num_layers, num_rbf_centers,
            dim1_range=(0.0, 15.0), dim2_range=(0.0, 230.0)
        )

        # ===== 跨模态融合 =====
        self.cross_h1_c13 = CrossModalAttention(d_model, nhead)
        self.cross_1d_2d = CrossModalAttention(d_model, nhead)

        # ===== 全局聚合 =====
        self.aggregate_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.aggregate_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)

        # ===== 投影头 =====
        self.projection_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, proj_dim),
            nn.LayerNorm(proj_dim)
        )

    def _apply_modality_dropout(self, features: dict) -> dict:
        """训练时随机丢弃部分模态"""
        if not self.training or self.dropout_modality <= 0:
            return features

        result = {}
        for key, (feat, mask) in features.items():
            if torch.rand(1).item() < self.dropout_modality:
                result[key] = (feat, torch.zeros_like(mask))
            else:
                result[key] = (feat, mask)

        # 确保至少保留一个有数据的1D NMR模态
        c13_alive = result['c13'][1].any()
        h1_alive = result['h1'][1].any()
        if not c13_alive and not h1_alive:
            # 恢复原始数据中有内容的那个
            if features['h1'][1].any():
                result['h1'] = features['h1']
            elif features['c13'][1].any():
                result['c13'] = features['c13']
            else:
                # 两个都是空的，都恢复（validate_sample 应该过滤了这种情况）
                result['h1'] = features['h1']
                result['c13'] = features['c13']

        return result

    def _extract_all_tokens(self, batch: dict):
        """
        提取融合后的所有token特征（聚合之前）

        Returns:
            h_all:    (B, total_tokens, d_model)
            mask_all: (B, total_tokens)
        """
        # 1. 各模态独立编码
        h_c13 = self.c13_encoder(batch['c13_shifts'], batch['c13_mask'])
        h_h1 = self.h1_encoder(batch['h1_shifts'], batch['h1_integrals'], batch['h1_mask'])
        h_hsqc = self.hsqc_encoder(batch['hsqc_h'], batch['hsqc_c'], batch['hsqc_mask'])
        h_cosy = self.cosy_encoder(batch['cosy_h1'], batch['cosy_h2'], batch['cosy_mask'])
        h_hmbc = self.hmbc_encoder(batch['hmbc_h'], batch['hmbc_c'], batch['hmbc_mask'])

        # 2. 模态Dropout（训练时）
        features = {
            'c13': (h_c13, batch['c13_mask']),
            'h1': (h_h1, batch['h1_mask']),
            'hsqc': (h_hsqc, batch['hsqc_mask']),
            'cosy': (h_cosy, batch['cosy_mask']),
            'hmbc': (h_hmbc, batch['hmbc_mask']),
        }
        features = self._apply_modality_dropout(features)

        h_c13, c13_mask = features['c13']
        h_h1, h1_mask = features['h1']
        h_hsqc, hsqc_mask = features['hsqc']
        h_cosy, cosy_mask = features['cosy']
        h_hmbc, hmbc_mask = features['hmbc']

        # 3. 跨模态交叉注意力
        h_h1, h_c13 = self.cross_h1_c13(h_h1, h_c13, h1_mask, c13_mask)

        h_1d = torch.cat([h_h1, h_c13], dim=1)
        mask_1d = torch.cat([h1_mask, c13_mask], dim=1)

        h_2d = torch.cat([h_hsqc, h_cosy, h_hmbc], dim=1)
        mask_2d = torch.cat([hsqc_mask, cosy_mask, hmbc_mask], dim=1)

        # 只在有2D数据时才做1D-2D交叉注意力
        if mask_2d.any():
            h_1d, h_2d = self.cross_1d_2d(h_1d, h_2d, mask_1d, mask_2d)

        # 4. 拼接所有token
        h_all = torch.cat([h_1d, h_2d], dim=1)          # (B, total_tokens, d_model)
        mask_all = torch.cat([mask_1d, mask_2d], dim=1)  # (B, total_tokens)

        return h_all, mask_all

    def get_nmr_features_for_distillation(self, batch: dict) -> torch.Tensor:
        """
        获取用于蒸馏的NMR特征（token-wise average pooling）

        Args:
            batch: collate_nmr_batch 输出的字典
        Returns:
            F_nmr: (B, d_model) NMR蒸馏特征
        """
        h_all, mask_all = self._extract_all_tokens(batch)

        mask_float = mask_all.unsqueeze(-1).float()
        F_nmr = (h_all * mask_float).sum(dim=1) / mask_float.sum(dim=1).clamp(min=1)
        F_nmr = F_nmr.nan_to_num(0.0)

        return F_nmr

    def forward(self, batch: dict) -> torch.Tensor:
        """
        标准前向传播（用于对比学习训练）

        Args:
            batch: collate_nmr_batch输出的字典
        Returns:
            z_nmr: (B, proj_dim) NMR表示向量
        """
        # 1-3步：提取token特征
        h_all, mask_all = self._extract_all_tokens(batch)

        B = h_all.size(0)

        # 确保每个样本至少有一个有效token
        safe_mask = mask_all.clone()
        no_valid = ~safe_mask.any(dim=1)
        if no_valid.any():
            safe_mask[no_valid, 0] = True

        # 4. 全局聚合（可学习Query注意力）
        query = self.aggregate_query.expand(B, -1, -1)
        h_global, _ = self.aggregate_attn(
            query=query, key=h_all, value=h_all,
            key_padding_mask=~safe_mask
        )
        h_global = h_global.squeeze(1)  # (B, d_model)
        h_global = h_global.nan_to_num(0.0)

        # 5. 投影
        z_nmr = self.projection_head(h_global)
        z_nmr = z_nmr.nan_to_num(0.0)
        return z_nmr