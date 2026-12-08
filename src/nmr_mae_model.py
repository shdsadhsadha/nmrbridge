"""
NMR Masked AutoEncoder (NMRBridge distillation-ready)

目标：
1. 自监督训练一个统一 NMR encoder
2. 预训练完成后，将 encoder 作为 frozen NMR teacher
3. 后续按 NMRBridge蒸馏到 3D 几何模型
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional

from .nmr_tokenizer import (
    NUM_MODALITIES,
    TOKEN_ATTR_DIM,
    MODALITY_C13,
    MODALITY_H1,
    MODALITY_HC,
    MODALITY_HH,
    MODALITY_HMBC,
)


class RBFEncoding(nn.Module):
    def __init__(self, min_val: float, max_val: float,
                 num_centers: int = 64, learnable_sigma: bool = True):
        super().__init__()
        self.num_centers = num_centers
        centers = torch.linspace(min_val, max_val, num_centers)
        self.register_buffer('centers', centers)

        init_sigma = (max_val - min_val) / (num_centers - 1) * 0.5
        if learnable_sigma:
            self.log_sigma = nn.Parameter(torch.tensor(np.log(init_sigma), dtype=torch.float))
        else:
            self.register_buffer('log_sigma', torch.tensor(np.log(init_sigma), dtype=torch.float))

    @property
    def sigma(self):
        return torch.exp(self.log_sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_expanded = x.unsqueeze(-1)
        return torch.exp(-(x_expanded - self.centers) ** 2 / (2 * self.sigma ** 2))


class NMRTokenEmbedding(nn.Module):
    """
    将统一 token 编码到 d_model 维空间。
    """
    def __init__(self, d_model: int = 256, num_rbf: int = 64):
        super().__init__()
        self.rbf_attr0 = RBFEncoding(0.0, 230.0, num_rbf)
        self.rbf_attr1 = RBFEncoding(0.0, 230.0, num_rbf)

        self.modality_emb = nn.Embedding(NUM_MODALITIES, d_model // 4)

        input_dim = num_rbf * 2 + d_model // 4
        self.proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )

    def forward(self, token_attrs: torch.Tensor, modality_ids: torch.Tensor) -> torch.Tensor:
        rbf0 = self.rbf_attr0(token_attrs[:, :, 0])
        rbf1 = self.rbf_attr1(token_attrs[:, :, 1])
        mod_feat = self.modality_emb(modality_ids)
        x = torch.cat([rbf0, rbf1, mod_feat], dim=-1)
        return self.proj(x)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, batch_first=True, dropout=dropout
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None):
        residual = x
        x = self.norm1(x)
        attn_out, _ = self.self_attn(x, x, x, key_padding_mask=key_padding_mask)
        attn_out = attn_out.nan_to_num(0.0)
        x = residual + self.dropout(attn_out)

        residual = x
        x = residual + self.ffn(self.norm2(x))
        return x


class NMRMAEEncoder(nn.Module):
    """
    统一 NMR Encoder
    预训练后作为 teacher 使用。
    """
    def __init__(self,
                 d_model: int = 256,
                 nhead: int = 4,
                 num_layers: int = 8,
                 num_rbf: int = 64,
                 max_tokens: int = 256,
                 dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.max_tokens = max_tokens

        self.token_embedding = NMRTokenEmbedding(d_model, num_rbf)
        self.pos_emb = nn.Parameter(torch.randn(1, max_tokens, d_model) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        dim_ff = d_model * 4
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, nhead, dim_ff, dropout)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self,
                token_attrs: torch.Tensor,
                modality_ids: torch.Tensor,
                token_mask: torch.Tensor,
                mask_indices: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        B, N = token_attrs.shape[:2]

        x = self.token_embedding(token_attrs, modality_ids)
        x = x + self.pos_emb[:, :N, :]

        if mask_indices is not None:
            visible_mask = token_mask & (~mask_indices)
            x = x * visible_mask.unsqueeze(-1).float()
            attn_padding_mask = ~visible_mask
        else:
            attn_padding_mask = ~token_mask

        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)

        cls_pad = torch.zeros(B, 1, dtype=torch.bool, device=x.device)
        attn_padding_mask = torch.cat([cls_pad, attn_padding_mask], dim=1)

        all_masked = attn_padding_mask.all(dim=1)
        if all_masked.any():
            attn_padding_mask[all_masked, 0] = False

        for block in self.blocks:
            x = block(x, key_padding_mask=attn_padding_mask)

        x = self.final_norm(x)
        cls_feat = x[:, 0, :]
        token_feat = x[:, 1:, :]

        return {
            'cls_feat': cls_feat,       # (B, d_model)
            'token_feat': token_feat,   # (B, N, d_model)
        }

    @staticmethod
    def _masked_mean_pool(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        x: (B, N, D)
        mask: (B, N) bool
        """
        mask_float = mask.unsqueeze(-1).float()
        pooled = (x * mask_float).sum(dim=1) / mask_float.sum(dim=1).clamp(min=1.0)
        return pooled.nan_to_num(0.0)

    def get_global_feature(self,
                           token_attrs: torch.Tensor,
                           modality_ids: torch.Tensor,
                           token_mask: torch.Tensor) -> torch.Tensor:
        """
        后续蒸馏最核心的接口：
        返回全局 NMR feature，形状 (B, d_model)
        """
        out = self.forward(token_attrs, modality_ids, token_mask, mask_indices=None)
        return out['cls_feat']

    def get_modality_features(self,
                              token_attrs: torch.Tensor,
                              modality_ids: torch.Tensor,
                              token_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        返回按模态聚合后的特征，便于后续做细粒度蒸馏。
        """
        out = self.forward(token_attrs, modality_ids, token_mask, mask_indices=None)
        token_feat = out['token_feat']

        feats = {}
        for name, mod_id in [
            ('c13', MODALITY_C13),
            ('h1', MODALITY_H1),
            ('hc', MODALITY_HC),
            ('hh', MODALITY_HH),
            ('hmbc', MODALITY_HMBC),
        ]:
            mod_mask = (modality_ids == mod_id) & token_mask
            feats[name] = self._masked_mean_pool(token_feat, mod_mask)

        return feats

    def extract_features(self,
                         token_attrs: torch.Tensor,
                         modality_ids: torch.Tensor,
                         token_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        统一 teacher 输出接口（后续 NMRBridge蒸馏直接调用这个）
        
        Returns:
            {
                'global_feat': (B, d_model),
                'token_feat': (B, N, d_model),
                'modality_feat': {
                    'c13':  (B, d_model),
                    'h1':   (B, d_model),
                    'hc':   (B, d_model),
                    'hh':   (B, d_model),
                    'hmbc': (B, d_model),
                }
            }
        """
        out = self.forward(token_attrs, modality_ids, token_mask, mask_indices=None)
        token_feat = out['token_feat']
        global_feat = out['cls_feat']
        modality_feat = self.get_modality_features(token_attrs, modality_ids, token_mask)

        return {
            'global_feat': global_feat,
            'token_feat': token_feat,
            'modality_feat': modality_feat,
        }


class NMRMAEDecoder(nn.Module):
    """
    预训练 decoder，训练后丢弃
    """
    def __init__(self,
                 d_model: int = 256,
                 nhead: int = 4,
                 num_layers: int = 2,
                 max_tokens: int = 256,
                 dropout: float = 0.1):
        super().__init__()
        self.mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pos_emb = nn.Parameter(torch.randn(1, max_tokens, d_model) * 0.02)

        dim_ff = d_model * 4
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, nhead, dim_ff, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

        self.attr_pred_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, TOKEN_ATTR_DIM),
        )
        self.modality_pred_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, NUM_MODALITIES),
        )

    def forward(self, encoded_tokens: torch.Tensor,
                mask_indices: torch.Tensor,
                token_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, N, D = encoded_tokens.shape

        mask_tokens = self.mask_token.expand(B, N, -1)
        mask_float = mask_indices.unsqueeze(-1).float()

        x = encoded_tokens * (1 - mask_float) + mask_tokens * mask_float
        x = x + self.pos_emb[:, :N, :]

        attn_padding_mask = ~token_mask
        all_masked = attn_padding_mask.all(dim=1)
        if all_masked.any():
            attn_padding_mask[all_masked, 0] = False

        for block in self.blocks:
            x = block(x, key_padding_mask=attn_padding_mask)

        x = self.norm(x)
        attr_pred = self.attr_pred_head(x)
        modality_pred = self.modality_pred_head(x)

        return {
            'attr_pred': attr_pred,
            'modality_pred': modality_pred,
        }


class NMRMAE(nn.Module):
    def __init__(self,
                 d_model: int = 256,
                 nhead: int = 4,
                 encoder_layers: int = 8,
                 decoder_layers: int = 2,
                 num_rbf: int = 64,
                 max_tokens: int = 256,
                 mask_ratio: float = 0.5,
                 dropout: float = 0.1,
                 lambda_mask: float = 1.0,
                 lambda_restore: float = 1.0,
                 lambda_modality: float = 0.5):
        super().__init__()
        self.mask_ratio = mask_ratio
        self.lambda_mask = lambda_mask
        self.lambda_restore = lambda_restore
        self.lambda_modality = lambda_modality

        self.encoder = NMRMAEEncoder(
            d_model=d_model,
            nhead=nhead,
            num_layers=encoder_layers,
            num_rbf=num_rbf,
            max_tokens=max_tokens,
            dropout=dropout,
        )
        self.decoder = NMRMAEDecoder(
            d_model=d_model,
            nhead=nhead,
            num_layers=decoder_layers,
            max_tokens=max_tokens,
            dropout=dropout,
        )

    def _generate_mask(self, token_mask: torch.Tensor) -> torch.Tensor:
        B, N = token_mask.shape
        mask_indices = torch.zeros_like(token_mask)

        for i in range(B):
            valid_pos = token_mask[i].nonzero(as_tuple=True)[0]
            num_valid = len(valid_pos)
            if num_valid < 2:
                continue

            num_mask = max(1, int(num_valid * self.mask_ratio))
            num_mask = min(num_mask, num_valid - 1)

            perm = torch.randperm(num_valid, device=token_mask.device)
            chosen = valid_pos[perm[:num_mask]]
            mask_indices[i, chosen] = True

        return mask_indices

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        token_attrs = batch['token_attrs']
        modality_ids = batch['modality_ids']
        token_mask = batch['token_mask']

        mask_indices = self._generate_mask(token_mask)

        enc_out = self.encoder(
            token_attrs=token_attrs,
            modality_ids=modality_ids,
            token_mask=token_mask,
            mask_indices=mask_indices,
        )
        encoded_tokens = enc_out['token_feat']

        dec_out = self.decoder(
            encoded_tokens=encoded_tokens,
            mask_indices=mask_indices,
            token_mask=token_mask,
        )

        attr_pred = dec_out['attr_pred']
        modality_pred = dec_out['modality_pred']

        masked_valid = mask_indices & token_mask
        visible_valid = (~mask_indices) & token_mask

        if masked_valid.any():
            loss_mask_attr = F.mse_loss(attr_pred[masked_valid], token_attrs[masked_valid])
            loss_modality = F.cross_entropy(modality_pred[masked_valid], modality_ids[masked_valid])
        else:
            loss_mask_attr = torch.tensor(0.0, device=token_attrs.device)
            loss_modality = torch.tensor(0.0, device=token_attrs.device)

        if visible_valid.any():
            loss_restore_attr = F.mse_loss(attr_pred[visible_valid], token_attrs[visible_valid])
        else:
            loss_restore_attr = torch.tensor(0.0, device=token_attrs.device)

        loss = (
            self.lambda_mask * loss_mask_attr +
            self.lambda_restore * loss_restore_attr +
            self.lambda_modality * loss_modality
        )

        mask_ratio_actual = masked_valid.float().sum() / token_mask.float().sum().clamp(min=1.0)

        return {
            'loss': loss,
            'loss_mask_attr': loss_mask_attr.detach(),
            'loss_restore_attr': loss_restore_attr.detach(),
            'loss_modality': loss_modality.detach(),
            'mask_ratio_actual': mask_ratio_actual.detach(),
        }