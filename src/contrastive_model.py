"""
对比学习模型

功能：
- 分子编码器已预训练并冻结
- 只训练NMR编码器，使其特征空间对齐到分子编码器的特征空间
- 使用InfoNCE损失
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .nmr_encoder_full import NMREncoder
from .mol_encoder import MolecularGraphEncoder


class InfoNCELoss(nn.Module):
    """
    InfoNCE对比损失
    """

    def __init__(self, temperature: float = 0.07, learnable: bool = True,
                 symmetric: bool = False):
        super().__init__()
        self.symmetric = symmetric

        if learnable:
            self.log_temp = nn.Parameter(torch.tensor(np.log(temperature)))
        else:
            self.register_buffer('log_temp', torch.tensor(np.log(temperature)))

    @property
    def temperature(self):
        # 限制 log_temp 范围，防止极端值
        clamped = self.log_temp.clamp(-4.6, 0.0)
        return torch.exp(clamped)

    def forward(self, z_nmr: torch.Tensor, z_mol: torch.Tensor) -> torch.Tensor:
        # 清除残留 NaN
        z_nmr = z_nmr.nan_to_num(0.0)
        z_mol = z_mol.nan_to_num(0.0)

        # 安全归一化：加 epsilon 防止全零向量
        z_nmr = F.normalize(z_nmr + 1e-8, dim=-1)
        z_mol = F.normalize(z_mol + 1e-8, dim=-1)

        sim = torch.mm(z_nmr, z_mol.t()) / self.temperature
        sim = sim.clamp(-100, 100)

        labels = torch.arange(z_nmr.size(0), device=z_nmr.device)

        loss_n2m = F.cross_entropy(sim, labels)

        if self.symmetric:
            loss_m2n = F.cross_entropy(sim.t(), labels)
            return (loss_n2m + loss_m2n) / 2
        else:
            return loss_n2m


class NMRMolCLR(nn.Module):
    """
    NMR-Molecule Contrastive Learning of Representations
    """

    def __init__(self, d_model: int = 256, proj_dim: int = 256,
                 mol_hidden_dim: int = 256, mol_num_layers: int = 4,
                 temperature: float = 0.07, learnable_temp: bool = True,
                 modality_dropout: float = 0.3, num_encoder_layers: int = 2,
                 nhead: int = 4, num_rbf_centers: int = 128,
                 freeze_mol_encoder: bool = True,
                 symmetric_loss: bool = False):
        super().__init__()

        self.freeze_mol = freeze_mol_encoder

        # NMR编码器（可训练）
        self.nmr_encoder = NMREncoder(
            d_model=d_model, nhead=nhead,
            num_layers=num_encoder_layers,
            num_rbf_centers=num_rbf_centers,
            proj_dim=proj_dim,
            dropout_modality=modality_dropout
        )

        # 分子编码器（预训练后冻结）
        self.mol_encoder = MolecularGraphEncoder(
            hidden_dim=mol_hidden_dim,
            num_layers=mol_num_layers,
            proj_dim=proj_dim
        )

        # 损失函数
        self.loss_fn = InfoNCELoss(temperature, learnable_temp, symmetric_loss)

    def load_pretrained_mol_encoder(self, pretrain_path: str):
        """加载预训练的分子编码器权重"""
        print(f"[NMRMolCLR] 加载预训练分子编码器: {pretrain_path}")
        checkpoint = torch.load(pretrain_path, map_location='cpu', weights_only=False)

        if 'encoder_state_dict' in checkpoint:
            state_dict = checkpoint['encoder_state_dict']
        elif 'model_state_dict' in checkpoint:
            full_state = checkpoint['model_state_dict']
            state_dict = {}
            prefix = 'encoder.'
            for k, v in full_state.items():
                if k.startswith(prefix):
                    state_dict[k[len(prefix):]] = v
        else:
            raise KeyError("检查点中找不到编码器权重")

        missing, unexpected = self.mol_encoder.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"  警告：缺少的键: {missing}")
        if unexpected:
            print(f"  警告：多余的键: {unexpected}")

        print(f"  成功加载预训练权重")

        if self.freeze_mol:
            self.mol_encoder.freeze()

    def forward(self, nmr_batch: dict, mol_batch) -> dict:
        """对比学习前向传播"""
        z_nmr = self.nmr_encoder(nmr_batch)

        if self.freeze_mol:
            with torch.no_grad():
                z_mol = self.mol_encoder(mol_batch)
        else:
            z_mol = self.mol_encoder(mol_batch)

        loss = self.loss_fn(z_nmr, z_mol)

        return {
            'loss': loss,
            'z_nmr': z_nmr.detach(),
            'z_mol': z_mol.detach(),
            'temperature': self.loss_fn.temperature.item()
        }

    def get_nmr_distillation_features(self, nmr_batch: dict) -> torch.Tensor:
        """获取NMR蒸馏特征"""
        return self.nmr_encoder.get_nmr_features_for_distillation(nmr_batch)

    def get_trainable_params(self):
        """获取可训练参数"""
        params = list(self.nmr_encoder.parameters())
        params += list(self.loss_fn.parameters())
        return [p for p in params if p.requires_grad]