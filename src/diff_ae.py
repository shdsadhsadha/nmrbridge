"""
扩散自编码器 (Diff-AE)

论文Figure 1(a)的实现：
- 分子编码器：将分子图压缩为条件向量（hidden_dim与后续对比学习一致）
- 图扩散解码器：在条件向量指导下从噪声重建分子图（可用较小维度省显存）

训练目标：能够从编码器产生的向量重建原始分子图

显存优化：
- 编码器保持256维（与后续阶段兼容）
- 解码器使用128维（只在预训练时使用，后续丢弃）
- 支持gradient checkpointing
- 支持梯度累积
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple
from torch_geometric.utils import to_dense_batch

from .mol_encoder import MolecularGraphEncoder, NUM_ATOM_FEATURES
from .graph_decoder import GraphDiffusionDecoder
from .diffusion_utils import DiscreteGraphDiffusion


# 定义原子和键的类型数
NUM_ATOM_TYPES = 13  # 12种常见原子 + 1个Other
NUM_BOND_TYPES = 5   # 无键, 单键, 双键, 三键, 芳香键


class DiffAE(nn.Module):
    """
    扩散自编码器

    按照论文第一阶段预训练策略：
    1. 分子编码器将分子图编码为条件向量 y
    2. 对分子图添加噪声得到 G_t
    3. 解码器在 y 的条件下预测干净图 G_0
    4. 交叉熵损失训练

    编码器维度与后续对比学习阶段保持一致，确保预训练权重可直接加载。
    解码器使用较小维度以节省显存，因为解码器只在预训练阶段使用。
    """

    def __init__(self,
                 # 编码器参数（与后续对比学习保持一致）
                 encoder_hidden_dim: int = 256,
                 encoder_num_layers: int = 4,
                 encoder_proj_dim: int = 256,
                 encoder_num_heads: int = 8,
                 # 解码器参数（可用较小维度省显存）
                 decoder_hidden_dim: int = 128,
                 decoder_num_layers: int = 4,
                 decoder_num_heads: int = 4,
                 # 扩散参数
                 num_timesteps: int = 500,
                 max_nodes: int = 40,
                 # 损失权重
                 edge_loss_weight: float = 1.0,
                 # 显存优化
                 use_gradient_checkpoint: bool = True):
        super().__init__()

        self.num_timesteps = num_timesteps
        self.max_nodes = max_nodes
        self.edge_loss_weight = edge_loss_weight

        # 分子编码器（hidden_dim=256，与对比学习阶段一致）
        self.encoder = MolecularGraphEncoder(
            hidden_dim=encoder_hidden_dim,
            num_layers=encoder_num_layers,
            proj_dim=encoder_proj_dim,
            num_heads=encoder_num_heads,
            use_gradient_checkpoint=use_gradient_checkpoint,
        )

        # 图扩散解码器（hidden_dim=128，只在预训练时使用）
        self.decoder = GraphDiffusionDecoder(
            num_node_types=NUM_ATOM_TYPES,
            num_edge_types=NUM_BOND_TYPES,
            hidden_dim=decoder_hidden_dim,
            cond_dim=encoder_proj_dim,      # 接收编码器输出，维度=256
            num_layers=decoder_num_layers,
            num_heads=decoder_num_heads,
            max_nodes=max_nodes,
            num_timesteps=num_timesteps,
        )

        # 离散扩散过程
        self.diffusion = DiscreteGraphDiffusion(
            num_node_types=NUM_ATOM_TYPES,
            num_edge_types=NUM_BOND_TYPES,
            num_timesteps=num_timesteps,
        )

    def _pyg_to_dense(self, batch_data) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        将PyG稀疏格式转为密集格式

        Returns:
            node_types: (B, max_N) 原子类型索引
            edge_types: (B, max_N, max_N) 边类型索引
            node_mask:  (B, max_N) bool
        """
        # 获取原子类型（从one-hot特征的前13维提取）
        num_atom_feat = min(batch_data.x.size(-1), NUM_ATOM_TYPES)
        atom_type_feat = batch_data.x[:, :num_atom_feat]
        atom_types = atom_type_feat.argmax(dim=-1)  # (total_atoms,)

        # 转为密集batch
        node_types, node_mask = to_dense_batch(
            atom_types, batch_data.batch,
            max_num_nodes=self.max_nodes
        )
        B, N = node_types.shape

        # 边类型（从edge_attr的前4维提取：单/双/三/芳香）
        edge_attr = batch_data.edge_attr
        if edge_attr is not None and edge_attr.size(0) > 0 and edge_attr.size(-1) >= 4:
            edge_types_sparse = edge_attr[:, :4].argmax(dim=-1) + 1  # +1因为0=无边
        elif edge_attr is not None and edge_attr.size(0) > 0:
            edge_types_sparse = torch.ones(edge_attr.size(0),
                                           dtype=torch.long,
                                           device=edge_attr.device)
        else:
            # 无边的情况
            edge_types = torch.zeros(B, N, N, dtype=torch.long, device=node_types.device)
            return node_types, edge_types, node_mask

        # 转为密集邻接矩阵
        edge_types = torch.zeros(B, N, N, dtype=torch.long, device=node_types.device)

        edge_index = batch_data.edge_index
        batch_idx = batch_data.batch

        # 计算每个图的节点起始偏移
        num_nodes_per_graph = torch.bincount(batch_idx, minlength=B)
        cumsum = torch.zeros(B, device=node_types.device, dtype=torch.long)
        if B > 1:
            cumsum[1:] = num_nodes_per_graph[:-1].cumsum(0)

        # 映射到密集矩阵
        src, dst = edge_index
        src_batch = batch_idx[src]
        src_local = src - cumsum[src_batch]
        dst_local = dst - cumsum[src_batch]

        # 确保索引在范围内
        valid = (src_local < N) & (dst_local < N) & (src_local >= 0) & (dst_local >= 0)
        if valid.any():
            edge_types[src_batch[valid], src_local[valid], dst_local[valid]] = edge_types_sparse[valid]

        return node_types, edge_types, node_mask

    def forward(self, batch_data) -> Dict[str, torch.Tensor]:
        """
        Diff-AE前向传播

        Args:
            batch_data: PyG Batch对象
        Returns:
            字典包含 loss, node_loss, edge_loss, z_mol
        """
        device = batch_data.x.device

        # 1. 编码器：获取条件向量
        z_mol = self.encoder(batch_data)  # (B, proj_dim=256)
        B = z_mol.size(0)

        # 2. 转换为密集格式
        node_types_clean, edge_types_clean, node_mask = self._pyg_to_dense(batch_data)
        N = node_types_clean.size(1)

        # 3. 随机采样时间步
        t = torch.randint(1, self.num_timesteps + 1, (B,), device=device)

        # 4. 前向扩散：添加噪声
        node_types_noisy = self.diffusion.q_sample(node_types_clean, t, is_node=True)

        edge_flat_clean = edge_types_clean.view(B, -1)
        edge_flat_noisy = self.diffusion.q_sample(edge_flat_clean, t, is_node=False)
        edge_types_noisy = edge_flat_noisy.view(B, N, N)

        # 5. 解码器：预测干净图
        node_logits, edge_logits = self.decoder(
            node_types_noisy, edge_types_noisy, t, z_mol, node_mask
        )
        # node_logits: (B, N, NUM_ATOM_TYPES)
        # edge_logits: (B, N, N, NUM_BOND_TYPES)

        # 6. 计算损失（只在有效位置计算）
        # 节点损失：只对有效节点计算
        if node_mask.any():
            node_loss = F.cross_entropy(
                node_logits[node_mask],
                node_types_clean[node_mask],
            )
        else:
            node_loss = torch.tensor(0.0, device=device)

        # 边损失：只对有效节点对计算
        edge_mask = node_mask.unsqueeze(-1) & node_mask.unsqueeze(-2)  # (B, N, N)
        if edge_mask.any():
            edge_loss = F.cross_entropy(
                edge_logits[edge_mask],
                edge_types_clean[edge_mask],
            )
        else:
            edge_loss = torch.tensor(0.0, device=device)

        # 总损失
        loss = node_loss + self.edge_loss_weight * edge_loss

        return {
            'loss': loss,
            'node_loss': node_loss.detach(),
            'edge_loss': edge_loss.detach(),
            'z_mol': z_mol.detach(),
        }

    @torch.no_grad()
    def sample(self, cond: torch.Tensor, num_nodes: int = 20,
               num_steps: int = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        条件生成：从条件向量生成分子图（推理时使用）

        Args:
            cond: (B, proj_dim) 条件向量
            num_nodes: 生成的节点数
            num_steps: 去噪步数（默认使用全部）
        Returns:
            node_types: (B, num_nodes)
            edge_types: (B, num_nodes, num_nodes)
        """
        B = cond.size(0)
        device = cond.device

        if num_steps is None:
            num_steps = self.num_timesteps

        # 从先验分布初始化
        node_types = torch.randint(0, NUM_ATOM_TYPES, (B, num_nodes), device=device)
        edge_types = torch.randint(0, NUM_BOND_TYPES, (B, num_nodes, num_nodes), device=device)
        node_mask = torch.ones(B, num_nodes, dtype=torch.bool, device=device)

        # 逐步去噪
        for step in range(num_steps, 0, -1):
            t = torch.full((B,), step, device=device, dtype=torch.long)

            node_logits, edge_logits = self.decoder(node_types, edge_types, t, cond, node_mask)

            if step > 1:
                node_probs = F.softmax(node_logits, dim=-1)
                edge_probs = F.softmax(edge_logits, dim=-1)
                node_types = torch.multinomial(
                    node_probs.view(-1, NUM_ATOM_TYPES), 1
                ).view(B, num_nodes)
                edge_types = torch.multinomial(
                    edge_probs.view(-1, NUM_BOND_TYPES), 1
                ).view(B, num_nodes, num_nodes)
            else:
                node_types = node_logits.argmax(dim=-1)
                edge_types = edge_logits.argmax(dim=-1)

        return node_types, edge_types