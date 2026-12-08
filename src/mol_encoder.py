"""
分子图编码器

功能：将SMILES字符串转为分子图，用Graph Transformer编码为向量

架构：Graph Transformer（与论文一致）
  - 全局自注意力：每个原子关注所有原子
  - 边特征作为注意力偏置：化学键信息调制注意力分数
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, List
from rdkit import Chem
from torch_geometric.data import Data, Batch
from torch_geometric.utils import to_dense_batch
from torch.utils.checkpoint import checkpoint as gradient_checkpoint


# ==================== 原子/键特征定义（保持不变） ====================

ATOM_TYPES = ['C', 'N', 'O', 'S', 'F', 'Cl', 'Br', 'I', 'P', 'Si', 'B', 'Se']
NUM_ATOM_FEATURES = len(ATOM_TYPES) + 1 + 7
NUM_BOND_FEATURES = 6


def get_atom_features(atom) -> List[float]:
    """提取原子特征向量 (维度: 20)"""
    atom_type = [0.0] * (len(ATOM_TYPES) + 1)
    symbol = atom.GetSymbol()
    if symbol in ATOM_TYPES:
        atom_type[ATOM_TYPES.index(symbol)] = 1.0
    else:
        atom_type[-1] = 1.0

    extra = [
        atom.GetDegree() / 6.0,
        atom.GetFormalCharge() / 2.0,
        atom.GetNumRadicalElectrons() / 2.0,
        float(atom.GetIsAromatic()),
        float(atom.IsInRing()),
        atom.GetTotalNumHs() / 4.0,
        (atom.GetMass() - 12.0) / 100.0,
    ]
    return atom_type + extra


def get_bond_features(bond) -> List[float]:
    """提取键特征向量 (维度: 6)"""
    bt = bond.GetBondType()
    return [
        float(bt == Chem.rdchem.BondType.SINGLE),
        float(bt == Chem.rdchem.BondType.DOUBLE),
        float(bt == Chem.rdchem.BondType.TRIPLE),
        float(bt == Chem.rdchem.BondType.AROMATIC),
        float(bond.GetIsConjugated()),
        float(bond.IsInRing()),
    ]


def smiles_to_graph(smiles: str) -> Optional[Data]:
    """将SMILES字符串转为PyTorch Geometric的Data对象"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    x = []
    for atom in mol.GetAtoms():
        x.append(get_atom_features(atom))
    x = torch.tensor(x, dtype=torch.float)

    edge_index = []
    edge_attr = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bf = get_bond_features(bond)
        edge_index.extend([[i, j], [j, i]])
        edge_attr.extend([bf, bf])

    if len(edge_index) == 0:
        edge_index = torch.zeros(2, 0, dtype=torch.long)
        edge_attr = torch.zeros(0, NUM_BOND_FEATURES, dtype=torch.float)
    else:
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr, dtype=torch.float)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


# ==================== Graph Transformer 层 ====================

class GraphTransformerLayer(nn.Module):
    """
    Graph Transformer 层 + 边偏置注意力

    优化：
    - 使用 float16 计算注意力矩阵以节省显存
    - 支持 gradient checkpointing
    """

    def __init__(self, hidden_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        assert hidden_dim % num_heads == 0

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim)

        # 边特征 → 注意力偏置（每个head一个偏置标量）
        self.edge_proj = nn.Linear(hidden_dim, num_heads)

        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),   # ★ 从4x改为2x减少显存
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),   # ★ 对应修改
            nn.Dropout(dropout),
        )

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)

    def forward(self, x: torch.Tensor, edge_feat: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:         (B, N, D)    节点特征
            edge_feat: (B, N, N, D) 边特征（密集格式）
            mask:      (B, N)       bool, True=有效节点
        """
        B, N, D = x.shape

        # ===== 1. 多头自注意力 + 边偏置 =====
        residual = x
        x = self.norm1(x)

        Q = self.q_proj(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        # ★ 注意力分数用 float32 保持精度
        attn = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        # 边偏置：只在有边的位置计算（节省显存）
        edge_bias = self.edge_proj(edge_feat).permute(0, 3, 1, 2)
        attn = attn + edge_bias

        # 应用mask
        attn_mask = ~(mask.unsqueeze(1).unsqueeze(2) & mask.unsqueeze(1).unsqueeze(3))
        mask_value = torch.finfo(attn.dtype).min
        attn = attn.masked_fill(attn_mask, mask_value)

        attn = F.softmax(attn, dim=-1)
        attn = attn.nan_to_num(0.0) 
        attn = self.dropout(attn)

        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        out = self.o_proj(out)

        x = residual + self.dropout(out)

        # ===== 2. FFN =====
        residual = x
        x = residual + self.ffn(self.norm2(x))

        return x


# ==================== Graph Transformer 分子编码器 ====================

class MolecularGraphEncoder(nn.Module):
    """
    基于Graph Transformer的分子图编码器

    显存优化：
    - 支持 gradient checkpointing（训练时用时间换显存）
    - FFN 从 4x 缩减到 2x
    - max_nodes 限制密集矩阵大小
    """

    def __init__(self, hidden_dim: int = 256, num_layers: int = 4,
                 proj_dim: int = 256, num_heads: int = 8,
                 use_gradient_checkpoint: bool = False):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.use_gradient_checkpoint = use_gradient_checkpoint

        self.atom_emb = nn.Linear(NUM_ATOM_FEATURES, hidden_dim)
        self.edge_emb = nn.Linear(NUM_BOND_FEATURES, hidden_dim)

        self.layers = nn.ModuleList([
            GraphTransformerLayer(hidden_dim, num_heads)
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(hidden_dim)

        self.projection_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, proj_dim),
            nn.LayerNorm(proj_dim)
        )

    def _sparse_to_dense_edge_feat(self, edge_index: torch.Tensor,
                                    edge_attr: torch.Tensor,
                                    batch: torch.Tensor,
                                    max_num_nodes: int) -> torch.Tensor:
        """将PyG稀疏边特征转为密集格式 (B, N, N, D)"""
        B = batch.max().item() + 1
        D = edge_attr.size(-1)

        edge_feat = torch.zeros(B, max_num_nodes, max_num_nodes, D,
                                device=edge_attr.device, dtype=edge_attr.dtype)

        num_nodes_per_graph = torch.bincount(batch, minlength=B)
        node_offset = torch.zeros(B, device=batch.device, dtype=torch.long)
        node_offset[1:] = num_nodes_per_graph[:-1].cumsum(0)

        src, dst = edge_index
        graph_idx = batch[src]
        src_local = src - node_offset[graph_idx]
        dst_local = dst - node_offset[graph_idx]

        valid = (src_local < max_num_nodes) & (dst_local < max_num_nodes)
        edge_feat[graph_idx[valid], src_local[valid], dst_local[valid]] = edge_attr[valid]

        return edge_feat

    def _run_layer(self, layer, x_dense, edge_feat_dense, node_mask):
        """单层前向传播（可选gradient checkpoint）"""
        if self.use_gradient_checkpoint and self.training:
            # gradient checkpoint 不支持布尔tensor，需要转换
            return gradient_checkpoint(
                layer, x_dense, edge_feat_dense, node_mask,
                use_reentrant=False
            )
        else:
            return layer(x_dense, edge_feat_dense, node_mask)

    def encode_features(self, batch_data) -> torch.Tensor:
        """
        获取 projection_head 之前的图级别表示

        Args:
            batch_data: PyG Batch对象
        Returns:
            h: (B, hidden_dim)
        """
        x = self.atom_emb(batch_data.x)
        edge_attr = self.edge_emb(batch_data.edge_attr)

        x_dense, node_mask = to_dense_batch(x, batch_data.batch)
        B, N, D = x_dense.shape

        edge_feat_dense = self._sparse_to_dense_edge_feat(
            batch_data.edge_index, edge_attr, batch_data.batch, N
        )

        # Graph Transformer 层（支持 gradient checkpoint）
        for layer in self.layers:
            x_dense = self._run_layer(layer, x_dense, edge_feat_dense, node_mask)

        x_dense = self.final_norm(x_dense)

        # 全局平均池化
        mask_float = node_mask.unsqueeze(-1).float()
        h = (x_dense * mask_float).sum(dim=1) / mask_float.sum(dim=1).clamp(min=1)
        h = h.nan_to_num(0.0)
        return h

    def forward(self, batch_data) -> torch.Tensor:
        """完整前向传播：编码 + 投影"""
        h = self.encode_features(batch_data)
        z_mol = self.projection_head(h)
        return z_mol

    def freeze(self):
        """冻结所有参数"""
        for param in self.parameters():
            param.requires_grad = False
        self.eval()
        print(f"[MolEncoder] 已冻结 (Graph Transformer)，参数量: "
              f"{sum(p.numel() for p in self.parameters()):,}")

    def unfreeze(self):
        """解冻所有参数"""
        for param in self.parameters():
            param.requires_grad = True
        self.train()