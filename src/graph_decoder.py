"""
图扩散解码器

基于Graph Transformer的去噪网络，参照论文Figure 1(d)
使用FiLM (Feature-wise Linear Modulation) 注入条件信息
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import to_dense_batch, to_dense_adj
from typing import Tuple, Optional


class FiLM(nn.Module):
    """
    Feature-wise Linear Modulation
    
    论文公式(15): FiLM(X1, X2) = X1 @ W1 + (X1 @ W2) ⊙ X2 + b
    用条件向量调制特征
    """
    
    def __init__(self, in_dim: int, cond_dim: int, out_dim: int):
        super().__init__()
        self.W1 = nn.Linear(in_dim, out_dim)
        self.W2 = nn.Linear(in_dim, out_dim)
        self.cond_proj = nn.Linear(cond_dim, out_dim)
    
    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (..., in_dim) 输入特征
            cond: (..., cond_dim) 条件向量
        Returns:
            (..., out_dim)
        """
        scale = self.W2(x)
        cond_feat = self.cond_proj(cond)
        return self.W1(x) + scale * cond_feat


class GraphTransformerLayer(nn.Module):
    """
    Graph Transformer层 + FiLM条件注入
    
    参照论文Figure 1(d)的架构
    """
    
    def __init__(self, hidden_dim: int, num_heads: int = 8, 
                 cond_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        # 节点自注意力
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim)
        
        # 边特征用于调制注意力
        self.edge_proj = nn.Linear(hidden_dim, num_heads)
        
        # FiLM条件注入
        self.film_node = FiLM(hidden_dim, cond_dim, hidden_dim)
        self.film_edge = FiLM(hidden_dim, cond_dim, hidden_dim)
        
        # FFN
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )
        
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm_edge = nn.LayerNorm(hidden_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)
    
    def forward(self, node_feat: torch.Tensor, edge_feat: torch.Tensor,
                cond: torch.Tensor, node_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            node_feat: (B, N, hidden_dim) 节点特征
            edge_feat: (B, N, N, hidden_dim) 边特征
            cond: (B, cond_dim) 条件向量（来自分子编码器）
            node_mask: (B, N) bool, True=有效节点
        Returns:
            node_feat, edge_feat: 更新后的特征
        """
        B, N, D = node_feat.shape
        
        # 1. 自注意力
        residual = node_feat
        node_feat = self.norm1(node_feat)
        
        Q = self.q_proj(node_feat).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(node_feat).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(node_feat).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 注意力分数 + 边特征偏置
        attn = torch.matmul(Q, K.transpose(-2, -1)) / self.scale  # (B, heads, N, N)
        edge_bias = self.edge_proj(edge_feat).permute(0, 3, 1, 2)  # (B, heads, N, N)
        attn = attn + edge_bias
        
        # 应用mask
        attn_mask = ~(node_mask.unsqueeze(1).unsqueeze(2) & node_mask.unsqueeze(1).unsqueeze(3))
        mask_value = torch.finfo(attn.dtype).min
        attn = attn.masked_fill(attn_mask, mask_value)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        out = self.o_proj(out)
        
        # FiLM条件调制
        cond_expanded = cond.unsqueeze(1).expand(-1, N, -1)
        node_feat = self.film_node(residual + self.dropout(out), cond_expanded)
        
        # 2. FFN
        residual = node_feat
        node_feat = residual + self.ffn(self.norm2(node_feat))
        
        # 3. 边特征更新（基于注意力分数和条件）
        edge_residual = edge_feat
        edge_feat = self.norm_edge(edge_feat)
        # 从节点对构建边特征
        node_i = node_feat.unsqueeze(2).expand(-1, -1, N, -1)
        node_j = node_feat.unsqueeze(1).expand(-1, N, -1, -1)
        edge_update = node_i + node_j  # 简化：加和
        cond_edge = cond.unsqueeze(1).unsqueeze(2).expand(-1, N, N, -1)
        edge_feat = self.film_edge(edge_residual + 0.1 * edge_update, cond_edge)
        
        return node_feat, edge_feat


class GraphDiffusionDecoder(nn.Module):
    """
    图扩散解码器
    
    输入：噪声图 G_t + 条件向量 y + 时间步 t
    输出：预测的干净图 G_0 的概率分布
    """
    
    def __init__(self, 
                 num_node_types: int,
                 num_edge_types: int,
                 hidden_dim: int = 256,
                 cond_dim: int = 256,
                 num_layers: int = 6,
                 num_heads: int = 8,
                 max_nodes: int = 50,
                 num_timesteps: int = 500):
        super().__init__()
        
        self.num_node_types = num_node_types
        self.num_edge_types = num_edge_types
        self.hidden_dim = hidden_dim
        self.max_nodes = max_nodes
        
        # 输入嵌入
        self.node_emb = nn.Embedding(num_node_types, hidden_dim)
        self.edge_emb = nn.Embedding(num_edge_types, hidden_dim)
        
        # 时间步嵌入（正弦位置编码）
        self.time_emb = nn.Sequential(
            SinusoidalPosEmb(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        
        # 条件投影
        self.cond_proj = nn.Linear(cond_dim, hidden_dim)
        
        # Graph Transformer层
        self.layers = nn.ModuleList([
            GraphTransformerLayer(hidden_dim, num_heads, hidden_dim)
            for _ in range(num_layers)
        ])
        
        # 输出头
        self.node_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_node_types),
        )
        
        self.edge_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_edge_types),
        )
    
    def forward(self, node_types: torch.Tensor, edge_types: torch.Tensor,
                t: torch.Tensor, cond: torch.Tensor,
                node_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            node_types: (B, N) 噪声节点类型
            edge_types: (B, N, N) 噪声边类型
            t: (B,) 时间步
            cond: (B, cond_dim) 条件向量（来自分子编码器）
            node_mask: (B, N) bool
        Returns:
            node_logits: (B, N, num_node_types)
            edge_logits: (B, N, N, num_edge_types)
        """
        B, N = node_types.shape
        
        # 嵌入
        node_feat = self.node_emb(node_types)  # (B, N, D)
        edge_feat = self.edge_emb(edge_types)  # (B, N, N, D)
        
        # 时间嵌入 + 条件嵌入 → 联合条件
        time_feat = self.time_emb(t)  # (B, D)
        cond_feat = self.cond_proj(cond)  # (B, D)
        combined_cond = time_feat + cond_feat  # (B, D)
        
        # 注入到节点特征
        node_feat = node_feat + combined_cond.unsqueeze(1)
        
        # Graph Transformer处理
        for layer in self.layers:
            node_feat, edge_feat = layer(node_feat, edge_feat, combined_cond, node_mask)
        
        # 预测
        node_logits = self.node_head(node_feat)
        edge_logits = self.edge_head(edge_feat)
        
        return node_logits, edge_logits


class SinusoidalPosEmb(nn.Module):
    """正弦位置编码（用于时间步）"""
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
    
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t.unsqueeze(-1).float() * emb.unsqueeze(0)
        emb = torch.cat([emb.sin(), emb.cos()], dim=-1)
        return emb