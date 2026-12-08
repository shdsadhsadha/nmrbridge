"""
分子图编码器预训练模块

支持两种预训练方式：
1. Diff-AE（论文方式）：分子编码器+图解码器联合训练
2. GraphCL（简化替代）：图对比学习

优化：
- 数据预缓存：首次运行解析JSON+构建图后保存为.pt文件，后续直接加载
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
import random
import os
from torch_geometric.data import Data, Batch
from torch.utils.data import Dataset
from typing import Optional, List, Tuple
import json
from tqdm import tqdm


# ==================== Diff-AE 预训练数据集（带缓存） ====================

class MolGraphDiffAEDataset(Dataset):
    """
    Diff-AE预训练数据集
    
    优化：首次运行时将解析结果缓存为 .pt 文件，
    后续运行直接加载，省去 JSON 解析和图构建的时间。
    """
    
    def __init__(self, data_path: str, max_samples: int = None):
        from .mol_encoder import smiles_to_graph
        
        self.graphs = []
        
        # 缓存路径：train.jsonl → train_mol_graphs.pt
        cache_path = data_path.replace('.jsonl', '_mol_graphs.pt')
        
        # 如果有 max_samples 限制（调试模式），不使用缓存
        use_cache = (max_samples is None)
        
        if use_cache and os.path.exists(cache_path):
            # ===== 直接加载缓存 =====
            print(f"[DiffAE Dataset] 加载缓存: {cache_path}")
            load_start = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
            
            self.graphs = torch.load(cache_path, weights_only=False)
            print(f"  加载完成: {len(self.graphs)} 个图")
        else:
            # ===== 首次运行：解析并构建图 =====
            print(f"[DiffAE Dataset] 加载数据: {data_path}")
            with open(data_path, 'r') as f:
                lines = f.readlines()
            
            if max_samples:
                lines = lines[:max_samples]
            
            skipped = 0
            for line in tqdm(lines, desc="构建分子图"):
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                    smiles = raw.get('smiles', '')
                    if not smiles:
                        skipped += 1
                        continue
                    graph = smiles_to_graph(smiles)
                    if graph is None:
                        skipped += 1
                        continue
                    self.graphs.append(graph)
                except Exception:
                    skipped += 1
            
            print(f"  成功加载: {len(self.graphs)}, 跳过: {skipped}")
            
            # 保存缓存（仅完整数据时）
            if use_cache:
                print(f"  保存缓存: {cache_path}")
                torch.save(self.graphs, cache_path)
                cache_size_mb = os.path.getsize(cache_path) / (1024 * 1024)
                print(f"  缓存大小: {cache_size_mb:.1f} MB")
    
    def __len__(self):
        return len(self.graphs)
    
    def __getitem__(self, idx):
        return self.graphs[idx]


def diff_ae_collate_fn(batch: List[Data]) -> Batch:
    """Diff-AE的collate函数：直接将图列表合并为PyG Batch"""
    return Batch.from_data_list(batch)


# ==================== 图增强方法 ====================

def drop_nodes(data: Data, drop_rate: float = 0.1) -> Data:
    """
    随机删除节点（及其关联的边）
    """
    num_nodes = data.x.size(0)
    num_drop = max(1, int(num_nodes * drop_rate))
    num_keep = num_nodes - num_drop
    
    if num_keep < 1:
        return data
    
    keep_idx = torch.randperm(num_nodes)[:num_keep].sort().values
    
    node_map = torch.full((num_nodes,), -1, dtype=torch.long)
    node_map[keep_idx] = torch.arange(num_keep)
    
    new_x = data.x[keep_idx]
    
    edge_index = data.edge_index
    edge_attr = data.edge_attr
    
    if edge_index.size(1) > 0:
        mask = (node_map[edge_index[0]] >= 0) & (node_map[edge_index[1]] >= 0)
        new_edge_index = node_map[edge_index[:, mask]]
        new_edge_attr = edge_attr[mask] if edge_attr is not None else None
    else:
        new_edge_index = edge_index
        new_edge_attr = edge_attr
    
    return Data(x=new_x, edge_index=new_edge_index, edge_attr=new_edge_attr)


def drop_edges(data: Data, drop_rate: float = 0.2) -> Data:
    """
    随机删除边
    """
    edge_index = data.edge_index
    edge_attr = data.edge_attr
    num_edges = edge_index.size(1)
    
    if num_edges == 0:
        return data
    
    num_keep = max(2, int(num_edges * (1 - drop_rate)))
    keep_idx = torch.randperm(num_edges)[:num_keep].sort().values
    
    new_edge_index = edge_index[:, keep_idx]
    new_edge_attr = edge_attr[keep_idx] if edge_attr is not None else None
    
    return Data(x=data.x.clone(), edge_index=new_edge_index, edge_attr=new_edge_attr)


def mask_node_features(data: Data, mask_rate: float = 0.15) -> Data:
    """
    随机遮蔽节点特征（置零）
    """
    new_x = data.x.clone()
    num_nodes = new_x.size(0)
    num_mask = max(1, int(num_nodes * mask_rate))
    
    mask_idx = torch.randperm(num_nodes)[:num_mask]
    new_x[mask_idx] = 0.0
    
    return Data(
        x=new_x,
        edge_index=data.edge_index.clone(),
        edge_attr=data.edge_attr.clone() if data.edge_attr is not None else None
    )


def augment_graph(data: Data,
                  drop_node_rate: float = 0.1,
                  drop_edge_rate: float = 0.2,
                  mask_node_rate: float = 0.15) -> Data:
    """
    对分子图施加随机增强组合
    """
    augmentations = []
    
    if drop_node_rate > 0:
        augmentations.append(('drop_node', drop_node_rate))
    if drop_edge_rate > 0:
        augmentations.append(('drop_edge', drop_edge_rate))
    if mask_node_rate > 0:
        augmentations.append(('mask_node', mask_node_rate))
    
    if not augmentations:
        return Data(
            x=data.x.clone(),
            edge_index=data.edge_index.clone(),
            edge_attr=data.edge_attr.clone() if data.edge_attr is not None else None
        )
    
    num_augs = random.randint(1, min(2, len(augmentations)))
    selected = random.sample(augmentations, num_augs)
    
    result = Data(
        x=data.x.clone(),
        edge_index=data.edge_index.clone(),
        edge_attr=data.edge_attr.clone() if data.edge_attr is not None else None
    )
    
    for aug_name, rate in selected:
        if aug_name == 'drop_node':
            result = drop_nodes(result, rate)
        elif aug_name == 'drop_edge':
            result = drop_edges(result, rate)
        elif aug_name == 'mask_node':
            result = mask_node_features(result, rate)
    
    return result


# ==================== GraphCL 预训练用数据集（带缓存） ====================

class MolGraphPretrainDataset(Dataset):
    """
    分子图预训练数据集（GraphCL模式，带缓存）
    """
    
    def __init__(self, data_path: str, max_samples: int = None,
                 drop_node_rate: float = 0.1,
                 drop_edge_rate: float = 0.2,
                 mask_node_rate: float = 0.15):
        from .mol_encoder import smiles_to_graph
        
        self.drop_node_rate = drop_node_rate
        self.drop_edge_rate = drop_edge_rate
        self.mask_node_rate = mask_node_rate
        self.graphs = []
        
        # 缓存路径（与DiffAE共享同一缓存）
        cache_path = data_path.replace('.jsonl', '_mol_graphs.pt')
        use_cache = (max_samples is None)
        
        if use_cache and os.path.exists(cache_path):
            print(f"[GraphCL Dataset] 加载缓存: {cache_path}")
            self.graphs = torch.load(cache_path, weights_only=False)
            print(f"  加载完成: {len(self.graphs)} 个图")
        else:
            print(f"[GraphCL Dataset] 加载数据: {data_path}")
            with open(data_path, 'r') as f:
                lines = f.readlines()
            
            if max_samples:
                lines = lines[:max_samples]
            
            skipped = 0
            for line in tqdm(lines, desc="构建分子图"):
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                    smiles = raw.get('smiles', '')
                    if not smiles:
                        skipped += 1
                        continue
                    graph = smiles_to_graph(smiles)
                    if graph is None:
                        skipped += 1
                        continue
                    self.graphs.append(graph)
                except Exception:
                    skipped += 1
            
            print(f"  成功加载: {len(self.graphs)}, 跳过: {skipped}")
            
            if use_cache:
                print(f"  保存缓存: {cache_path}")
                torch.save(self.graphs, cache_path)
                cache_size_mb = os.path.getsize(cache_path) / (1024 * 1024)
                print(f"  缓存大小: {cache_size_mb:.1f} MB")
    
    def __len__(self):
        return len(self.graphs)
    
    def __getitem__(self, idx):
        graph = self.graphs[idx]
        view1 = augment_graph(graph, self.drop_node_rate,
                              self.drop_edge_rate, self.mask_node_rate)
        view2 = augment_graph(graph, self.drop_node_rate,
                              self.drop_edge_rate, self.mask_node_rate)
        return view1, view2


def mol_pretrain_collate_fn(batch):
    """将两个视图分别batch化（GraphCL用）"""
    views1, views2 = zip(*batch)
    batch1 = Batch.from_data_list(list(views1))
    batch2 = Batch.from_data_list(list(views2))
    return batch1, batch2


# ==================== 图对比学习模型 ====================

class GraphCL(nn.Module):
    """
    图对比学习模型（作为Diff-AE的备选方案）
    """
    
    def __init__(self, encoder, proj_dim: int = 256, temperature: float = 0.2):
        super().__init__()
        self.encoder = encoder
        self.temperature = temperature
        
        hidden_dim = encoder.hidden_dim
        self.pretrain_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, proj_dim),
        )
    
    def forward(self, batch1, batch2):
        z1 = self._encode(batch1)
        z2 = self._encode(batch2)
        
        z1 = self.pretrain_proj(z1)
        z2 = self.pretrain_proj(z2)
        
        z1 = F.normalize(z1, dim=-1)
        z2 = F.normalize(z2, dim=-1)
        
        loss = self._infonce_loss(z1, z2)
        
        return {
            'loss': loss,
            'z1': z1.detach(),
            'z2': z2.detach(),
        }
    
    def _encode(self, batch_data):
        return self.encoder.encode_features(batch_data)
    
    def _infonce_loss(self, z1, z2):
        B = z1.size(0)
        z = torch.cat([z1, z2], dim=0)
        sim = torch.mm(z, z.t()) / self.temperature
        
        labels = torch.cat([
            torch.arange(B, 2 * B),
            torch.arange(0, B),
        ]).to(z.device)
        
        mask = torch.eye(2 * B, dtype=torch.bool, device=z.device)
        sim.masked_fill_(mask, -1e9)
        
        loss = F.cross_entropy(sim, labels)
        return loss