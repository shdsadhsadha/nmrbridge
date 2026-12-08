"""
工具函数
"""

import torch
import torch.nn.functional as F
import json
import os
import numpy as np


def compute_retrieval_metrics(z_nmr: torch.Tensor, z_mol: torch.Tensor, 
                               ks: list = [1, 5, 10]) -> dict:
    """
    计算检索准确率
    
    Args:
        z_nmr: (N, D) NMR embeddings
        z_mol: (N, D) 分子 embeddings
        ks: Top-k 列表
    Returns:
        {'top1': float, 'top5': float, 'top10': float}
    """
    z_nmr = F.normalize(z_nmr, dim=-1)
    z_mol = F.normalize(z_mol, dim=-1)
    sim = torch.mm(z_nmr, z_mol.t())  # (N, N)
    
    N = sim.size(0)
    labels = torch.arange(N, device=sim.device)
    
    results = {}
    for k in ks:
        topk_indices = sim.topk(k, dim=1).indices  # (N, k)
        correct = (topk_indices == labels.unsqueeze(1)).any(dim=1).float()
        results[f'top{k}'] = correct.mean().item()
    
    return results


def save_training_log(log_data: list, path: str):
    """保存训练日志"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(log_data, f, indent=2)


def count_parameters(model: torch.nn.Module) -> int:
    """统计模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)