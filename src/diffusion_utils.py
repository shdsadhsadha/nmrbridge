"""
离散图扩散工具

实现论文Section 4.2的离散扩散过程：
- 前向扩散：逐步向分子图添加噪声
- 后向去噪：从噪声图恢复干净图
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional


class DiscreteGraphDiffusion(nn.Module):
    """
    离散图扩散模型
    
    按照论文公式(1)和(2)：
    - Q^t = α^t * I + (1 - α^t) * 1 * m'
    - α^t = cos(0.5π * (t/T + s) / (1 + s))^2
    
    其中 m 是节点/边类型的边际分布
    """
    
    def __init__(self, 
                 num_node_types: int,      # 节点类型数（包含mask类型）
                 num_edge_types: int,      # 边类型数（包含无边和mask）
                 num_timesteps: int = 500,
                 s: float = 0.008):        # cosine schedule的偏移
        super().__init__()
        
        self.num_node_types = num_node_types
        self.num_edge_types = num_edge_types
        self.num_timesteps = num_timesteps
        self.s = s
        
        # 预计算 alpha_t 和 Q_bar_t
        self._precompute_schedules()
    
    def _precompute_schedules(self):
        """预计算扩散调度参数"""
        T = self.num_timesteps
        s = self.s
        
        # cosine schedule: α_t
        t = torch.arange(T + 1, dtype=torch.float64)
        alpha_t = torch.cos(0.5 * np.pi * (t / T + s) / (1 + s)) ** 2
        alpha_t = alpha_t / alpha_t[0]  # 归一化使 α_0 = 1
        
        # α_bar_t = α_1 * α_2 * ... * α_t (累积)
        alpha_bar = alpha_t.clone()
        
        self.register_buffer('alpha_bar', alpha_bar.float())
        
        # 节点和边的边际分布（均匀分布作为先验）
        # 实际使用时可以根据训练数据统计
        m_node = torch.ones(self.num_node_types) / self.num_node_types
        m_edge = torch.ones(self.num_edge_types) / self.num_edge_types
        
        self.register_buffer('m_node', m_node)
        self.register_buffer('m_edge', m_edge)
    
    def get_Qt_bar(self, t: torch.Tensor, is_node: bool = True) -> torch.Tensor:
        """
        计算累积转移矩阵 Q_bar_t
        
        Q_bar_t = α_bar_t * I + (1 - α_bar_t) * 1 * m'
        
        Args:
            t: (B,) 时间步
            is_node: True=节点，False=边
        Returns:
            Q_bar: (B, num_types, num_types)
        """
        alpha_bar_t = self.alpha_bar[t]  # (B,)
        
        if is_node:
            num_types = self.num_node_types
            m = self.m_node
        else:
            num_types = self.num_edge_types
            m = self.m_edge
        
        B = t.size(0)
        I = torch.eye(num_types, device=t.device).unsqueeze(0).expand(B, -1, -1)
        ones_m = torch.ones(num_types, 1, device=t.device) @ m.unsqueeze(0)  # (num_types, num_types)
        ones_m = ones_m.unsqueeze(0).expand(B, -1, -1)
        
        alpha = alpha_bar_t.view(B, 1, 1)
        Q_bar = alpha * I + (1 - alpha) * ones_m
        
        return Q_bar.float()
    
    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, 
                 is_node: bool = True) -> torch.Tensor:
        """
        前向扩散采样：q(x_t | x_0)
        
        Args:
            x0: (B, N) 或 (B, N, N) 干净的类型索引
            t: (B,) 时间步
            is_node: True=节点，False=边
        Returns:
            xt: 与x0同形状，噪声化的类型索引
        """
        B = x0.size(0)
        original_shape = x0.shape
        
        # 展平为 (B, M)
        if is_node:
            x0_flat = x0.view(B, -1)  # (B, N)
            num_types = self.num_node_types
        else:
            x0_flat = x0.view(B, -1)  # (B, N*N)
            num_types = self.num_edge_types
        
        M = x0_flat.size(1)
        
        # 转为 one-hot: (B, M, num_types)
        x0_onehot = F.one_hot(x0_flat.long(), num_types).float()
        
        # 获取转移矩阵 Q_bar_t: (B, num_types, num_types)
        Q_bar = self.get_Qt_bar(t, is_node)
        
        # 计算 x_t 的概率分布: prob = x0 @ Q_bar
        # (B, M, num_types) @ (B, num_types, num_types) -> (B, M, num_types)
        prob = torch.bmm(x0_onehot, Q_bar)
        
        # 从分布中采样
        xt_flat = torch.multinomial(prob.view(-1, num_types), 1).view(B, M)
        
        return xt_flat.view(original_shape)
    
    def q_posterior(self, x0: torch.Tensor, xt: torch.Tensor, t: torch.Tensor,
                    is_node: bool = True) -> torch.Tensor:
        """
        计算后验概率 q(x_{t-1} | x_t, x_0)
        
        用于训练目标的计算
        """
        # 简化实现：直接返回 x0 的 one-hot（因为我们预测的就是 x0）
        if is_node:
            num_types = self.num_node_types
        else:
            num_types = self.num_edge_types
        
        B = x0.size(0)
        x0_flat = x0.view(B, -1)
        return F.one_hot(x0_flat.long(), num_types).float()


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """
    Cosine schedule for beta_t
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * np.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, 0.0001, 0.9999)