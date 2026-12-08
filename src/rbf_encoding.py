"""
径向基函数 (RBF) 编码模块

核心思想：将连续化学位移值映射到高维向量
         保留化学位移的连续性和相似性关系

DiffNMR实验证明：RBF编码比离散bin编码准确率提升 >20%
"""

import torch
import torch.nn as nn
import numpy as np


class RBFEncoding(nn.Module):
    """
    径向基函数编码器
    
    对于化学位移值 δ，计算其与一组均匀分布中心点的高斯相似度：
    RBF(δ) = exp(-(δ - c_i)² / (2σ²)), i = 1, ..., num_centers
    
    特性：
    - 相近的化学位移 → 相近的向量表示
    - σ可学习，自动适应数据分布
    
    Args:
        min_val: 化学位移范围下限 (¹³C: 0 ppm, ¹H: 0 ppm)
        max_val: 化学位移范围上限 (¹³C: 230 ppm, ¹H: 15 ppm)
        num_centers: RBF中心点数量，越多分辨率越高
        learnable_sigma: 是否让σ可学习
    """
    
    def __init__(self, min_val: float, max_val: float,
                 num_centers: int = 128, learnable_sigma: bool = True):
        super().__init__()
        self.num_centers = num_centers
        self.min_val = min_val
        self.max_val = max_val
        
        # 均匀分布的中心点
        centers = torch.linspace(min_val, max_val, num_centers)
        self.register_buffer('centers', centers)
        
        # σ = 相邻中心点间距 × 0.5 (初始值)
        init_sigma = (max_val - min_val) / (num_centers - 1) * 0.5
        if learnable_sigma:
            self.log_sigma = nn.Parameter(torch.tensor(np.log(init_sigma)))
        else:
            self.register_buffer('log_sigma', torch.tensor(np.log(init_sigma)))
    
    @property
    def sigma(self):
        return torch.exp(self.log_sigma)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (...,) 任意形状的化学位移值
        Returns:
            (..., num_centers) RBF编码向量
        """
        # x: (...,) → (..., 1)
        x_expanded = x.unsqueeze(-1)
        # centers: (num_centers,) 会自动广播
        rbf = torch.exp(-(x_expanded - self.centers) ** 2 / (2 * self.sigma ** 2))
        return rbf
    
    def extra_repr(self):
        return (f'range=[{self.min_val:.1f}, {self.max_val:.1f}], '
                f'num_centers={self.num_centers}')