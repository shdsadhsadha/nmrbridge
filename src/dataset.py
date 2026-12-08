"""
数据集模块

功能：
1. NMRMolDataset: 读取jsonl文件，解析为样本
2. collate_nmr_batch: 将变长NMR数据padding为batch张量
3. custom_collate_fn: 同时处理NMR数据和分子图
"""

import json
import os
import torch
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Batch
from typing import List, Tuple
from tqdm import tqdm

from .data_parser import parse_sample, validate_sample
from .mol_encoder import smiles_to_graph


class NMRMolDataset(Dataset):
    """NMR光谱-分子对数据集（带缓存）"""
    
    def __init__(self, data_path: str, max_samples: int = None):
        self.samples = []
        
        # 缓存路径
        cache_path = data_path.replace('.jsonl', '_nmr_mol_cache.pt')
        use_cache = (max_samples is None)
        
        if use_cache and os.path.exists(cache_path):
            print(f"加载缓存: {cache_path}")
            self.samples = torch.load(cache_path, weights_only=False)
            print(f"  加载完成: {len(self.samples)} 样本")
        else:
            skipped = 0
            print(f"加载数据: {data_path}")
            with open(data_path, 'r') as f:
                lines = f.readlines()
            
            if max_samples:
                lines = lines[:max_samples]
            
            for line in tqdm(lines, desc="构建数据集"):
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                    parsed = parse_sample(raw)
                    
                    if not validate_sample(parsed):
                        skipped += 1
                        continue
                    
                    graph = smiles_to_graph(parsed['smiles'])
                    if graph is None:
                        skipped += 1
                        continue
                    
                    parsed['graph'] = graph
                    self.samples.append(parsed)
                except Exception:
                    skipped += 1
            
            print(f"  成功加载: {len(self.samples)}, 跳过: {skipped}")
            
            if use_cache:
                print(f"  保存缓存: {cache_path}")
                torch.save(self.samples, cache_path)
                cache_size_mb = os.path.getsize(cache_path) / (1024 * 1024)
                print(f"  缓存大小: {cache_size_mb:.1f} MB")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return self.samples[idx]

def collate_nmr_batch(samples: List[dict],
                      max_c13: int = 64, max_h1: int = 32,
                      max_hsqc: int = 64, max_cosy: int = 32,
                      max_hmbc: int = 128) -> dict:
    """将一批样本的NMR数据padding成统一张量"""
    B = len(samples)
    
    # ¹³C NMR
    c13_shifts = torch.zeros(B, max_c13)
    c13_mask = torch.zeros(B, max_c13, dtype=torch.bool)
    for i, s in enumerate(samples):
        n = min(len(s['c13_shifts']), max_c13)
        if n > 0:
            c13_shifts[i, :n] = torch.tensor(s['c13_shifts'][:n])
            c13_mask[i, :n] = True
    
    # ¹H NMR
    h1_shifts = torch.zeros(B, max_h1)
    h1_integrals = torch.zeros(B, max_h1, dtype=torch.long)
    h1_mask = torch.zeros(B, max_h1, dtype=torch.bool)
    for i, s in enumerate(samples):
        n = min(len(s['h1_shifts']), max_h1)
        if n > 0:
            h1_shifts[i, :n] = torch.tensor(s['h1_shifts'][:n])
            h1_integrals[i, :n] = torch.tensor(s['h1_integrals'][:n])
            h1_mask[i, :n] = True
    
    # HSQC
    hsqc_h = torch.zeros(B, max_hsqc)
    hsqc_c = torch.zeros(B, max_hsqc)
    hsqc_mask = torch.zeros(B, max_hsqc, dtype=torch.bool)
    for i, s in enumerate(samples):
        n = min(len(s['hsqc']), max_hsqc)
        for j in range(n):
            hsqc_h[i, j] = s['hsqc'][j][0]
            hsqc_c[i, j] = s['hsqc'][j][1]
        hsqc_mask[i, :n] = True
    
    # ¹H-¹H COSY
    cosy_h1 = torch.zeros(B, max_cosy)
    cosy_h2 = torch.zeros(B, max_cosy)
    cosy_mask = torch.zeros(B, max_cosy, dtype=torch.bool)
    for i, s in enumerate(samples):
        n = min(len(s['hh_cosy']), max_cosy)
        for j in range(n):
            cosy_h1[i, j] = s['hh_cosy'][j][0]
            cosy_h2[i, j] = s['hh_cosy'][j][1]
        cosy_mask[i, :n] = True
    
    # HMBC
    hmbc_h = torch.zeros(B, max_hmbc)
    hmbc_c = torch.zeros(B, max_hmbc)
    hmbc_mask = torch.zeros(B, max_hmbc, dtype=torch.bool)
    for i, s in enumerate(samples):
        n = min(len(s['hmbc']), max_hmbc)
        for j in range(n):
            hmbc_h[i, j] = s['hmbc'][j][0]
            hmbc_c[i, j] = s['hmbc'][j][1]
        hmbc_mask[i, :n] = True
    
    return {
        'c13_shifts': c13_shifts, 'c13_mask': c13_mask,
        'h1_shifts': h1_shifts, 'h1_integrals': h1_integrals, 'h1_mask': h1_mask,
        'hsqc_h': hsqc_h, 'hsqc_c': hsqc_c, 'hsqc_mask': hsqc_mask,
        'cosy_h1': cosy_h1, 'cosy_h2': cosy_h2, 'cosy_mask': cosy_mask,
        'hmbc_h': hmbc_h, 'hmbc_c': hmbc_c, 'hmbc_mask': hmbc_mask,
    }


def custom_collate_fn(batch: List[dict]) -> Tuple[dict, Batch]:
    """自定义collate：同时处理NMR张量和分子图"""
    nmr_batch = collate_nmr_batch(batch)
    graphs = [s['graph'] for s in batch]
    mol_batch = Batch.from_data_list(graphs)
    return nmr_batch, mol_batch


def create_dataloader(data_path: str, batch_size: int, shuffle: bool,
                      num_workers: int = 4, max_samples: int = None) -> DataLoader:
    """创建DataLoader的便捷函数"""
    dataset = NMRMolDataset(data_path, max_samples=max_samples)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        collate_fn=custom_collate_fn,
        num_workers=num_workers, pin_memory=True,
        drop_last=shuffle  # 训练时丢弃不完整的最后一个batch
    )