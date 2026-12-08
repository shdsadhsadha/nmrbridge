"""
NMR-MAE Dataset
"""

import os
import json
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from .nmr_tokenizer import tokenize_sample


class NMRMAEDataset(Dataset):
    def __init__(self, data_path: str, max_samples: int = None):
        self.samples = []

        cache_path = data_path.replace('.jsonl', '_nmr_mae_cache.pt')
        use_cache = (max_samples is None)

        if use_cache and os.path.exists(cache_path):
            print(f"[NMR-MAE Dataset] 加载缓存: {cache_path}")
            self.samples = torch.load(cache_path, weights_only=False)
            print(f"  样本数: {len(self.samples)}")
            return

        print(f"[NMR-MAE Dataset] 读取: {data_path}")
        with open(data_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        if max_samples:
            lines = lines[:max_samples]

        skipped = 0
        for line in tqdm(lines, desc="Tokenizing NMR"):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                tokenized = tokenize_sample(raw)
                if tokenized['num_tokens'] >= 2:
                    self.samples.append(tokenized)
                else:
                    skipped += 1
            except Exception:
                skipped += 1

        print(f"  有效样本: {len(self.samples)}, 跳过: {skipped}")

        if use_cache:
            torch.save(self.samples, cache_path)
            print(f"  缓存已保存: {cache_path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]