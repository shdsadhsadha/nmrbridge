"""
NMR Proxy Teacher 预训练数据集
使用 PyG 格式，配合 MolecularGraphEncoder
"""
import os
import pickle
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch
from tqdm import tqdm

from src.mol_encoder import smiles_to_graph


class PretrainNMRTeacherDataset(Dataset):

    def __init__(self, data_path: str, nmr_feat_path: str,
                 split: str = "all", max_samples: int = None, logger=None):
        self.log = print if logger is None else logger.info
        self.split = split

        # 1) 加载 SMILES
        self.log(f"[Dataset] Loading: {data_path}")
        smiles_list = []
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                    smi = raw.get('smiles', '').strip()
                    if smi:
                        smiles_list.append(smi)
                except Exception:
                    continue

        if max_samples is not None:
            smiles_list = smiles_list[:max_samples]

        # 2) 划分
        n_total = len(smiles_list)
        if split == "train":
            smiles_list = smiles_list[:int(n_total * 0.95)]
        elif split == "valid":
            smiles_list = smiles_list[int(n_total * 0.95):]
        elif split == "all":
            pass
        else:
            raise ValueError(f"Unknown split: {split}")

        # 3) 加载 NMR 特征
        self.log(f"[Dataset] Loading NMR feats: {nmr_feat_path}")
        with open(nmr_feat_path, 'rb') as f:
            nmr_data = pickle.load(f)
        nmr_feat_dict = dict(zip(
            nmr_data['smiles_list'],
            nmr_data['feats'].tolist()
        ))
        self.nmr_feat_dim = nmr_data['feats'].shape[1]
        self.log(f"[Dataset] NMR feat dim: {self.nmr_feat_dim}")
        self.log(f"[Dataset] NMR feat pool: {len(nmr_feat_dict)}")

        # 4) 匹配并构建 PyG 图
        self.samples = []
        skipped = 0
        for smi in tqdm(smiles_list, desc=f"Building graphs ({split})"):
            if smi not in nmr_feat_dict:
                skipped += 1
                continue
            graph = smiles_to_graph(smi)
            if graph is None:
                skipped += 1
                continue
            self.samples.append({
                'graph': graph,
                'nmr_feat': np.array(nmr_feat_dict[smi], dtype=np.float32),
            })
        self.log(f"[Dataset] {split}: valid={len(self.samples)}, skipped={skipped}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        return {
            'graph': sample['graph'],
            'nmr_feat': torch.from_numpy(sample['nmr_feat']),
        }


def collate_graph_nmr(batch):
    graphs = [b['graph'] for b in batch]
    mol_batch = Batch.from_data_list(graphs)
    nmr_feat = torch.stack([b['nmr_feat'] for b in batch])
    return {
        'mol_batch': mol_batch,
        'nmr_feat': nmr_feat,
    }