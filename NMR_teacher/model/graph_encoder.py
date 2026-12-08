"""
Graph Teacher Encoder
使用你已有的 Diff-AE 预训练 MolecularGraphEncoder
替代之前的自定义 GIN
"""
import os
import torch
import torch.nn as nn
from src.mol_encoder import MolecularGraphEncoder


class GraphTeacher(nn.Module):

    def __init__(self,
                 hidden_dim: int = 256,
                 num_layers: int = 4,
                 proj_dim: int = 256,
                 num_heads: int = 8,
                 pretrained_path: str = None):
        super().__init__()
        self._hidden_dim = hidden_dim

        self.mol_encoder = MolecularGraphEncoder(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            proj_dim=proj_dim,
            num_heads=num_heads,
        )

        if pretrained_path is not None:
            self._load_pretrained(pretrained_path)

    @property
    def in_features(self):
        return self._hidden_dim

    def _load_pretrained(self, path: str):
        if not os.path.isfile(path):
            print(f"[GraphTeacher] WARNING: {path} not found, using random init")
            return

        print(f"[GraphTeacher] Loading pretrained: {path}")
        ckpt = torch.load(path, map_location='cpu', weights_only=False)

        if 'encoder_state_dict' in ckpt:
            state_dict = ckpt['encoder_state_dict']
        elif 'model_state_dict' in ckpt:
            full_state = ckpt['model_state_dict']
            state_dict = {}
            prefix = 'encoder.'
            for k, v in full_state.items():
                if k.startswith(prefix):
                    state_dict[k[len(prefix):]] = v
        else:
            print(f"  [!] No encoder weights found")
            return

        missing, unexpected = self.mol_encoder.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"  Missing: {len(missing)}")
        if unexpected:
            print(f"  Unexpected: {len(unexpected)}")

        method = ckpt.get('method', ckpt.get('config', {}).get('method', 'unknown'))
        val_loss = ckpt.get('val_loss', 'N/A')
        print(f"  Method: {method}, val_loss: {val_loss}")
        print(f"  Loaded successfully")

    def forward(self, mol_batch):
        return self.mol_encoder.encode_features(mol_batch)