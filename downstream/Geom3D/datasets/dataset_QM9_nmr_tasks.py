# dataset_QM9_nmr_tasks.py
import os
import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data

from dataset_QM9_distillation import MoleculeDatasetQM9


def _safe_float(x):
    try:
        if x is None:
            return None
        if isinstance(x, float) and np.isnan(x):
            return None
        s = str(x).strip()
        if s == "" or s.lower() == "nan":
            return None
        return float(s)
    except Exception:
        return None


class NMRTaskData(Data):
    """
    让PyG的Batch.from_data_list知道cpl_index需要按节点数偏移
    """
    def __inc__(self, key, value, *args, **kwargs):
        if key == 'cpl_index':
            return self.x.size(0)
        return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key, value, *args, **kwargs):
        if key == 'cpl_index':
            return 1  # edge_index类字段沿dim=1拼接
        return super().__cat_dim__(key, value, *args, **kwargs)


class MoleculeDatasetQM9NMRTasks(MoleculeDatasetQM9):
    """
    在原有MoleculeDatasetQM9.get(idx)的Data上，附加：
      - data.y_graph:    [3]    -> mu, alpha, r2
      - data.sigma_iso:  [N]    -> 原子级化学位移
      - data.sigma_mask: [N]    -> 哪些原子有sigma_iso标签
      - data.cpl_index:  [2, E] -> 耦合对的原子编号（局部，自动偏移）
      - data.cpl_type:   [E]    -> 耦合类型id
      - data.cpl_y:      [E]    -> 耦合常数J_Hz
    """

    def __init__(
        self,
        root,
        dataset,
        task,
        nmr_feat_path,
        graph_targets_csv,
        node_targets_csv,
        edge_targets_csv,
        rotation_transform=None,
        transform=None,
        pre_transform=None,
        pre_filter=None,
        **kwargs,
    ):
        super().__init__(
            root=root,
            dataset=dataset,
            task=task,
            nmr_feat_path=nmr_feat_path,
            rotation_transform=rotation_transform,
            transform=transform,
            pre_transform=pre_transform,
            pre_filter=pre_filter,
            **kwargs,
        )

        assert os.path.isfile(graph_targets_csv), f"graph_targets_csv not found: {graph_targets_csv}"
        assert os.path.isfile(node_targets_csv),  f"node_targets_csv not found: {node_targets_csv}"
        assert os.path.isfile(edge_targets_csv),  f"edge_targets_csv not found: {edge_targets_csv}"

        # ---------- graph targets: mol_id -> (mu, alpha, r2, homo, lumo, gap) ----------
        df_g = pd.read_csv(graph_targets_csv)
        self.graph_map = {}
        for _, r in df_g.iterrows():
            mol_id = str(r["mol_id"])
            mu    = _safe_float(r.get("mu",    None))
            alpha = _safe_float(r.get("alpha", None))
            r2    = _safe_float(r.get("r2",    None))
            homo  = _safe_float(r.get("homo",  None))
            lumo  = _safe_float(r.get("lumo",  None))
            gap   = _safe_float(r.get("gap",   None))
            if (mu is None) or (alpha is None) or (r2 is None):
                continue
            # homo/lumo/gap may be None for older data, fill with 0 if needed
            homo_v = homo if homo is not None else 0.0
            lumo_v = lumo if lumo is not None else 0.0
            gap_v  = gap  if gap  is not None else 0.0
            self.graph_map[mol_id] = (mu, alpha, r2, homo_v, lumo_v, gap_v)

        # ---------- node targets: mol_id -> list[(atom_idx, sigma_iso, delta)] ----------
        df_n = pd.read_csv(node_targets_csv)
        self.node_map = {}
        self.delta_map = {}
        for _, r in df_n.iterrows():
            mol_id   = str(r["mol_id"])
            atom_idx = int(r["atom_idx"])
            sigma    = _safe_float(r.get("sigma_iso", None))
            delta    = _safe_float(r.get("delta", None))
            if sigma is not None:
                self.node_map.setdefault(mol_id, []).append((atom_idx, sigma))
            if delta is not None:
                self.delta_map.setdefault(mol_id, []).append((atom_idx, delta))

        # ---------- edge targets: mol_id -> list[(i, j, type_str, J)] ----------
        df_e = pd.read_csv(edge_targets_csv)
        self.edge_map = {}
        for _, r in df_e.iterrows():
            mol_id   = str(r["mol_id"])
            i        = int(r["atom_index_0"])
            j        = int(r["atom_index_1"])
            cpl_type = str(r["type"]).strip()
            J        = _safe_float(r.get("J_Hz", None))
            if J is None:
                continue
            self.edge_map.setdefault(mol_id, []).append((i, j, cpl_type, J))

        # 建立 type <-> id 映射
        all_types = set()
        for lst in self.edge_map.values():
            for (_, _, t, _) in lst:
                all_types.add(t)
        self.cpl_types    = sorted(list(all_types))
        self.cpl_type2id  = {t: k for k, t in enumerate(self.cpl_types)}
        self.cpl_id2type  = {k: t for t, k in self.cpl_type2id.items()}

        # graph target 字段顺序 (mu, alpha, r2, homo, lumo, gap)
        self.graph_field   = ["mu", "alpha", "r2", "homo", "lumo", "gap"]
        self.graph_task2id = {k: i for i, k in enumerate(self.graph_field)}

    # ------------------------------------------------------------------
    def get(self, idx):
        # 1. 先拿父类的Data（包含x, positions, y, nmr_feat等）
        data_orig = super().get(idx)

        # 2. 转成NMRTaskData（支持cpl_index自动偏移）
        data = NMRTaskData()
        for key, value in data_orig:
            data[key] = value

        # 3. 取 mol_id
        mol_id = str(self.structural_image_index_list[idx])

        # ---------- graph-level (mu, alpha, r2, homo, lumo, gap) ----------
        NUM_GRAPH_FIELDS = len(self.graph_field)
        if mol_id in self.graph_map:
            data.y_graph = torch.tensor(self.graph_map[mol_id], dtype=torch.float).unsqueeze(0)
            data.y_graph_mask = torch.tensor([True] * NUM_GRAPH_FIELDS, dtype=torch.bool)
        else:
            data.y_graph      = torch.tensor([float("nan")] * NUM_GRAPH_FIELDS, dtype=torch.float)
            data.y_graph_mask = torch.tensor([False] * NUM_GRAPH_FIELDS, dtype=torch.bool)

        # ---------- node-level (sigma_iso) ----------
        N     = int(data.x.size(0))
        sigma = torch.full((N,), float("nan"), dtype=torch.float)
        if mol_id in self.node_map:
            for atom_idx, sigma_val in self.node_map[mol_id]:
                if 0 <= atom_idx < N:
                    sigma[atom_idx] = float(sigma_val)
        data.sigma_iso  = sigma
        data.sigma_mask = ~torch.isnan(sigma)

        # ---------- node-level (delta / chemical shift) ----------
        delta = torch.full((N,), float("nan"), dtype=torch.float)
        if mol_id in self.delta_map:
            for atom_idx, delta_val in self.delta_map[mol_id]:
                if 0 <= atom_idx < N:
                    delta[atom_idx] = float(delta_val)
        data.delta      = delta
        data.delta_mask = ~torch.isnan(delta)

        # ---------- edge-level (scalar coupling) ----------
        if mol_id in self.edge_map:
            pairs  = self.edge_map[mol_id]
            cpl_i  = [p[0] for p in pairs]
            cpl_j  = [p[1] for p in pairs]
            cpl_t  = [self.cpl_type2id[p[2]] for p in pairs]
            cpl_y  = [p[3] for p in pairs]

            data.cpl_index = torch.tensor([cpl_i, cpl_j], dtype=torch.long)
            data.cpl_type  = torch.tensor(cpl_t,          dtype=torch.long)
            data.cpl_y     = torch.tensor(cpl_y,          dtype=torch.float)
        else:
            data.cpl_index = torch.empty((2, 0), dtype=torch.long)
            data.cpl_type  = torch.empty((0,),   dtype=torch.long)
            data.cpl_y     = torch.empty((0,),   dtype=torch.float)

        return data