"""
分子拓扑图特征化工具
替代 ED-teacher 中的多视角结构图像加载

功能：
- 将 SMILES 转为 padded 分子图（节点特征 + 邻接矩阵 + 节点 mask）
- 类比 ED-teacher 中 load_structural_image_data_list / read_image 等函数
"""

import numpy as np
from rdkit import Chem
from rdkit import RDLogger

# 关闭 RDKit 警告
RDLogger.DisableLog('rdApp.*')

# ==================== 原子特征定义 ====================
ATOM_LIST = [1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53]  # H,B,C,N,O,F,Si,P,S,Cl,Br,I
ATOM_TO_IDX = {a: i for i, a in enumerate(ATOM_LIST)}
NUM_ATOM_TYPES = len(ATOM_LIST) + 1  # +1 for OOV

HYBRIDIZATION_LIST = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
HYB_TO_IDX = {h: i for i, h in enumerate(HYBRIDIZATION_LIST)}
NUM_HYB_TYPES = len(HYBRIDIZATION_LIST) + 1

# 节点特征总维度
# atom_type(13) + degree(7) + formal_charge(5) + num_Hs(5) + aromatic(1) + hybridization(6) = 37
NODE_FEAT_DIM = NUM_ATOM_TYPES + 7 + 5 + 5 + 1 + NUM_HYB_TYPES


def atom_features(atom) -> np.ndarray:
    """提取单个原子的特征向量"""
    # atom type one-hot
    z = atom.GetAtomicNum()
    z_idx = ATOM_TO_IDX.get(z, len(ATOM_LIST))
    z_onehot = np.zeros(NUM_ATOM_TYPES, dtype=np.float32)
    z_onehot[z_idx] = 1.0

    # degree one-hot (0~6)
    degree = min(atom.GetDegree(), 6)
    deg_onehot = np.zeros(7, dtype=np.float32)
    deg_onehot[degree] = 1.0

    # formal charge one-hot (-2~2 -> 0~4)
    fc = np.clip(atom.GetFormalCharge(), -2, 2) + 2
    fc_onehot = np.zeros(5, dtype=np.float32)
    fc_onehot[int(fc)] = 1.0

    # num Hs one-hot (0~4)
    num_hs = min(atom.GetTotalNumHs(), 4)
    hs_onehot = np.zeros(5, dtype=np.float32)
    hs_onehot[num_hs] = 1.0

    # aromatic
    aro = np.array([float(atom.GetIsAromatic())], dtype=np.float32)

    # hybridization one-hot
    hyb = atom.GetHybridization()
    hyb_idx = HYB_TO_IDX.get(hyb, len(HYBRIDIZATION_LIST))
    hyb_onehot = np.zeros(NUM_HYB_TYPES, dtype=np.float32)
    hyb_onehot[hyb_idx] = 1.0

    return np.concatenate([z_onehot, deg_onehot, fc_onehot, hs_onehot, aro, hyb_onehot])


def smiles_to_graph(smiles: str, max_nodes: int = 64, add_self_loops: bool = True):
    """
    将 SMILES 转为 padded 分子图

    类比 ED-teacher 中：
    - read_image() → 读取多视角图像
    - transforms → 图像变换

    这里：
    - SMILES → RDKit mol → 节点特征 + 邻接矩阵

    Returns:
        x:         (max_nodes, NODE_FEAT_DIM) float32  节点特征
        adj:       (max_nodes, max_nodes) bool         邻接矩阵
        node_mask: (max_nodes,) bool                   有效节点 mask
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    n_atoms = mol.GetNumAtoms()
    n = min(n_atoms, max_nodes)

    # 节点特征
    x_list = []
    for i in range(n):
        atom = mol.GetAtomWithIdx(i)
        x_list.append(atom_features(atom))
    x = np.stack(x_list, axis=0)  # (n, F)

    # 邻接矩阵
    adj = np.zeros((max_nodes, max_nodes), dtype=np.bool_)
    for bond in mol.GetBonds():
        a = bond.GetBeginAtomIdx()
        b = bond.GetEndAtomIdx()
        if a >= max_nodes or b >= max_nodes:
            continue
        adj[a, b] = True
        adj[b, a] = True

    if add_self_loops:
        for i in range(n):
            adj[i, i] = True

    # padding
    x_pad = np.zeros((max_nodes, NODE_FEAT_DIM), dtype=np.float32)
    x_pad[:n] = x

    node_mask = np.zeros((max_nodes,), dtype=np.bool_)
    node_mask[:n] = True

    return x_pad, adj, node_mask


def get_node_feat_dim() -> int:
    """返回节点特征维度，供模型构建使用"""
    return NODE_FEAT_DIM