"""
NMR Tokenizer for NMR-MAE / NMRBridge distillation-ready pretraining

功能：
- 将一条多模态 NMR JSON 样本转换为统一 token 序列
- 对 token 数值属性进行归一化，便于稳定训练
- 输出结果可直接用于 NMR-MAE 自监督预训练
- 后续也可直接作为 NMR teacher 的输入

模态定义：
- C13 token:   [c_shift_norm, 0]
- H1 token:    [h_shift_norm, integral_norm]
- HC token:    [h_shift_norm, c_shift_norm]   # 原数据中的 COSY，实际是 H-C correlation
- HH token:    [h1_shift_norm, h2_shift_norm]
- HMBC token:  [h_shift_norm, c_shift_norm]
"""

import numpy as np
import torch
from typing import Dict, List


# ==================== 模态 ID 定义 ====================

MODALITY_C13 = 0
MODALITY_H1 = 1
MODALITY_HC = 2      # 原始字段 COSY，对应 H-C direct relation
MODALITY_HH = 3
MODALITY_HMBC = 4
NUM_MODALITIES = 5

MODALITY_NAME_TO_ID = {
    'c13': MODALITY_C13,
    'h1': MODALITY_H1,
    'hc': MODALITY_HC,
    'hh': MODALITY_HH,
    'hmbc': MODALITY_HMBC,
}

MODALITY_ID_TO_NAME = {
    MODALITY_C13: 'c13',
    MODALITY_H1: 'h1',
    MODALITY_HC: 'hc',
    MODALITY_HH: 'hh',
    MODALITY_HMBC: 'hmbc',
}

# 每个 token 的统一属性维度
TOKEN_ATTR_DIM = 2


# ==================== 归一化范围定义 ====================
# 这些范围来自你现有数据和 NMR 常识
C_SHIFT_MAX = 230.0
H_SHIFT_MAX = 15.0
INTEGRAL_MAX = 8.0   # 积分上限裁剪到 8，防止个别异常值影响训练


# ==================== 解析函数 ====================

def parse_shift(s: str) -> float:
    """
    'C_16.5' -> 16.5
    'H_1.77' -> 1.77
    """
    parts = s.split('_')
    return float(parts[1])


def parse_integration(s: str) -> int:
    """
    '4H' -> 4
    """
    return int(s.replace('H', '').strip())


# ==================== 归一化函数 ====================

def normalize_c_shift(x: float) -> float:
    """
    13C chemical shift 归一化到 [0, 1] 左右
    """
    x = max(0.0, min(x, C_SHIFT_MAX))
    return x / C_SHIFT_MAX


def normalize_h_shift(x: float) -> float:
    """
    1H chemical shift 归一化到 [0, 1] 左右
    """
    x = max(0.0, min(x, H_SHIFT_MAX))
    return x / H_SHIFT_MAX


def normalize_integral(x: float) -> float:
    """
    积分归一化，裁剪后缩放到 [0, 1]
    """
    x = max(0.0, min(x, INTEGRAL_MAX))
    return x / INTEGRAL_MAX


# ==================== 核心 Tokenization ====================

def tokenize_sample(raw: dict) -> Dict:
    """
    将一条原始 NMR JSON 样本转成统一 token 集合。

    返回：
    {
        'token_attrs': np.ndarray, shape (num_tokens, 2)
        'modality_ids': np.ndarray, shape (num_tokens,)
        'num_tokens': int
    }

    归一化后的 token_attrs 含义：
    - C13:  [c_shift/230, 0]
    - H1:   [h_shift/15, integral/8]
    - HC:   [h_shift/15, c_shift/230]
    - HH:   [h1_shift/15, h2_shift/15]
    - HMBC: [h_shift/15, c_shift/230]
    """
    token_attrs = []
    modality_ids = []

    # 1) 13C
    for s in raw.get('13C_NMR', []):
        try:
            c_shift = parse_shift(s)
            c_shift_norm = normalize_c_shift(c_shift)
            token_attrs.append([c_shift_norm, 0.0])
            modality_ids.append(MODALITY_C13)
        except Exception:
            continue

    # 2) 1H
    for p in raw.get('1H_NMR', []):
        if len(p) < 2:
            continue
        try:
            h_shift = parse_shift(p[0])
            integral = parse_integration(p[1])

            h_shift_norm = normalize_h_shift(h_shift)
            integral_norm = normalize_integral(float(integral))

            token_attrs.append([h_shift_norm, integral_norm])
            modality_ids.append(MODALITY_H1)
        except Exception:
            continue

    # 3) HC direct relation (原始字段 COSY，但你的数据语义上更像 H-C 相关)
    for p in raw.get('COSY', []):
        if len(p) < 2:
            continue
        try:
            h_shift = parse_shift(p[0])
            c_shift = parse_shift(p[1])

            h_shift_norm = normalize_h_shift(h_shift)
            c_shift_norm = normalize_c_shift(c_shift)

            token_attrs.append([h_shift_norm, c_shift_norm])
            modality_ids.append(MODALITY_HC)
        except Exception:
            continue

    # 4) HH
    for p in raw.get('HH', []):
        if len(p) < 2:
            continue
        try:
            h1_shift = parse_shift(p[0])
            h2_shift = parse_shift(p[1])

            h1_shift_norm = normalize_h_shift(h1_shift)
            h2_shift_norm = normalize_h_shift(h2_shift)

            token_attrs.append([h1_shift_norm, h2_shift_norm])
            modality_ids.append(MODALITY_HH)
        except Exception:
            continue

    # 5) HMBC
    for p in raw.get('HMBC', []):
        if len(p) < 2:
            continue
        try:
            h_shift = parse_shift(p[0])
            c_shift = parse_shift(p[1])

            h_shift_norm = normalize_h_shift(h_shift)
            c_shift_norm = normalize_c_shift(c_shift)

            token_attrs.append([h_shift_norm, c_shift_norm])
            modality_ids.append(MODALITY_HMBC)
        except Exception:
            continue

    # 如果完全空，至少补一个 token，防止空序列报错
    if len(token_attrs) == 0:
        token_attrs.append([0.0, 0.0])
        modality_ids.append(MODALITY_C13)

    return {
        'token_attrs': np.asarray(token_attrs, dtype=np.float32),
        'modality_ids': np.asarray(modality_ids, dtype=np.int64),
        'num_tokens': len(token_attrs),
    }


# ==================== Batch Collate ====================

def collate_tokens(samples: List[Dict], max_tokens: int = 256) -> Dict[str, torch.Tensor]:
    """
    将一个 batch 的 token 化样本 padding 到统一长度。

    Args:
        samples: tokenize_sample 的输出列表
        max_tokens: 最大 token 数

    Returns:
        {
            'token_attrs':  (B, max_tokens, 2) float
            'modality_ids': (B, max_tokens) long
            'token_mask':   (B, max_tokens) bool, True=有效 token
        }
    """
    B = len(samples)

    token_attrs = torch.zeros(B, max_tokens, TOKEN_ATTR_DIM, dtype=torch.float)
    modality_ids = torch.zeros(B, max_tokens, dtype=torch.long)
    token_mask = torch.zeros(B, max_tokens, dtype=torch.bool)

    for i, s in enumerate(samples):
        n = min(s['num_tokens'], max_tokens)
        token_attrs[i, :n] = torch.from_numpy(s['token_attrs'][:n])
        modality_ids[i, :n] = torch.from_numpy(s['modality_ids'][:n])
        token_mask[i, :n] = True

    return {
        'token_attrs': token_attrs,
        'modality_ids': modality_ids,
        'token_mask': token_mask,
    }