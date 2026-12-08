#!/usr/bin/env python3
"""
collect_results.py
读取各实验目录下的 model_best.pth，提取 best_test_mae，
打印论文表格风格的汇总表。
"""
import os, torch
from collections import OrderedDict

OUTPUT_ROOT = "./output"

# 列定义: (列名, task, atom, [目录后缀...])
COLUMNS = [
    # (col_name, task, atom)
    ("sigma_iso_H", "sigma_iso", "H"),
    ("sigma_iso_C", "sigma_iso", "C"),
    ("sigma_iso_N", "sigma_iso", "N"),
    ("sigma_iso_O", "sigma_iso", "O"),
    ("1JHC",       "1JHC",       "all"),
    ("3JHH",       "3JHH",       "all"),
    ("mu",         "mu",         "all"),
    ("alpha",      "alpha",      "all"),
    ("gap",        "gap",        "all"),
]

MODES = [
    ("SchNet",     "baseline"),
    ("NMR-SchNet", "NMR"),
]


def get_mae(pth):
    if not os.path.exists(pth):
        return None
    ckpt = torch.load(pth, map_location="cpu", weights_only=False)
    return ckpt.get("best_test")


def fmt(val):
    if val is None:
        return "-"
    absv = abs(val)
    if absv < 1:
        return f"{val:.5f}"
    elif absv < 10:
        return f"{val:.4f}"
    elif absv < 100:
        return f"{val:.3f}"
    else:
        return f"{val:.2f}"


def compute_delta(baseline_val, nmr_val):
    if baseline_val is None or nmr_val is None or abs(baseline_val) < 1e-12:
        return ""
    pct = (baseline_val - nmr_val) / baseline_val * 100
    arrow = "↑" if pct > 0 else "↓"
    return f"{arrow}{abs(pct):.1f}%"


def build_path(task, atom, mode_suffix):
    if task in ("sigma_iso",):
        return f"{OUTPUT_ROOT}/student_qm9sub_SchNet_{task}_{atom}_{mode_suffix}/model_best.pth"
    else:
        return f"{OUTPUT_ROOT}/student_qm9sub_SchNet_{task}_{mode_suffix}/model_best.pth"


# ===== 收集数据 =====
col_names = [c[0] for c in COLUMNS]
rows = OrderedDict()
for label, mode_suffix in MODES:
    rows[label] = OrderedDict()
    for col_name, task, atom in COLUMNS:
        p = build_path(task, atom, mode_suffix)
        rows[label][col_name] = get_mae(p)

# ===== 打印表格 =====
print()
header = f"{'Model':<16}" + "".join(f"{n:<14}" for n in col_names)
print(header)
print("-" * (16 + 14 * len(col_names)))

for label in rows:
    line = f"{label:<16}"
    for col in col_names:
        line += f"{fmt(rows[label].get(col)):<14}"
    print(line)

# ∆ 行
base_label = MODES[0][0]   # "SchNet"
nmr_label  = MODES[1][0]   # "NMR-SchNet"
delta_line = f"{'∆':<16}"
for col in col_names:
    b = rows[base_label].get(col)
    e = rows[nmr_label].get(col)
    delta_line += f"{compute_delta(b, e):<14}"
print(delta_line)

print()
print("单位: sigma_iso = ppm, 1JHC/3JHH = Hz, mu = Debye, alpha = Bohr^3, gap = eV")
print("∆ = (baseline - NMRBridge) / baseline x 100, ↑ indicates NMRBridge improvement")
