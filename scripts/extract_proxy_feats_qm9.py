  
    
"""
从本地 smiles 文件 / qm9.csv 提取 graph_teacher 特征
不依赖 Geom3D，不触发任何下载逻辑

支持两种输入格式：

1) 有表头的 csv，例如：
    mol_id,smiles,A,B,C,...
    gdb_1,C,...
    gdb_2,N,...

   -> 只读取 smiles 列，忽略 mol_id

2) 无表头、每行一个 smiles，例如：
    C
    N
    O
    C#C
    C#N

输出:
    nmr_teacher_feats.npy  shape=(N, hidden_dim)

第 i 行特征对应输入文件中的第 i 个有效 smiles（若无表头则按行；若有表头则按数据行）。
默认你后续的 student 数据顺序与这里完全对齐，所以不再使用 mol_id。

用法（有表头 csv）:
    python scripts/extract_proxy_feats_qm9.py \
        --csv_path ./data/QM9/qm9.csv \
        --teacher_ckpt /root/teacher/nmr_proxy_teacher/ckpts/best_epoch=29_loss=0.0115.pth \
        --output_path ./data/QM9/nmr_teacher_feats.npy

用法（无表头，每行一个 smiles）:
    python scripts/extract_proxy_feats_qm9.py \
        --csv_path ./data/QM9/qm9_smiles.txt \
        --no_header \
        --teacher_ckpt /root/teacher/nmr_proxy_teacher/ckpts/best_epoch=29_loss=0.0115.pth \
        --output_path ./data/QM9/nmr_teacher_feats.npy
"""

import os
import sys
import csv
import argparse
import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.mol_encoder import smiles_to_graph
from NMR_teacher.model.graph_encoder import GraphTeacher
from torch_geometric.data import Batch


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv_path', type=str, default='/root/nmr-data/QM9_subset/processed/smiles.csv',
                        help='输入文件路径：可以是带 smiles 列的 csv，或每行一个 smiles 的 txt/csv')
    parser.add_argument('--no_header', action='store_true',
                    help='如果文件没有表头，且每行一个 smiles，则开启')
    parser.add_argument('--teacher_ckpt', type=str, default='/root/teacher/nmr_proxy_teacher/ckpts/best_epoch=29_loss=0.0115.pth')
    parser.add_argument('--output_path', type=str, default='/root/nmr-data/QM9_subset/processed/nmr_teacher_feats.npy')
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--num_layers', type=int, default=4)
    parser.add_argument('--proj_dim', type=int, default=256)
    parser.add_argument('--num_heads', type=int, default=8)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--device', type=str, default='cuda')
    return parser.parse_args()


def load_graph_teacher(args, device):
    graph_teacher = GraphTeacher(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        proj_dim=args.proj_dim,
        num_heads=args.num_heads,
        pretrained_path=None,
    )

    print(f"Loading graph_teacher from: {args.teacher_ckpt}")
    ckpt = torch.load(args.teacher_ckpt, map_location='cpu', weights_only=False)

    if 'graph_teacher' not in ckpt:
        raise KeyError("'graph_teacher' not found in checkpoint")

    graph_teacher.load_state_dict(ckpt['graph_teacher'])
    graph_teacher.to(device).eval()

    for p in graph_teacher.parameters():
        p.requires_grad_(False)

    print("  Loaded and frozen")
    return graph_teacher


def read_smiles_file(csv_path, no_header=False):
    """
    读取 smiles 文件，只返回 smiles_list，不处理 mol_id

    支持：
    1) 有表头的 csv：必须包含 smiles 列
    2) 无表头：每行一个 smiles
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"File not found: {csv_path}")

    smiles_list = []

    if no_header:
        # ===== 无表头：每行一个 smiles =====
        with open(csv_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                smiles_list.append(line)

        print("Reading smiles file without header (one smiles per line)")
        print(f"Total valid smiles: {len(smiles_list)}")
        return smiles_list

    else:
        # ===== 有表头的 csv：只读取 smiles 列 =====
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            header = reader.fieldnames
            print(f"CSV columns: {header}")

            if header is None:
                raise ValueError("Header is empty. If your file has no header, please add --no_header")

            if 'smiles' not in header:
                raise ValueError("'smiles' column not found. If your file is one-smiles-per-line, please add --no_header")

            for row in reader:
                smi = row['smiles'].strip()
                if smi:
                    smiles_list.append(smi)

        print(f"Total smiles from csv: {len(smiles_list)}")
        return smiles_list


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    # 1) 加载 teacher
    graph_teacher = load_graph_teacher(args, device)

    # 2) 读取 smiles
    print(f"Reading smiles from: {args.csv_path}")
    smiles_list = read_smiles_file(args.csv_path, no_header=args.no_header)

    N = len(smiles_list)
    print(f"Total molecules: {N}")
    print(f"First 5 smiles: {smiles_list[:5]}")

    # 3) 提取特征
    all_feats = np.zeros((N, args.hidden_dim), dtype=np.float32)

    failed = 0
    failed_indices = []
    bs = args.batch_size

    for start in tqdm(range(0, N, bs), desc="Extracting graph_teacher features"):
        end = min(start + bs, N)

        graphs = []
        valid_global_indices = []

        for i in range(start, end):
            smi = smiles_list[i]
            graph = smiles_to_graph(smi)

            if graph is None:
                failed += 1
                failed_indices.append(i)
                continue

            graphs.append(graph)
            valid_global_indices.append(i)

        if len(graphs) == 0:
            continue

        mol_batch = Batch.from_data_list(graphs).to(device)

        with torch.no_grad():
            graph_feat = graph_teacher(mol_batch)   # (B_valid, hidden_dim)

        graph_feat = graph_feat.cpu().numpy()

        for local_idx, global_idx in enumerate(valid_global_indices):
            all_feats[global_idx] = graph_feat[local_idx]

    print("\nDone.")
    print(f"Feature shape: {all_feats.shape}")
    print(f"Failed molecules: {failed}")
    print(f"Successful molecules: {N - failed}")

    # 4) 保存特征
    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    np.save(args.output_path, all_feats)
    print(f"Saved teacher features to: {args.output_path}")

    # 5) 保存 index 对照文件（不再保存 mol_id）
    meta_path = os.path.splitext(args.output_path)[0] + "_meta.csv"
    with open(meta_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['index', 'smiles', 'is_failed'])
        failed_set = set(failed_indices)
        for i, smi in enumerate(smiles_list):
            writer.writerow([i, smi, int(i in failed_set)])

    print(f"Saved meta info to: {meta_path}")


if __name__ == '__main__':
    main()