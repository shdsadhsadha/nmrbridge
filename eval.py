"""
验证 NMR Proxy Teacher 训练效果

验证内容：
1. L1 / L2 对齐误差（越低越好）
2. 余弦相似度分布（越接近 1 越好）
3. 检索准确率 Top-1/5/10（越高越好）
4. t-SNE 可视化（pred vs target 是否重叠）

用法：
    python scripts/eval_nmr_teacher.py \
        --val_path ./datasets/val.jsonl \
        --nmr_feat_path ./datasets/nmr_feats_train.pkl \
        --teacher_ckpt ./logs/nmr_proxy_teacher/ckpts/best_epoch=XX_loss=XX.pth \
        --mol_pretrain_path ./checkpoint/mol_pretrain/best_mol_encoder.pt
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from NMR_teacher.dataloader.dataset import PretrainNMRTeacherDataset, collate_graph_nmr
from NMR_teacher.model.graph_encoder import GraphTeacher
from NMR_teacher.model.predictor import NMRPredictor


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate NMR Proxy Teacher')
    parser.add_argument('--val_path', type=str, default='/root/autodl-tmp/data/processed/val.jsonl',
                        help='验证集 jsonl 路径')
    parser.add_argument('--nmr_feat_path', type=str, default='./datasets/nmr_feats_val.pkl',
                        help='预提取的 NMR 特征 pkl')
    parser.add_argument('--teacher_ckpt', type=str, default='/root/logs/nmr_proxy_teacher/ckpts/best_epoch=29_loss=0.0115.pth',
                        help='训练好的 teacher checkpoint (.pth)')
    parser.add_argument('--mol_pretrain_path', type=str,
                        default='./scripts/checkpoint/mol_pretrain/best_mol_encoder.pt',
                        help='Diff-AE 预训练权重（构建 GraphTeacher 时需要）')
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--num_layers', type=int, default=4)
    parser.add_argument('--proj_dim', type=int, default=256)
    parser.add_argument('--num_heads', type=int, default=8)
    parser.add_argument('--nmr_feat_dim', type=int, default=256)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--save_dir', type=str, default='./eval_results/',
                        help='保存评估结果和可视化的目录')
    parser.add_argument('--max_samples', type=int, default=50000)
    return parser.parse_args()


def load_teacher(args, device):
    """加载训练好的 graph_teacher + NMRPredictor"""
    # 1) 构建模型
    graph_teacher = GraphTeacher(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        proj_dim=args.proj_dim,
        num_heads=args.num_heads,
        pretrained_path=None,  # 不从 Diff-AE 加载，从 teacher ckpt 加载
    )
    nmr_predictor = NMRPredictor(
        in_features=args.hidden_dim,
        out_features=args.nmr_feat_dim,
    )

    # 2) 加载 teacher checkpoint
    print(f"Loading teacher from: {args.teacher_ckpt}")
    ckpt = torch.load(args.teacher_ckpt, map_location='cpu', weights_only=False)

    if 'graph_teacher' in ckpt:
        graph_teacher.load_state_dict(ckpt['graph_teacher'])
        print("  graph_teacher loaded")
    else:
        print("  WARNING: 'graph_teacher' not found in checkpoint")

    if 'NMRPredictor' in ckpt:
        nmr_predictor.load_state_dict(ckpt['NMRPredictor'])
        print("  NMRPredictor loaded")
    else:
        print("  WARNING: 'NMRPredictor' not found in checkpoint")

    graph_teacher.to(device).eval()
    nmr_predictor.to(device).eval()

    for p in graph_teacher.parameters():
        p.requires_grad_(False)
    for p in nmr_predictor.parameters():
        p.requires_grad_(False)

    return graph_teacher, nmr_predictor


@torch.no_grad()
def extract_predictions(graph_teacher, nmr_predictor, loader, device):
    """提取所有验证样本的 pred 和 target"""
    all_pred = []
    all_target = []

    for batch in tqdm(loader, desc="Extracting"):
        mol_batch = batch['mol_batch'].to(device)
        nmr_feat = batch['nmr_feat'].to(device)

        graph_feat = graph_teacher(mol_batch)
        pred_nmr = nmr_predictor(graph_feat)

        all_pred.append(pred_nmr.cpu())
        all_target.append(nmr_feat.cpu())

    all_pred = torch.cat(all_pred, dim=0)      # (N, D)
    all_target = torch.cat(all_target, dim=0)  # (N, D)
    return all_pred, all_target


def compute_alignment_metrics(pred, target):
    """计算对齐质量指标"""
    N, D = pred.shape

    # 1) L1 / L2
    l1 = F.l1_loss(pred, target).item()
    l2 = F.mse_loss(pred, target).sqrt().item()

    # 2) 逐样本余弦相似度
    pred_norm = F.normalize(pred, dim=-1)
    target_norm = F.normalize(target, dim=-1)
    cos_sim = (pred_norm * target_norm).sum(dim=-1)  # (N,)
    cos_mean = cos_sim.mean().item()
    cos_median = cos_sim.median().item()
    cos_min = cos_sim.min().item()

    # 3) 检索准确率
    # sim_matrix[i, j] = cosine(pred[i], target[j])
    sim_matrix = torch.mm(pred_norm, target_norm.t())  # (N, N)
    retrieval_metrics = {}
    for k in [1, 5, 10]:
        topk_indices = sim_matrix.topk(k, dim=1).indices  # (N, k)
        labels = torch.arange(N).unsqueeze(1)  # (N, 1)
        correct = (topk_indices == labels).any(dim=1).float()
        retrieval_metrics[f'top{k}'] = correct.mean().item()

    return {
        'l1_loss': l1,
        'rmse': l2,
        'cos_sim_mean': cos_mean,
        'cos_sim_median': cos_median,
        'cos_sim_min': cos_min,
        'cosine_sims': cos_sim.numpy(),
        **retrieval_metrics,
    }


def print_report(metrics, logger_fn=print):
    """打印评估报告"""
    logger_fn("\n" + "=" * 60)
    logger_fn("NMR Proxy Teacher 评估报告")
    logger_fn("=" * 60)

    logger_fn(f"\n【对齐误差】")
    logger_fn(f"  L1 Loss:          {metrics['l1_loss']:.6f}")
    logger_fn(f"  RMSE:             {metrics['rmse']:.6f}")

    logger_fn(f"\n【余弦相似度】")
    logger_fn(f"  Mean:             {metrics['cos_sim_mean']:.4f}")
    logger_fn(f"  Median:           {metrics['cos_sim_median']:.4f}")
    logger_fn(f"  Min:              {metrics['cos_sim_min']:.4f}")

    logger_fn(f"\n【检索准确率】")
    logger_fn(f"  Top-1:            {metrics['top1']:.4f}  ({metrics['top1']*100:.2f}%)")
    logger_fn(f"  Top-5:            {metrics['top5']:.4f}  ({metrics['top5']*100:.2f}%)")
    logger_fn(f"  Top-10:           {metrics['top10']:.4f}  ({metrics['top10']*100:.2f}%)")

    # 判断质量
    logger_fn(f"\n【质量判断】")
    if metrics['cos_sim_mean'] > 0.9:
        logger_fn("  ✅ 余弦相似度 > 0.9，对齐质量优秀")
    elif metrics['cos_sim_mean'] > 0.7:
        logger_fn("  ⚠️ 余弦相似度 0.7~0.9，对齐质量尚可")
    else:
        logger_fn("  ❌ 余弦相似度 < 0.7，对齐质量较差，建议检查训练")

    if metrics['top1'] > 0.5:
        logger_fn("  ✅ Top-1 检索准确率 > 50%，teacher 能有效区分分子")
    elif metrics['top1'] > 0.2:
        logger_fn("  ⚠️ Top-1 检索准确率 20%~50%，区分能力一般")
    else:
        logger_fn("  ❌ Top-1 检索准确率 < 20%，teacher 可能无法有效承载 NMR 知识")

    logger_fn("=" * 60)


def save_visualizations(pred, target, cosine_sims, save_dir):
    """保存可视化图"""
    os.makedirs(save_dir, exist_ok=True)

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        # 1) 余弦相似度分布直方图
        fig, ax = plt.subplots(1, 1, figsize=(8, 5))
        ax.hist(cosine_sims, bins=50, color='steelblue', edgecolor='white', alpha=0.8)
        ax.axvline(x=np.mean(cosine_sims), color='red', linestyle='--',
                   label=f'Mean: {np.mean(cosine_sims):.4f}')
        ax.set_xlabel('Cosine Similarity', fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title('Proxy Teacher: Predicted vs Target NMR Feature Similarity', fontsize=13)
        ax.legend(fontsize=11)
        plt.tight_layout()
        path = os.path.join(save_dir, 'cosine_similarity_hist.png')
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"  Saved: {path}")

        # 2) L1 逐样本误差分布
        per_sample_l1 = (pred - target).abs().mean(dim=-1).numpy()
        fig, ax = plt.subplots(1, 1, figsize=(8, 5))
        ax.hist(per_sample_l1, bins=50, color='coral', edgecolor='white', alpha=0.8)
        ax.axvline(x=np.mean(per_sample_l1), color='red', linestyle='--',
                   label=f'Mean: {np.mean(per_sample_l1):.4f}')
        ax.set_xlabel('Per-sample L1 Loss', fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title('Proxy Teacher: Per-sample Alignment Error', fontsize=13)
        ax.legend(fontsize=11)
        plt.tight_layout()
        path = os.path.join(save_dir, 'per_sample_l1_hist.png')
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"  Saved: {path}")

        # 3) t-SNE 可视化（采样子集）
        max_tsne = min(2000, pred.shape[0])
        indices = np.random.choice(pred.shape[0], max_tsne, replace=False)
        pred_sub = pred[indices].numpy()
        target_sub = target[indices].numpy()

        try:
            from sklearn.manifold import TSNE
            combined = np.concatenate([pred_sub, target_sub], axis=0)
            tsne = TSNE(n_components=2, perplexity=30, random_state=42, n_iter=1000)
            embedded = tsne.fit_transform(combined)

            pred_emb = embedded[:max_tsne]
            target_emb = embedded[max_tsne:]

            fig, ax = plt.subplots(1, 1, figsize=(8, 8))
            ax.scatter(target_emb[:, 0], target_emb[:, 1], c='steelblue', alpha=0.3,
                       s=10, label='Target (NMR feat)')
            ax.scatter(pred_emb[:, 0], pred_emb[:, 1], c='coral', alpha=0.3,
                       s=10, label='Predicted (Proxy Teacher)')
            ax.legend(fontsize=12, markerscale=3)
            ax.set_title(f't-SNE Visualization (n={max_tsne})', fontsize=13)
            ax.set_xticks([])
            ax.set_yticks([])
            plt.tight_layout()
            path = os.path.join(save_dir, 'tsne_pred_vs_target.png')
            plt.savefig(path, dpi=150)
            plt.close()
            print(f"  Saved: {path}")

        except ImportError:
            print("  [!] sklearn not installed, skip t-SNE")

        # 4) 检索相似度热图（小子集）
        max_heatmap = min(50, pred.shape[0])
        pred_sub_h = F.normalize(pred[:max_heatmap], dim=-1)
        target_sub_h = F.normalize(target[:max_heatmap], dim=-1)
        sim = torch.mm(pred_sub_h, target_sub_h.t()).numpy()

        fig, ax = plt.subplots(1, 1, figsize=(8, 7))
        im = ax.imshow(sim, cmap='YlOrRd', vmin=-0.5, vmax=1.0)
        ax.set_xlabel('Target NMR Feature Index', fontsize=11)
        ax.set_ylabel('Predicted Feature Index', fontsize=11)
        ax.set_title(f'Cosine Similarity Heatmap (n={max_heatmap})', fontsize=13)
        plt.colorbar(im, ax=ax, shrink=0.8)
        plt.tight_layout()
        path = os.path.join(save_dir, 'similarity_heatmap.png')
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"  Saved: {path}")

    except ImportError:
        print("  [!] matplotlib not installed, skip all visualizations")


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.save_dir, exist_ok=True)

    print(f"Device: {device}")
    print(f"Val data: {args.val_path}")
    print(f"Teacher ckpt: {args.teacher_ckpt}")

    # 1) 加载模型
    graph_teacher, nmr_predictor = load_teacher(args, device)

    # 2) 加载验证数据
    val_dataset = PretrainNMRTeacherDataset(
        data_path=args.val_path,
        nmr_feat_path=args.nmr_feat_path,
        split="all",
        max_samples=args.max_samples,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        collate_fn=collate_graph_nmr,
    )
    print(f"Validation samples: {len(val_dataset)}")

    # 3) 提取预测
    pred, target = extract_predictions(graph_teacher, nmr_predictor, val_loader, device)
    print(f"Pred shape: {pred.shape}, Target shape: {target.shape}")

    # 4) 计算指标
    metrics = compute_alignment_metrics(pred, target)

    # 5) 打印报告
    print_report(metrics)

    # 6) 保存可视化
    print("\n生成可视化...")
    save_visualizations(pred, target, metrics['cosine_sims'], args.save_dir)

    # 7) 保存数值结果
    result_path = os.path.join(args.save_dir, 'eval_metrics.txt')
    with open(result_path, 'w') as f:
        for k, v in metrics.items():
            if k == 'cosine_sims':
                continue
            f.write(f"{k}: {v}\n")
    print(f"\n数值结果已保存: {result_path}")

    print("\n评估完成！")


if __name__ == '__main__':
    main()