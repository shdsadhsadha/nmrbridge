"""
NMR Proxy Teacher (Graph) 预训练脚本
用法:
    python scripts/pretrain_nmr_teacher.py \
        --data_path ./datasets/train.jsonl \
        --nmr_feat_path ./datasets/nmr_feats_train.pkl \
        --mol_pretrain_path ./checkpoint/mol_pretrain/best_mol_encoder.pt
"""
import os, sys, glob
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from NMR_teacher.dataloader.dataset import PretrainNMRTeacherDataset, collate_graph_nmr
from NMR_teacher.model.graph_encoder import GraphTeacher
from NMR_teacher.model.predictor import NMRPredictor
from NMR_teacher.model.model_utils import save_checkpoint, load_checkpoint, write_result_dict_to_tb
from NMR_teacher.pretrain_utils import train_one_epoch, evaluate
from NMR_teacher.utils.logger import Logger
from NMR_teacher.utils.public_utils import fix_train_random_seed, cal_torch_model_params, setup_device


def parse_args():
    parser = ArgumentParser(description='Pretrain NMR Proxy Teacher (Graph)')
    parser.add_argument('--data_path', type=str, default='./datasets/train.jsonl')
    parser.add_argument('--nmr_feat_path', type=str, default='./datasets/nmr_feats_train.pkl')
    parser.add_argument('--mol_pretrain_path', type=str,
                        default='./checkpoint/mol_pretrain/best_mol_encoder.pt',
                        help='Diff-AE pretrained mol encoder path')
    parser.add_argument('--graph_hidden_dim', type=int, default=256)
    parser.add_argument('--graph_num_layers', type=int, default=4)
    parser.add_argument('--graph_proj_dim', type=int, default=256)
    parser.add_argument('--graph_num_heads', type=int, default=8)
    parser.add_argument('--nmr_feat_dim', type=int, default=256)
    parser.add_argument('--seed', type=int, default=2024)
    parser.add_argument('--runseed', type=int, default=2024)
    parser.add_argument('--ngpus', type=int, default=1)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--n_batch_step_optim', type=int, default=1)
    parser.add_argument('--start_epoch', type=int, default=0)
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--log_dir', default='./logs/nmr_proxy_teacher/')
    return parser.parse_args()


def main():
    args = parse_args()
    device, device_ids = setup_device(args.ngpus)
    fix_train_random_seed(args.runseed)

    log_dir = Path(args.log_dir)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(log_dir / "ckpts", exist_ok=True)
    tb_dir = log_dir / "tb"
    logMaster = Logger(str(log_dir / "logs.log"))
    logger = logMaster.get_logger('main')
    logger.info(f"args: {vars(args)}")
    logger.info(f"device: {device}")
    tb_writer = SummaryWriter(log_dir=str(tb_dir))

    # ---- 数据 ----
    logger.info("Loading datasets...")
    train_dataset = PretrainNMRTeacherDataset(
        data_path=args.data_path,
        nmr_feat_path=args.nmr_feat_path,
        split="train",
        logger=logger,
    )
    valid_dataset = PretrainNMRTeacherDataset(
        data_path=args.data_path,
        nmr_feat_path=args.nmr_feat_path,
        split="valid",
        logger=logger,
    )
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch, shuffle=True,
        num_workers=args.workers, pin_memory=True,
        collate_fn=collate_graph_nmr, drop_last=True,
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=args.batch, shuffle=False,
        num_workers=args.workers, pin_memory=True,
        collate_fn=collate_graph_nmr,
    )
    logger.info(f"Train: {len(train_dataset)}, Valid: {len(valid_dataset)}")
    logger.info(f"Train batches/epoch: {len(train_loader)}")

    # ---- 模型 ----
    graph_teacher = GraphTeacher(
        hidden_dim=args.graph_hidden_dim,
        num_layers=args.graph_num_layers,
        proj_dim=args.graph_proj_dim,
        num_heads=args.graph_num_heads,
        pretrained_path=args.mol_pretrain_path,
    )
    num_features = graph_teacher.in_features

    nmr_predictor = NMRPredictor(
        in_features=num_features,
        out_features=args.nmr_feat_dim,
    )

    logger.info(f"GraphTeacher params: {cal_torch_model_params(graph_teacher, 'M')}")
    logger.info(f"NMRPredictor params: {cal_torch_model_params(nmr_predictor, 'M')}")

    # ---- 优化器 ----
    optim_params = [
        {"params": graph_teacher.parameters()},
        {"params": nmr_predictor.parameters()},
    ]
    optimizer = AdamW(optim_params, lr=args.lr, weight_decay=args.weight_decay)

    criterionL1 = nn.L1Loss()
    criterionL1_none = nn.L1Loss(reduction="none")
    lr_scheduler = None

    # ---- Resume ----
    if args.resume is not None:
        flag, resume_desc = load_checkpoint(
            args.resume, graph_teacher, nmr_predictor,
            optimizer=None, lr_scheduler=None, logger=logger,
        )
        if flag and resume_desc:
            args.start_epoch = int(resume_desc.get('epoch', 0))
            logger.info(f"[resume] from epoch {args.start_epoch}")

    graph_teacher = graph_teacher.to(device)
    nmr_predictor = nmr_predictor.to(device)

    # ---- 训练 ----
    best_loss = np.Inf

    for epoch in range(args.start_epoch, args.epochs):
        train_dict = train_one_epoch(
            graph_teacher, NMRPredictor=nmr_predictor,
            optimizer=optimizer, data_loader=train_loader,
            criterionReg=(criterionL1, criterionL1_none),
            device=device, epoch=epoch, lr_scheduler=lr_scheduler,
            tb_writer=tb_writer, args=args, logger=logger,
        )
        logger.info(f"[train] epoch {epoch}: {train_dict}")

        eval_dict = evaluate(
            graph_teacher, NMRPredictor=nmr_predictor,
            data_loader=valid_loader,
            criterionReg=(criterionL1, criterionL1_none),
            device=device, epoch=epoch, args=args, logger=logger,
        )
        logger.info(f"[valid] epoch {epoch}: {eval_dict}")

        model_dict = {"graph_teacher": graph_teacher, "NMRPredictor": nmr_predictor}
        optimizer_dict = {"optimizer": optimizer}

        cur_loss = train_dict["total_loss"]

        # save best
        if best_loss > cur_loss:
            files2remove = glob.glob(str(log_dir / "ckpts" / "best_epoch*"))
            for f in files2remove:
                os.remove(f)
            best_loss = cur_loss
            best_pre = f"best_epoch={epoch}_loss={best_loss:.4f}"
            save_checkpoint(
                model_dict, optimizer_dict, None,
                train_dict, epoch,
                save_path=str(log_dir / "ckpts"),
                name_pre=best_pre, name_post="", logger=logger,
            )

        # save last
        save_checkpoint(
            model_dict, optimizer_dict, None,
            train_dict, epoch,
            save_path=str(log_dir / "ckpts"),
            name_pre="last", name_post="", logger=logger,
        )

        write_result_dict_to_tb(tb_writer, train_dict, optimizer_dict={"optimizer": optimizer})

    logger.info(f"Training done. Best loss: {best_loss:.4f}")


if __name__ == '__main__':
    main()