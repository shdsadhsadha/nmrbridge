# train_nmrbridge_3d.py
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from tqdm import tqdm
from torch.utils.data import DataLoader
from torch_geometric.nn import global_mean_pool

# ===================== 路径 =====================
DOWNSTREAM_ROOT = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(DOWNSTREAM_ROOT)
GEOM3D_ROOT = os.path.join(DOWNSTREAM_ROOT, "Geom3D")
GEOM3D_DATASETS = os.path.join(GEOM3D_ROOT, "datasets")
GEOM3D_MODELS = os.path.join(GEOM3D_ROOT, "models")

sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, DOWNSTREAM_ROOT)
sys.path.insert(0, GEOM3D_ROOT)
sys.path.insert(0, GEOM3D_DATASETS)
sys.path.insert(0, GEOM3D_MODELS)

from dataset_3D_Full import MoleculeDataset3DFull
from dataset_OneAtom import MoleculeDatasetOneAtom
from SchNet import SchNet
from EGNN import EGNN

from data_utils import DualCollater
from logger import Logger
from splitters import qm9_random_customized_01, qm9_random_customized_02, random_split

from distillation_utils import get_classifier, Predictor
from dataset_QM9_nmr_tasks import MoleculeDatasetQM9NMRTasks
from config_distillation import args

# ===================== 原子类型映射（QM9 batch.x 的实际值）=====================
ATOM_KEY_MAP = {"H": 0, "C": 5, "N": 6, "O": 7, "F": 8}
ATOM_NAME_MAP = {0: "H", 5: "C", 6: "N", 7: "O", 8: "F"}
ALL_ATOM_KEYS = list(ATOM_KEY_MAP.values())


# ===================== utils =====================
def mean_abs_err_sum(pred, target):
    abs_err = torch.abs(pred - target)
    return abs_err.sum().item(), abs_err.numel()


def preprocess_input(one_hot, charges, charge_power, charge_scale, device):
    charge_tensor = (charges.unsqueeze(-1) / charge_scale).pow(
        torch.arange(charge_power + 1.0, device=device, dtype=torch.float32)
    )
    charge_tensor = charge_tensor.view(charges.shape + (1, charge_power + 1))
    atom_scalars = (one_hot.unsqueeze(-1) * charge_tensor)
    atom_scalars = atom_scalars.view(charges.shape[:1] + (-1,))
    return atom_scalars


class RandomRotation(object):
    def __call__(self, x):
        M = np.random.randn(3, 3)
        Q, __ = np.linalg.qr(M)
        return (x @ Q).float()


def split_dataset(dataset, logger=None):
    log = print if logger is None else logger.info
    n = len(dataset)

    if args.split == "customized_01":
        if n < 120000:
            log(f"Dataset size={n} < 120000, fallback to 8:1:1 random split.")
            train_dataset, valid_dataset, test_dataset = random_split(
                dataset, frac_train=0.8, frac_valid=0.1, frac_test=0.1, seed=args.seed
            )
        else:
            train_dataset, valid_dataset, test_dataset = qm9_random_customized_01(
                dataset, null_value=0, seed=args.seed, logger=None
            )
        log("customized random (01) on QM9")

    elif args.split == "customized_02":
        if n < 120000:
            log(f"Dataset size={n} < 120000, fallback to 8:1:1 random split.")
            train_dataset, valid_dataset, test_dataset = random_split(
                dataset, frac_train=0.8, frac_valid=0.1, frac_test=0.1, seed=args.seed
            )
        else:
            train_dataset, valid_dataset, test_dataset = qm9_random_customized_02(
                dataset, null_value=0, seed=args.seed, logger=None
            )
        log("customized random (02) on QM9")
    else:
        raise ValueError(f"Invalid split option on {args.dataset}.")

    log(f"{len(train_dataset)}\t{len(valid_dataset)}\t{len(test_dataset)}")
    return train_dataset, valid_dataset, test_dataset


def model_setup_for_task(node_class, task_name):
    if args.model_3d == "SchNet":
        model = SchNet(
            hidden_channels=args.emb_dim,
            num_filters=args.SchNet_num_filters,
            num_interactions=args.SchNet_num_interactions,
            num_gaussians=args.SchNet_num_gaussians,
            cutoff=args.SchNet_cutoff,
            readout=args.SchNet_readout,
            node_class=node_class,
        )
        hidden_dim = args.emb_dim

    elif args.model_3d == "EGNN":
        in_node_nf = node_class * (1 + args.EGNN_charge_power)
        model = EGNN(
            in_node_nf=in_node_nf,
            in_edge_nf=0,
            hidden_nf=args.emb_dim,
            n_layers=args.EGNN_n_layers,
            positions_weight=args.EGNN_positions_weight,
            attention=args.EGNN_attention,
            node_attr=args.EGNN_node_attr,
        )
        hidden_dim = args.emb_dim
    else:
        raise ValueError(f"Only SchNet/EGNN supported, got {args.model_3d}.")

    if task_name in ["mu", "alpha", "r2", "homo", "lumo", "gap"]:
        head = nn.Linear(hidden_dim, 1)
    elif task_name == "sigma_iso":
        head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
    elif task_name in ["1JHC", "3JHH"]:
        head = nn.Sequential(
            nn.Linear(2 * hidden_dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
    else:
        raise ValueError(f"Unknown task_name: {task_name}")

    return model, head, hidden_dim


def get_distill_loss(y_student, y_teacher):
    assert y_student.shape[0] == y_teacher.shape[0]
    return F.smooth_l1_loss(y_student, y_teacher, reduction='mean')


def get_sigma_atom_mask(task_name):
    """返回当前任务需要过滤的原子类型key，None表示全部。
    对 sigma_iso 和 delta 都适用（都是原子级 NMR 属性）。"""
    if task_name not in ["sigma_iso", "delta"]:
        return None
    eval_atom = getattr(args, "sigma_eval_atom", "all")
    if eval_atom == "all":
        return None
    if eval_atom not in ATOM_KEY_MAP:
        return None
    return ATOM_KEY_MAP[eval_atom]


@torch.no_grad()
def compute_train_stats(train_dataset, dataset_obj, task_name, device):
    n = 0
    mean = 0.0
    M2 = 0.0

    graph_task_id = None
    if task_name in ["mu", "alpha", "r2", "homo", "lumo", "gap"]:
        graph_task_id = dataset_obj.graph_task2id[task_name]

    cpl_type_id = None
    if task_name in ["1JHC", "3JHH"]:
        if task_name not in dataset_obj.cpl_type2id:
            raise ValueError(f"{task_name} not found in edge_targets types: {dataset_obj.cpl_types}")
        cpl_type_id = dataset_obj.cpl_type2id[task_name]

    # sigma_iso 按原子类型过滤
    sigma_atom_key = get_sigma_atom_mask(task_name)

    for i in range(len(train_dataset)):
        d = train_dataset[i]

        if task_name in ["mu", "alpha", "r2", "homo", "lumo", "gap"]:
            if ("y_graph" not in d) or (not torch.isfinite(d.y_graph[0, graph_task_id])):
                continue
            vals = d.y_graph[0, graph_task_id].view(1)

        elif task_name in ["sigma_iso", "delta"]:
            if task_name == "sigma_iso":
                attr_name, attr_mask = "sigma_iso", "sigma_mask"
            else:
                attr_name, attr_mask = "delta", "delta_mask"
            mask = getattr(d, attr_mask)
            if mask.sum() == 0:
                continue
            if sigma_atom_key is not None:
                atom_mask = (d.x == sigma_atom_key)
                mask = mask & atom_mask
            if mask.sum() == 0:
                continue
            vals = getattr(d, attr_name)[mask].view(-1)

        elif task_name in ["1JHC", "3JHH"]:
            if ("cpl_type" not in d) or (d.cpl_type.numel() == 0):
                continue
            type_mask = (d.cpl_type == cpl_type_id)
            if type_mask.sum() == 0:
                continue
            vals = d.cpl_y[type_mask].view(-1)
        else:
            raise RuntimeError

        vals = vals.detach().cpu().numpy().astype(np.float64)
        for x in vals:
            n += 1
            delta = x - mean
            mean += delta / n
            delta2 = x - mean
            M2 += delta * delta2

    if n < 2:
        return torch.tensor(0.0, device=device), torch.tensor(1.0, device=device)

    var = M2 / (n - 1)
    std = np.sqrt(max(var, 1e-12))
    return (torch.tensor(mean, device=device, dtype=torch.float32),
            torch.tensor(std, device=device, dtype=torch.float32))


def forward_encoder(model, batch, device, node_class):
    if args.model_3d == "SchNet":
        graph_repr, node_repr = model(batch.x, batch.positions, batch.batch, return_latent=True)
    elif args.model_3d == "EGNN":
        x_one_hot = F.one_hot(batch.x, num_classes=node_class).float()
        x = preprocess_input(
            x_one_hot, batch.x,
            charge_power=args.EGNN_charge_power,
            charge_scale=node_class,
            device=device,
        )
        node_repr = model(
            x=x, positions=batch.positions,
            edge_index=batch.full_edge_index, edge_attr=None,
        )
        graph_repr = global_mean_pool(node_repr, batch.batch)
    else:
        raise RuntimeError
    return graph_repr, node_repr


def compute_task_loss_and_mae(batch, graph_repr, node_repr, head, task_name,
                               TRAIN_mean, TRAIN_std, dataset_obj):
    graph_task_id = None
    if task_name in ["mu", "alpha", "r2", "homo", "lumo", "gap"]:
        graph_task_id = dataset_obj.graph_task2id[task_name]

    cpl_type_id = None
    if task_name in ["1JHC", "3JHH"]:
        cpl_type_id = dataset_obj.cpl_type2id[task_name]

    sigma_atom_key = get_sigma_atom_mask(task_name)

    # ---- graph-level ----
    if task_name in ["mu", "alpha", "r2", "homo", "lumo", "gap"]:
        pred = head(graph_repr).view(-1)
        B = graph_repr.size(0)
        y = batch.y_graph.view(B, -1)[:, graph_task_id].view(-1)

        valid = torch.isfinite(y)
        if valid.sum() == 0:
            return torch.zeros((), device=pred.device), 0.0, 0

        pred_v = pred[valid]
        y_v = y[valid]

        y_norm = (y_v - TRAIN_mean) / TRAIN_std
        loss = F.l1_loss(pred_v, y_norm) if args.loss == "mae" else F.mse_loss(pred_v, y_norm)

        pred_denorm = pred_v * TRAIN_std + TRAIN_mean
        mae_sum, mae_cnt = mean_abs_err_sum(pred_denorm.detach(), y_v.detach())
        return loss, mae_sum, mae_cnt

    # ---- node-level (sigma_iso) ----
    if task_name == "sigma_iso":
        pred_node = head(node_repr).squeeze(-1)
        mask = batch.sigma_mask

        # 按原子类型过滤
        if sigma_atom_key is not None:
            atom_mask = (batch.x == sigma_atom_key)
            mask = mask & atom_mask

        if mask.sum() == 0:
            return torch.zeros((), device=pred_node.device), 0.0, 0

        y = batch.sigma_iso
        pred_sel = pred_node[mask]
        y_sel = y[mask]

        y_norm = (y_sel - TRAIN_mean) / TRAIN_std
        loss = F.l1_loss(pred_sel, y_norm) if args.loss == "mae" else F.mse_loss(pred_sel, y_norm)

        pred_denorm = pred_sel * TRAIN_std + TRAIN_mean
        mae_sum, mae_cnt = mean_abs_err_sum(pred_denorm.detach(), y_sel.detach())
        return loss, mae_sum, mae_cnt

    # ---- node-level (delta / chemical shift) ----
    if task_name == "delta":
        pred_node = head(node_repr).squeeze(-1)
        mask = batch.delta_mask

        # 按原子类型过滤
        if sigma_atom_key is not None:
            atom_mask = (batch.x == sigma_atom_key)
            mask = mask & atom_mask

        if mask.sum() == 0:
            return torch.zeros((), device=pred_node.device), 0.0, 0

        y = batch.delta
        pred_sel = pred_node[mask]
        y_sel = y[mask]

        y_norm = (y_sel - TRAIN_mean) / TRAIN_std
        loss = F.l1_loss(pred_sel, y_norm) if args.loss == "mae" else F.mse_loss(pred_sel, y_norm)

        pred_denorm = pred_sel * TRAIN_std + TRAIN_mean
        mae_sum, mae_cnt = mean_abs_err_sum(pred_denorm.detach(), y_sel.detach())
        return loss, mae_sum, mae_cnt

    # ---- edge-level (1JHC / 3JHH) ----
    if task_name in ["1JHC", "3JHH"]:
        if batch.cpl_type.numel() == 0:
            return torch.zeros((), device=graph_repr.device), 0.0, 0

        edge_mask = (batch.cpl_type == cpl_type_id)
        if edge_mask.sum() == 0:
            return torch.zeros((), device=graph_repr.device), 0.0, 0

        src = batch.cpl_index[0, edge_mask]
        dst = batch.cpl_index[1, edge_mask]
        y = batch.cpl_y[edge_mask].view(-1)

        hi, hj = node_repr[src], node_repr[dst]
        dist = (batch.positions[src] - batch.positions[dst]).norm(dim=-1, keepdim=True)
        pair_feat = torch.cat([hi, hj, dist], dim=-1)

        pred = head(pair_feat).view(-1)

        y_norm = (y - TRAIN_mean) / TRAIN_std
        loss = F.l1_loss(pred, y_norm) if args.loss == "mae" else F.mse_loss(pred, y_norm)

        pred_denorm = pred * TRAIN_std + TRAIN_mean
        mae_sum, mae_cnt = mean_abs_err_sum(pred_denorm.detach(), y.detach())
        return loss, mae_sum, mae_cnt

    raise RuntimeError(f"Unknown task: {task_name}")


def train_one_epoch(epoch, device, loader, optimizer, model, head,
                    alignMapper, NMRPred, node_class, TRAIN_mean, TRAIN_std, dataset_obj):
    model.train()
    head.train()
    alignMapper.train()
    NMRPred.eval()

    loss_acc = 0.0
    task_loss_acc = 0.0
    kd_loss_acc = 0.0
    mae_sum_acc = 0.0
    mae_cnt_acc = 0

    L = tqdm(loader, ncols=160) if args.verbose else loader
    for step, batch in enumerate(L):
        batch = batch.to(device)

        graph_repr, node_repr = forward_encoder(model, batch, device, node_class)

        # ---- distillation ----
        kd_loss = torch.zeros((), device=device)
        if args.use_nmr_distill:
            mapped = alignMapper(graph_repr)
            nmr_student = NMRPred(mapped)
            with torch.no_grad():
                nmr_teacher = NMRPred(batch.nmr_feat)
            kd_loss = get_distill_loss(nmr_student, nmr_teacher)

        # ---- task loss ----
        task_loss, mae_sum, mae_cnt = compute_task_loss_and_mae(
            batch, graph_repr, node_repr, head, args.task,
            TRAIN_mean, TRAIN_std, dataset_obj
        )

        loss = task_loss + args.weight_nmr * kd_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_acc += loss.item()
        task_loss_acc += task_loss.item()
        kd_loss_acc += (args.weight_nmr * kd_loss.item())
        mae_sum_acc += mae_sum
        mae_cnt_acc += mae_cnt

        if args.verbose:
            cur_mae = (mae_sum_acc / max(mae_cnt_acc, 1))
            L.desc = (f"[train ep{epoch}] loss={loss_acc/(step+1):.4f} "
                      f"task={task_loss_acc/(step+1):.4f} kd={kd_loss_acc/(step+1):.4f} "
                      f"mae={cur_mae:.4f}")

    avg_loss = loss_acc / len(loader)
    avg_task = task_loss_acc / len(loader)
    avg_kd = kd_loss_acc / len(loader)
    avg_mae = mae_sum_acc / max(mae_cnt_acc, 1)
    return {"total_loss": avg_loss, "task_loss": avg_task, "kd_loss": avg_kd, "mae": avg_mae}


@torch.no_grad()
def eval_model(device, loader, model, head, node_class, TRAIN_mean, TRAIN_std, dataset_obj):
    model.eval()
    head.eval()

    mae_sum_acc = 0.0
    mae_cnt_acc = 0

    # 按原子类型统计（用正确的key）
    atom_mae = {k: [0.0, 0] for k in ALL_ATOM_KEYS}

    for batch in loader:
        batch = batch.to(device)
        graph_repr, node_repr = forward_encoder(model, batch, device, node_class)

        _, mae_sum, mae_cnt = compute_task_loss_and_mae(
            batch, graph_repr, node_repr, head, args.task,
            TRAIN_mean, TRAIN_std, dataset_obj
        )
        mae_sum_acc += mae_sum
        mae_cnt_acc += mae_cnt

        # 按原子类型分开统计（对sigma_iso和delta任务）
        if args.task in ["sigma_iso", "delta"]:
            pred_node = head(node_repr).squeeze(-1)
            if args.task == "sigma_iso":
                mask = batch.sigma_mask
                y = batch.sigma_iso
            else:
                mask = batch.delta_mask
                y = batch.delta

            for atom_num in ALL_ATOM_KEYS:
                atom_mask = mask & (batch.x == atom_num)
                if atom_mask.sum() == 0:
                    continue
                pred_a_norm = pred_node[atom_mask]
                y_a = y[atom_mask]
                # 用训练时的mean/std反标准化
                pred_a_denorm = pred_a_norm * TRAIN_std + TRAIN_mean
                err = torch.abs(pred_a_denorm - y_a).sum().item()
                cnt = atom_mask.sum().item()
                atom_mae[atom_num][0] += err
                atom_mae[atom_num][1] += cnt

    overall_mae = mae_sum_acc / max(mae_cnt_acc, 1)

    if args.task in ["sigma_iso", "delta"]:
        per_atom_str = "  ".join([
            f"{ATOM_NAME_MAP[k]}: {atom_mae[k][0]/max(atom_mae[k][1],1):.4f} ppm ({atom_mae[k][1]})"
            for k in ALL_ATOM_KEYS if atom_mae[k][1] > 0
        ])

        # 按 sigma_eval_atom 决定用哪个MAE作为模型选择基准
        sigma_atom_key = get_sigma_atom_mask(args.task)
        if sigma_atom_key is not None and atom_mae[sigma_atom_key][1] > 0:
            primary_mae = atom_mae[sigma_atom_key][0] / max(atom_mae[sigma_atom_key][1], 1)
        else:
            primary_mae = overall_mae

        return (primary_mae, per_atom_str, overall_mae)

    return (overall_mae, "", overall_mae)


def main():
    if not os.path.exists(args.output_model_dir):
        os.makedirs(args.output_model_dir, exist_ok=True)

    log_path = f"{args.output_model_dir}/logs.log"
    logMaster = Logger(str(log_path))
    logger = logMaster.get_logger('main')
    logger.info("run command: " + " ".join(sys.argv))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda:" + str(args.device)) if torch.cuda.is_available() else torch.device("cpu")
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    rotation_transform = RandomRotation() if args.use_rotation_transform else None

    assert "QM9" in args.dataset, \
        f"This script is specialized for QM9-style gdb_x mol_id, got: {args.dataset}"
    assert args.task in ["mu", "alpha", "r2", "homo", "lumo", "gap",
                         "sigma_iso", "delta", "1JHC", "3JHH"], \
        f"task not supported: {args.task}"

    # 打印 sigma_eval_atom 设置
    sigma_eval_atom = getattr(args, "sigma_eval_atom", "all")
    logger.info(f"task={args.task}, sigma_eval_atom={sigma_eval_atom}")

    # ===================== dataset =====================
    data_root = f"{args.dataroot}/{args.dataset}"

    dataset = MoleculeDatasetQM9NMRTasks(
        root=data_root,
        dataset=args.dataset,
        task="qm9",
        rotation_transform=rotation_transform,
        nmr_feat_path=args.nmr_feat_path,
        graph_targets_csv=args.graph_targets_csv,
        node_targets_csv=args.node_targets_csv,
        edge_targets_csv=args.edge_targets_csv,
    )

    # Save reference to dataset with NMR task metadata (cpl_type2id etc.) before wrapping
    dataset_obj = dataset

    if args.model_3d == "EGNN":
        data_root_full = f"{args.dataroot}/{args.dataset}_full"
        dataset = MoleculeDataset3DFull(data_root_full, preprcessed_dataset=dataset)

    if args.only_one_atom_type:
        data_root_one = "{}_one_atom".format(dataset.root)
        dataset = MoleculeDatasetOneAtom(data_root_one, preprcessed_dataset=dataset)

    train_dataset, valid_dataset, test_dataset = split_dataset(dataset, logger=logger)

    collate_fn = DualCollater(follow_batch=[], multigpu=False)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=collate_fn, drop_last=True
    )
    val_loader = DataLoader(
        valid_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn
    )

    # ===================== model + head =====================
    node_class = 119
    model, head, hidden_dim = model_setup_for_task(node_class=node_class, task_name=args.task)

    # ---- distillation modules ----
    teacher_dim = 256
    alignMapper = get_classifier("arch3", hidden_dim, teacher_dim)
    NMRPred = Predictor(in_features=teacher_dim, out_features=256)

    if args.pretrained_pth != "":
        logger.info(f"Loading NMR predictor from: {args.pretrained_pth}")
        ckpt = torch.load(args.pretrained_pth, map_location='cpu', weights_only=False)
        if "NMRPredictor" in ckpt:
            NMRPred.load_state_dict(ckpt["NMRPredictor"])
            logger.info("Loaded NMRPredictor successfully")
        else:
            logger.info("WARNING: NMRPredictor not found in checkpoint, using random init")

    for p in NMRPred.parameters():
        p.requires_grad = False
    NMRPred.eval()

    model.to(device)
    head.to(device)
    alignMapper.to(device)
    NMRPred.to(device)

    # ===================== optimizer =====================
    param_group = [
        {"params": model.parameters(), "lr": args.lr},
        {"params": head.parameters(), "lr": args.lr},
        {"params": alignMapper.parameters(), "lr": args.lr},
    ]
    optimizer = optim.Adam(param_group, lr=args.lr, weight_decay=args.decay)

    # ===================== mean/std =====================
    TRAIN_mean, TRAIN_std = compute_train_stats(
        train_dataset, dataset_obj=dataset_obj, task_name=args.task, device=device
    )
    logger.info(f"[stats] task={args.task}, sigma_eval_atom={sigma_eval_atom}, "
                f"mean={TRAIN_mean.item():.6f}, std={TRAIN_std.item():.6f}")

    # ===================== resume =====================
    best_val = 1e18
    best_epoch = 0
    best_test = 1e18
    best_test_atom_str = ""
    train_mae_list, val_mae_list, test_mae_list = [], [], []
    start_epoch = 1

    resume_path = getattr(args, 'resume', '')
    if resume_path != '' and os.path.isfile(resume_path):
        logger.info(f"Resuming from checkpoint: {resume_path}")
        ckpt = torch.load(resume_path, map_location='cpu')
        model.load_state_dict(ckpt["model"])
        head.load_state_dict(ckpt["head"])
        alignMapper.load_state_dict(ckpt["alignMapper"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_val = ckpt.get("best_val", 1e18)
        best_test = ckpt.get("best_test", 1e18)
        best_epoch = ckpt.get("best_epoch", 0)
        train_mae_list = ckpt.get("train_mae_list", [])
        val_mae_list = ckpt.get("val_mae_list", [])
        test_mae_list = ckpt.get("test_mae_list", [])
        logger.info(f"Resumed from epoch {start_epoch}, best_val={best_val:.6f}")

    # ===================== training loop =====================
    for epoch in range(start_epoch, args.epochs + 1):
        start_time = time.time()

        train_dict = train_one_epoch(
            epoch, device, train_loader, optimizer,
            model, head, alignMapper, NMRPred,
            node_class, TRAIN_mean, TRAIN_std, dataset_obj
        )

        val_result = eval_model(device, val_loader, model, head, node_class,
                                TRAIN_mean, TRAIN_std, dataset_obj)
        test_result = eval_model(device, test_loader, model, head, node_class,
                                 TRAIN_mean, TRAIN_std, dataset_obj)

        val_mae = val_result[0]
        val_atom_str = val_result[1]
        val_overall = val_result[2]
        test_mae = test_result[0]
        test_atom_str = test_result[1]
        test_overall = test_result[2]

        train_mae_list.append(train_dict["mae"])
        val_mae_list.append(val_mae)
        test_mae_list.append(test_mae)

        if val_atom_str:
            logger.info(
                f"Epoch {epoch} | train: {train_dict} | "
                f"val_primary={val_mae:.6f} val_overall={val_overall:.6f} | "
                f"test_primary={test_mae:.6f} test_overall={test_overall:.6f} | "
                f"time={time.time()-start_time:.1f}s\n"
                f"  val  per-atom: {val_atom_str}\n"
                f"  test per-atom: {test_atom_str}"
            )
        else:
            logger.info(
                f"Epoch {epoch} | train: {train_dict} | "
                f"val_primary={val_mae:.6f} val_overall={val_overall:.6f} | "
                f"test_primary={test_mae:.6f} test_overall={test_overall:.6f} | "
                f"time={time.time()-start_time:.1f}s"
            )

        if val_mae < best_val:
            # ---- 新增：打印更新提示 ----
            prev_best = best_val
            atom_label = sigma_eval_atom if args.task == "sigma_iso" else "primary"
            if prev_best < 1e17:
                logger.info(
                    f">>> [{atom_label} MAE updated] "
                    f"val {atom_label} MAE: {prev_best:.6f} --> {val_mae:.6f} "
                    f"(improved by {prev_best - val_mae:.6f}) at epoch {epoch}"
                )
            else:
                logger.info(
                    f">>> [{atom_label} MAE updated] "
                    f"val {atom_label} MAE: {val_mae:.6f} (first update) at epoch {epoch}"
                )
            # ---- 新增结束 ----

            best_val = val_mae
            best_test = test_mae
            best_epoch = epoch
            best_test_atom_str = test_atom_str

            save_path = os.path.join(args.output_model_dir, "model_best.pth")
            torch.save({
                "model": model.state_dict(),
                "head": head.state_dict(),
                "alignMapper": alignMapper.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "best_val": best_val,
                "best_test": best_test,
                "best_epoch": best_epoch,
                "train_mae_list": train_mae_list,
                "val_mae_list": val_mae_list,
                "test_mae_list": test_mae_list,
                "task": args.task,
                "sigma_eval_atom": sigma_eval_atom,
                "test_atom_str": test_atom_str,
                "val_atom_str": val_atom_str,
            }, save_path)

            if test_atom_str:
                logger.info(
                    f"*** Best model saved at epoch {epoch} | "
                    f"val={best_val:.6f} | test={best_test:.6f}\n"
                    f"  best test per-atom: {test_atom_str}"
                )
            else:
                logger.info(
                    f"*** Best model saved at epoch {epoch} | "
                    f"val={best_val:.6f} | test={best_test:.6f}"
                )

        # 每epoch保存last（用于中断恢复）
        last_path = os.path.join(args.output_model_dir, "model_last.pth")
        torch.save({
            "model": model.state_dict(),
            "head": head.state_dict(),
            "alignMapper": alignMapper.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "best_val": best_val,
            "best_test": best_test,
            "best_epoch": best_epoch,
            "train_mae_list": train_mae_list,
            "val_mae_list": val_mae_list,
            "test_mae_list": test_mae_list,
            "task": args.task,
        }, last_path)

    # ===================== 训练结束 =====================
    if best_test_atom_str:
        logger.info(
            f"Training done.\n"
            f"  Best epoch = {best_epoch}\n"
            f"  Best val MAE (primary) = {best_val:.6f}\n"
            f"  Best test MAE (primary) = {best_test:.6f}\n"
            f"  Best test per-atom: {best_test_atom_str}"
        )
    else:
        logger.info(
            f"Training done.\n"
            f"  Best epoch = {best_epoch}\n"
            f"  Best val MAE (primary) = {best_val:.6f}\n"
            f"  Best test MAE (primary) = {best_test:.6f}"
        )


if __name__ == "__main__":
    main()