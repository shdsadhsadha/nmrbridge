"""
训练/评估函数
配合 MolecularGraphEncoder + PyG Batch
"""
import sys
import torch
from tqdm import tqdm


def train_one_epoch(graph_teacher, NMRPredictor,
                    optimizer, data_loader, criterionReg,
                    device, epoch, lr_scheduler=None,
                    tb_writer=None, args=None, logger=None, **kwargs):
    criterionReg, criterionReg_none = criterionReg

    graph_teacher.train()
    NMRPredictor.train()

    accu_loss = 0
    n = 0
    optimizer.zero_grad()

    data_loader_iter = tqdm(data_loader, total=len(data_loader))

    for step, batch in enumerate(data_loader_iter):
        mol_batch = batch['mol_batch'].to(device)
        nmr_feat = batch['nmr_feat'].to(device)

        B = nmr_feat.shape[0]
        if B <= 1:
            continue

        graph_feat = graph_teacher(mol_batch)
        pred_nmr_feat = NMRPredictor(graph_feat)

        loss = criterionReg(pred_nmr_feat, nmr_feat)

        loss.backward()

        if step % getattr(args, 'n_batch_step_optim', 1) == 0:
            optimizer.step()
            optimizer.zero_grad()

        accu_loss += loss.item()
        n += 1

        data_loader_iter.desc = (
            f"[train epoch {epoch}] loss: {accu_loss / max(n, 1):.4f}"
        )

        if not torch.isfinite(loss):
            print('WARNING: non-finite loss', loss)
            sys.exit(1)

    if lr_scheduler is not None:
        lr_scheduler.step()

    return {
        "step": n + len(data_loader) * epoch,
        "epoch": epoch + 1,
        "total_loss": accu_loss / max(n, 1),
        "NMR_loss": accu_loss / max(n, 1),
    }


@torch.no_grad()
def evaluate(graph_teacher, NMRPredictor,
             data_loader, criterionReg, device, epoch,
             args=None, logger=None, **kwargs):
    criterionReg, criterionReg_none = criterionReg

    graph_teacher.eval()
    NMRPredictor.eval()

    accu_loss = 0
    n = 0

    data_loader_iter = tqdm(data_loader, total=len(data_loader))

    for step, batch in enumerate(data_loader_iter):
        mol_batch = batch['mol_batch'].to(device)
        nmr_feat = batch['nmr_feat'].to(device)

        B = nmr_feat.shape[0]
        if B <= 1:
            continue

        graph_feat = graph_teacher(mol_batch)
        pred_nmr_feat = NMRPredictor(graph_feat)

        loss = criterionReg(pred_nmr_feat, nmr_feat)

        accu_loss += loss.item()
        n += 1

        data_loader_iter.desc = (
            f"[eval epoch {epoch}] loss: {accu_loss / max(n, 1):.4f}"
        )

    return {
        "epoch": epoch,
        "total_loss": accu_loss / max(n, 1),
        "NMR_loss": accu_loss / max(n, 1),
    }