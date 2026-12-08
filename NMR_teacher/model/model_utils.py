"""
模型工具函数
"""
import os
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter


def save_checkpoint(model_dict, optimizer_dict, lr_scheduler_dict,
                    desc, epoch, save_path, name_pre, name_post='_best', logger=None):
    log = print if logger is None else logger.info
    state = {'epoch': epoch, 'desc': desc}

    if model_dict is not None:
        for key in model_dict.keys():
            state[key] = {k: v.cpu() for k, v in model_dict[key].state_dict().items()}

    if optimizer_dict is not None:
        for key in optimizer_dict.keys():
            state[key] = optimizer_dict[key].state_dict()

    if lr_scheduler_dict is not None:
        for key in lr_scheduler_dict.keys():
            state[key] = lr_scheduler_dict[key].state_dict()

    os.makedirs(save_path, exist_ok=True)
    filename = '{}/{}{}.pth'.format(save_path, name_pre, name_post)
    torch.save(state, filename)
    log('model saved: {}'.format(filename))


def load_checkpoint(pretrained_pth, graph_teacher, NMRPredictor,
                    optimizer=None, lr_scheduler=None, logger=None):
    log = logger.info if logger is not None else print
    flag = False
    resume_desc = None

    if os.path.isfile(pretrained_pth):
        ckpt = torch.load(pretrained_pth, map_location='cpu', weights_only=False)
        resume_desc = ckpt.get("desc", {})

        model_list = [
            ("graph_teacher", graph_teacher),
            ("NMRPredictor", NMRPredictor),
        ]
        if optimizer is not None:
            model_list.append(("optimizer", optimizer))
        if lr_scheduler is not None:
            model_list.append(("lr_scheduler", lr_scheduler))

        for model_key, model in model_list:
            if model_key not in ckpt:
                log(f"[resume] '{model_key}' not in checkpoint, skip.")
                continue
            try:
                model.load_state_dict(ckpt[model_key])
            except Exception:
                ckp_keys = list(ckpt[model_key])
                cur_keys = list(model.state_dict())
                model_sd = model.state_dict()
                for ckp_key, cur_key in zip(ckp_keys, cur_keys):
                    model_sd[cur_key] = ckpt[model_key][ckp_key]
                model.load_state_dict(model_sd)
            log(f"[resume] {model_key} loaded.")
        flag = True
    else:
        log(f"No checkpoint at '{pretrained_pth}'")

    return flag, resume_desc


def write_result_dict_to_tb(tb_writer: SummaryWriter, result_dict: dict,
                            optimizer_dict: dict, show_epoch=True):
    loop = result_dict["epoch"] if show_epoch else result_dict.get("step", 0)
    for key in result_dict.keys():
        if key in ("epoch", "step"):
            continue
        tb_writer.add_scalar(key, result_dict[key], loop)
    for key in optimizer_dict.keys():
        optimizer = optimizer_dict[key]
        tb_writer.add_scalar(key, optimizer.param_groups[0]["lr"], loop)