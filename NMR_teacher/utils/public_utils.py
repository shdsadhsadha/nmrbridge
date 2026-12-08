import os, random
import numpy as np
import torch


def fix_train_random_seed(seed=2021):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False


def setup_device(n_gpu_use):
    n_gpu = torch.cuda.device_count()
    if n_gpu_use > 0 and n_gpu == 0:
        print("Warning: No GPU available, using CPU.")
        n_gpu_use = 0
    if n_gpu_use > n_gpu:
        print(f"Warning: {n_gpu_use} GPUs requested but only {n_gpu} available.")
        n_gpu_use = n_gpu
    device = torch.device('cuda:0' if n_gpu_use > 0 else 'cpu')
    list_ids = list(range(n_gpu_use))
    return device, list_ids


def cal_torch_model_params(model, unit=""):
    total_params = sum(p.numel() for p in model.parameters())
    total_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if unit == "M":
        return {
            'total_params': "{:.3f}M".format(total_params / 1e6),
            'total_trainable_params': "{:.3f}M".format(total_trainable_params / 1e6),
        }
    return {'total_params': total_params, 'total_trainable_params': total_trainable_params}