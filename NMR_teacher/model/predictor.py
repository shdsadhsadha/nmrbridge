"""
NMR Predictor
Linear -> Softplus -> Linear
"""
import torch.nn as nn
from collections import OrderedDict


def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        m.weight.data.normal_(0.0, 0.02)
        if m.bias is not None:
            m.bias.data.fill_(0)
    elif classname.find('BatchNorm') != -1:
        m.weight.data.normal_(1.0, 0.02)
        m.bias.data.fill_(0)


class NMRPredictor(nn.Module):

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.network = nn.Sequential(OrderedDict([
            ("linear1", nn.Linear(in_features, in_features // 2)),
            ("Softplus", nn.Softplus()),
            ("linear2", nn.Linear(in_features // 2, out_features)),
        ]))
        self.apply(weights_init)

    def forward(self, x):
        return self.network(x)