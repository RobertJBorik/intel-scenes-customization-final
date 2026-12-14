import torch.nn as nn
from src.components import Swish, HardSwish, ResidualConv, SqueezeExcite2d

ACTS = {
    "relu": lambda: nn.ReLU(inplace=True),
    "swish": lambda: Swish(learnable_beta=False),
    "swish_lb": lambda: Swish(learnable_beta=True),
    "hardswish": lambda: HardSwish(),
}

class ScenesCNN(nn.Module):
    """Stages of: Conv-BN-Act, then either a second Conv-BN-Act (plain)
    or ResidualConv+SE (res_se=True), then MaxPool. The second block has about the same
    parameter count either way, which keeps the layer ablation fair."""
    def __init__(self, act="relu", widths=(32, 64, 128, 256), res_se=False, num_classes=6):
        super().__init__()
        make = ACTS[act]
        layers, c_in = [], 3
        for i, w in enumerate(widths):
            layers += [nn.Conv2d(c_in, w, 3, stride=2 if i == 0 else 1, padding=1, bias=False),
                       nn.BatchNorm2d(w), make()]
            if res_se:
                layers += [ResidualConv(w, act=make()), SqueezeExcite2d(w)]
            else:
                layers += [nn.Conv2d(w, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), make()]
            layers += [nn.MaxPool2d(2)]
            c_in = w
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(c_in, num_classes)
    def forward(self, x):
        return self.head(self.pool(self.features(x)).flatten(1))

def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
