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

import torchvision.models as tvm

class TransferNet(nn.Module):
    """Pretrained backbone with a new 6-class head. freeze=True trains only the head."""
    def __init__(self, arch="mobilenet_v3_small", freeze=True, num_classes=6):
        super().__init__()
        if arch == "mobilenet_v3_small":
            m = tvm.mobilenet_v3_small(weights=tvm.MobileNet_V3_Small_Weights.DEFAULT)
            m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
            self.head = m.classifier[3]
        elif arch == "resnet18":
            m = tvm.resnet18(weights=tvm.ResNet18_Weights.DEFAULT)
            m.fc = nn.Linear(m.fc.in_features, num_classes)
            self.head = m.fc
        else:
            raise ValueError(arch)
        self.net, self.freeze = m, freeze
        if freeze:
            for p in m.parameters(): p.requires_grad = False
            for p in self.head.parameters(): p.requires_grad = True

    def forward(self, x):
        return self.net(x)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze and mode:
            self.net.eval()  # keeps frozen BatchNorm statistics fixed
        return self

    def param_groups(self, lr_head=2e-3, lr_backbone=3e-4):
        hid = {id(p) for p in self.head.parameters()}
        groups = [{"params": list(self.head.parameters()), "lr": lr_head}]
        if not self.freeze:
            groups.append({"params": [p for p in self.parameters() if id(p) not in hid],
                           "lr": lr_backbone})
        return groups

def CustomNet(act="hardswish", **kw):
    """Custom model: Swish/HardSwish plus ResidualConv + SE blocks."""
    return ScenesCNN(act=act, res_se=True, **kw)
