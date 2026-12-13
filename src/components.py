import math, torch, torch.nn as nn, torch.nn.functional as F

# ---------- Activations ----------
class Swish(nn.Module):
    """y = x * sigmoid(beta * x); beta = exp(log_beta) when learnable."""
    def __init__(self, learnable_beta=False, beta=1.0):
        super().__init__()
        lb = torch.tensor(math.log(beta))
        if learnable_beta: self.log_beta = nn.Parameter(lb)
        else: self.register_buffer("log_beta", lb)
    def forward(self, x):
        return x * torch.sigmoid(self.log_beta.exp().to(x.dtype) * x)

class HardSwishFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x * torch.clamp(x + 3, 0, 6) / 6
    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        d = torch.where(x < -3, torch.zeros_like(x),
            torch.where(x > 3, torch.ones_like(x), (2 * x + 3) / 6))
        return g * d

class HardSwish(nn.Module):
    def forward(self, x): return HardSwishFn.apply(x)

# ---------- Layers ----------
class ResidualConv(nn.Module):
    """x + alpha * Dropout(BN(Act(Conv(x)))), alpha = exp(log_alpha), channel-preserving."""
    def __init__(self, ch, act=None, p_drop=0.1, alpha_init=0.1, k=3):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, k, padding=k // 2, bias=False)
        self.act = act if act is not None else nn.ReLU()
        self.bn = nn.BatchNorm2d(ch)
        self.drop = nn.Dropout(p_drop)
        self.log_alpha = nn.Parameter(torch.tensor(math.log(alpha_init)))
        nn.init.kaiming_normal_(self.conv.weight, nonlinearity="relu")
    def forward(self, x):
        y = self.drop(self.bn(self.act(self.conv(x))))
        return x + self.log_alpha.exp().to(y.dtype) * y

class SqueezeExcite2d(nn.Module):
    def __init__(self, C, r=16):
        super().__init__()
        h = max(C // r, 4)
        self.fc1, self.fc2 = nn.Conv2d(C, h, 1), nn.Conv2d(h, C, 1)
    def forward(self, x):
        s = x.mean((2, 3), keepdim=True)
        return x * torch.sigmoid(self.fc2(F.relu(self.fc1(s))))

# ---------- Losses ----------
class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, eps=0.1):
        super().__init__()
        assert 0 <= eps <= 0.2
        self.eps = eps
    def forward(self, logits, target):
        logp = F.log_softmax(logits.float(), dim=-1)
        nll = -logp.gather(1, target[:, None]).squeeze(1)
        smooth = -logp.mean(dim=-1)
        return ((1 - self.eps) * nll + self.eps * smooth).mean()

class FocalLossMulticlass(nn.Module):
    """One-vs-rest sigmoid focal loss on logits (stable via BCE-with-logits).
    alpha: None or float in (0,1) weighting positives vs negatives."""
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma
    def forward(self, logits, target):
        logits = logits.float()
        t = F.one_hot(target, logits.size(1)).to(logits.dtype)
        bce = F.binary_cross_entropy_with_logits(logits, t, reduction="none")
        p = torch.sigmoid(logits)
        pt = p * t + (1 - p) * (1 - t)
        loss = (1 - pt) ** self.gamma * bce
        if self.alpha is not None:
            loss = (self.alpha * t + (1 - self.alpha) * (1 - t)) * loss
        return loss.sum(dim=1).mean()

# ---------- Metrics ----------
class MacroF1Meter:
    def __init__(self, C=6):
        self.C = C; self.reset()
    def reset(self):
        self.cm = torch.zeros(self.C, self.C, dtype=torch.long)  # rows=true, cols=pred
    @torch.no_grad()
    def update(self, logits, target):
        idx = (target * self.C + logits.argmax(1)).cpu()
        self.cm += torch.bincount(idx, minlength=self.C ** 2).view(self.C, self.C)
    def compute(self):
        cm = self.cm.double(); tp = cm.diag()
        fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
        return (2 * tp / (2 * tp + fp + fn).clamp(min=1)).mean().item()

class TopKAccuracy:
    def __init__(self, ks=(1, 5)):
        self.ks = ks; self.reset()
    def reset(self):
        self.correct = {k: 0 for k in self.ks}; self.n = 0
    @torch.no_grad()
    def update(self, logits, target):
        top = logits.topk(max(self.ks), dim=1).indices
        hit = top == target[:, None]
        for k in self.ks: self.correct[k] += hit[:, :k].any(1).sum().item()
        self.n += target.size(0)
    def compute(self):
        return {k: self.correct[k] / max(self.n, 1) for k in self.ks}
