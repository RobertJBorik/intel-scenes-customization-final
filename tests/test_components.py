import torch, torch.nn.functional as F
from src.components import *

def test_hardswish_gradcheck():
    torch.manual_seed(0)
    x = torch.randn(64, dtype=torch.double) * 2
    x = torch.where((x.abs() - 3).abs() < 0.05, x + 0.2, x)  # avoid kinks at +-3
    x.requires_grad_(True)
    assert torch.autograd.gradcheck(HardSwishFn.apply, (x,), eps=1e-6, atol=1e-4)

def test_hardswish_matches_torch():
    x = torch.linspace(-6, 6, 101)
    assert torch.allclose(HardSwish()(x), F.hardswish(x), atol=1e-6)

def test_swish_beta1_matches_silu():
    x = torch.randn(10)
    assert torch.allclose(Swish()(x), F.silu(x), atol=1e-6)

def test_layers_shapes():
    x = torch.randn(2, 32, 8, 8)
    assert ResidualConv(32)(x).shape == x.shape
    assert SqueezeExcite2d(32)(x).shape == x.shape

def test_losses():
    logits, y = torch.randn(8, 6), torch.randint(0, 6, (8,))
    assert torch.allclose(LabelSmoothingCrossEntropy(0.0)(logits, y), F.cross_entropy(logits, y), atol=1e-6)
    assert FocalLossMulticlass(gamma=2)(logits, y) > 0

def test_metrics():
    logits = torch.eye(6); y = torch.arange(6)
    f1 = MacroF1Meter(6); f1.update(logits, y)
    tk = TopKAccuracy((1, 5)); tk.update(logits, y)
    assert f1.compute() == 1.0 and tk.compute()[1] == 1.0
