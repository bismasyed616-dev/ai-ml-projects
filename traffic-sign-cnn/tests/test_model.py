import torch
from src.model import SignNet, augment


def test_forward_shape():
    assert SignNet()(torch.zeros(4, 3, 32, 32)).shape == (4, 43)


def test_augment_preserves_shape_and_range():
    x = torch.rand(8, 3, 32, 32) * 2 - 1
    y = augment(x)
    assert y.shape == x.shape and y.min() >= -1 and y.max() <= 1


def test_one_step_reduces_loss():
    torch.manual_seed(0)
    m, x, t = SignNet(), torch.randn(32, 3, 32, 32), torch.randint(0, 43, (32,))
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    f = torch.nn.CrossEntropyLoss()
    first = f(m(x), t).item()
    for _ in range(10):
        opt.zero_grad(); f(m(x), t).backward(); opt.step()
    assert f(m(x), t).item() < first


def test_group_split_has_no_group_leakage():
    import numpy as np
    from src.data import group_split
    groups = np.repeat(np.arange(50), 30)  # 50 tracks x 30 frames
    tr, va = group_split(groups, 0.2)
    assert not set(groups[tr]) & set(groups[va])
    assert len(set(groups[va])) == 10
