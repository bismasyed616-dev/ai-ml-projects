import torch
from torch import nn


class SignNet(nn.Module):
    """Small VGG-style CNN (~0.8M params): 3 conv blocks + dropout classifier head."""

    def __init__(self, n_classes: int = 43):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.4), nn.Linear(128 * 4 * 4, 256), nn.ReLU(),
                                  nn.Dropout(0.4), nn.Linear(256, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def augment(x: torch.Tensor) -> torch.Tensor:
    """Random affine jitter + brightness/contrast on a batch (NCHW). No horizontal flips:
    flipping changes the meaning of many signs (e.g. turn left vs turn right)."""
    n = x.shape[0]
    angle = (torch.rand(n) - 0.5) * 2 * (15 * torch.pi / 180)
    scale = 1 + (torch.rand(n) - 0.5) * 0.2
    shift = (torch.rand(n, 2) - 0.5) * 0.2
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.stack([torch.stack([cos, -sin, shift[:, 0]], 1), torch.stack([sin, cos, shift[:, 1]], 1)], 1)
    grid = torch.nn.functional.affine_grid(theta, x.shape, align_corners=False)
    x = torch.nn.functional.grid_sample(x, grid, padding_mode="border", align_corners=False)
    contrast = 1 + (torch.rand(n, 1, 1, 1) - 0.5) * 0.6
    bright = (torch.rand(n, 1, 1, 1) - 0.5) * 0.4
    return (x * contrast + bright).clamp(-1, 1)
