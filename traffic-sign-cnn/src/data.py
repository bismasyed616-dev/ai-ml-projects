"""GTSRB (German Traffic Sign Recognition Benchmark): 43 classes, ~39k images. Downloaded via torchvision."""
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "gtsrb32.npz"
SIZE = 32


def _to_arrays(ds):
    xs, ys = [], []
    for img, label in ds:
        xs.append(np.asarray(img.convert("RGB").resize((SIZE, SIZE))))
        ys.append(label)
    return np.stack(xs), np.array(ys)


def _track_ids(ds):
    """GTSRB training files are named <track>_<frame>.ppm: each track is ~30 consecutive frames of ONE physical sign.
    Returns a unique integer per (class, track) so splits can keep whole tracks together."""
    keys = [(label, Path(p).stem.split("_")[0]) for p, label in ds._samples]
    ids = {k: i for i, k in enumerate(sorted(set(keys)))}
    return np.array([ids[k] for k in keys])


def load_arrays():
    """Returns uint8 arrays (N,32,32,3) for train/test plus train track ids. Cached after first download."""
    if not CACHE.exists() or "gtr" not in np.load(CACHE):
        CACHE.parent.mkdir(exist_ok=True)
        tr = datasets.GTSRB(ROOT / "data", split="train", download=True)
        te = datasets.GTSRB(ROOT / "data", split="test", download=True)
        xtr, ytr = _to_arrays(tr)
        xte, yte = _to_arrays(te)
        np.savez_compressed(CACHE, xtr=xtr, ytr=ytr, xte=xte, yte=yte, gtr=_track_ids(tr))
    d = np.load(CACHE)
    return d["xtr"], d["ytr"], d["xte"], d["yte"], d["gtr"]


def group_split(groups, val_fraction: float, seed: int = 0):
    """Split indices so that no group (physical sign track) appears on both sides -> no near-duplicate leakage."""
    rng = np.random.default_rng(seed)
    uniq = rng.permutation(np.unique(groups))
    val_groups = set(uniq[: int(len(uniq) * val_fraction)])
    is_val = np.array([g in val_groups for g in groups])
    return np.where(~is_val)[0], np.where(is_val)[0]


def to_tensor(x: np.ndarray) -> torch.Tensor:
    """uint8 NHWC -> float NCHW in [0,1] normalised to mean 0.5/std 0.5."""
    t = torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255.0
    return (t - 0.5) / 0.5
