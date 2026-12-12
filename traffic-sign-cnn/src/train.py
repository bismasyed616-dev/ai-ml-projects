"""Train SignNet with and without augmentation (ablation). Run: python -m src.train [--epochs 12]"""
import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from .data import group_split, load_arrays, to_tensor
from .model import SignNet, augment

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"


@torch.no_grad()
def predict(model, x, bs=1024):
    model.eval()
    return torch.cat([model(x[i:i + bs]).argmax(1) for i in range(0, len(x), bs)])


def run(name, use_aug, xtr, ytr, xte, yte, epochs, seed=0):
    torch.manual_seed(seed)
    model = SignNet()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = epochs * ((len(xtr) + 127) // 128)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4e-3, total_steps=steps)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
    hist = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr))
        t0, tot = time.time(), 0.0
        for i in range(0, len(xtr), 128):
            idx = perm[i:i + 128]
            xb, yb = xtr[idx], ytr[idx]
            if use_aug:
                xb = augment(xb)
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        acc = (predict(model, xte) == yte).float().mean().item()
        hist.append({"epoch": ep + 1, "train_loss": tot / len(xtr), "test_acc": acc})
        print(f"[{name}] epoch {ep + 1}/{epochs} loss {tot / len(xtr):.4f} test_acc {acc:.4f} ({time.time() - t0:.0f}s)", flush=True)
    return model, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    args = ap.parse_args()
    REPORTS.mkdir(exist_ok=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    xtr_np, ytr_np, xte_np, yte_np, groups = load_arrays()
    # Validation split is by TRACK (physical sign), not by image: consecutive frames of one sign are near-duplicates,
    # so a random image split leaks and reports ~100% (we saw this). The official test set is used once per run.
    tr_idx, va_idx = group_split(groups, 0.15)
    xtr, ytr = to_tensor(xtr_np[tr_idx]), torch.from_numpy(ytr_np[tr_idx])
    xva, yva = to_tensor(xtr_np[va_idx]), torch.from_numpy(ytr_np[va_idx])
    xte, yte = to_tensor(xte_np), torch.from_numpy(yte_np)
    print("train", xtr.shape, "val", xva.shape, "test", xte.shape)

    results, models = {}, {}
    for name, aug in (("no_augmentation", False), ("with_augmentation", True)):
        model, hist = run(name, aug, xtr, ytr, xva, yva, args.epochs)
        pred = predict(model, xte)
        results[name] = {"val_acc": hist[-1]["test_acc"], "test_acc": float((pred == yte).float().mean()),
                         "history": hist}
        models[name] = (model, pred)
        print(name, "test acc", results[name]["test_acc"], flush=True)

    best = max(results, key=lambda k: results[k]["val_acc"])
    model, pred = models[best]
    n_classes = 43
    cm = torch.zeros(n_classes, n_classes, dtype=torch.long)
    for t, p in zip(yte, pred):
        cm[t, p] += 1
    per_class = (cm.diag().float() / cm.sum(1).clamp(min=1)).tolist()
    worst = sorted(range(n_classes), key=lambda c: per_class[c])[:5]
    confusions = []
    off = cm.clone(); off.fill_diagonal_(0)
    for flat in torch.topk(off.flatten(), 5).indices.tolist():
        confusions.append({"true": flat // n_classes, "predicted": flat % n_classes,
                           "count": int(off[flat // n_classes, flat % n_classes])})
    summary = {"selected_by_val": best,
               "test_acc": {k: v["test_acc"] for k, v in results.items()},
               "val_acc": {k: v["val_acc"] for k, v in results.items()},
               "parameters": sum(p.numel() for p in model.parameters()), "epochs": args.epochs,
               "worst_classes": [{"class": c, "recall": per_class[c], "n_test": int(cm[c].sum())} for c in worst],
               "top_confusions": confusions}
    (REPORTS / "metrics.json").write_text(json.dumps({**summary, "runs": results}, indent=2))
    torch.save(model.state_dict(), ROOT / "signnet.pt")

    plt.figure(figsize=(6, 4))
    for k, v in results.items():
        plt.plot([h["epoch"] for h in v["history"]], [h["test_acc"] for h in v["history"]], label=k)
    plt.xlabel("epoch"); plt.ylabel("validation accuracy"); plt.ylim(0.8, 1.0); plt.legend(); plt.grid(alpha=.3)
    plt.title("Effect of augmentation (held-out validation split)"); plt.tight_layout()
    plt.savefig(REPORTS / "ablation.png", dpi=130)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
