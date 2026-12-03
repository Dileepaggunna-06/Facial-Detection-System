"""Train LeNet / AlexNet. Paper hyper-params: SGD, fixed lr 0.001, momentum 0.9, wd 5e-4."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from common import CLASSES, get_device
from dataset import EmotionDataset, load_split
from model import build_model


@torch.no_grad()
def evaluate(model, loader, device, criterion):
    model.eval()
    loss_sum, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss_sum += criterion(out, y).item() * len(y)
        correct += (out.argmax(1) == y).sum().item()
        n += len(y)
    return loss_sum / n, correct / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--model", choices=["lenet", "alexnet"], default="alexnet")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--paper_mode", action="store_true",
                    help="AlexNet: train only first conv + last FC (as in the paper)")
    ap.add_argument("--class_weights", action="store_true", help="counter class imbalance")
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    out = Path(a.out or f"runs/{a.model}")
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print("device:", device)

    tr_df, va_df = load_split(a.data, "train"), load_split(a.data, "val")
    train_ds = EmotionDataset(tr_df, a.model, train=True)
    mean_img, std = train_ds.compute_stats()                 # statistics from TRAIN only
    val_ds = EmotionDataset(va_df, a.model, mean_img, std, train=False)

    tl = DataLoader(train_ds, a.batch_size, shuffle=True, num_workers=a.workers)
    vl = DataLoader(val_ds, a.batch_size, shuffle=False, num_workers=a.workers)

    model = build_model(a.model, len(CLASSES), not a.no_pretrained, a.paper_mode).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=a.lr, momentum=0.9, weight_decay=5e-4)  # fixed lr

    weight = None
    if a.class_weights:
        cnt = np.bincount(train_ds.labels, minlength=len(CLASSES)).astype(np.float32)
        weight = torch.tensor(cnt.sum() / (len(CLASSES) * np.maximum(cnt, 1))).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight)

    hist = dict(train_loss=[], val_loss=[], train_acc=[], val_acc=[])
    best = 0.0
    for ep in range(1, a.epochs + 1):
        model.train()
        tot, correct, n = 0.0, 0, 0
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
        vloss, vacc = evaluate(model, vl, device, criterion)
        hist["train_loss"].append(tot / n); hist["train_acc"].append(correct / n)
        hist["val_loss"].append(vloss);     hist["val_acc"].append(vacc)
        print(f"ep {ep:3d} | train loss {tot/n:.4f} acc {correct/n:.3f} | val loss {vloss:.4f} acc {vacc:.3f}")
        if vacc >= best:
            best = vacc
            torch.save(dict(model_name=a.model, state_dict=model.state_dict(),
                            mean_img=torch.from_numpy(mean_img), std=float(std),
                            classes=CLASSES), out / "best.pt")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(hist["train_loss"], label="train"); ax[0].plot(hist["val_loss"], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(hist["train_acc"], label="train"); ax[1].plot(hist["val_acc"], label="val")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(out / "curves.png", dpi=150)
    print(f"best val acc {best:.4f}  ->  {out/'best.pt'}")


if __name__ == "__main__":
    main()
