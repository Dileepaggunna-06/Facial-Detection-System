"""Test-set metrics: accuracy, per-class precision/recall, confusion matrix."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from common import CLASSES, get_device
from dataset import EmotionDataset, load_split
from model import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--ckpt", default="runs/alexnet/best.pt")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()

    device = get_device()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    model = build_model(ck["model_name"], len(CLASSES), pretrained=False)
    model.load_state_dict(ck["state_dict"]); model.to(device).eval()

    ds = EmotionDataset(load_split(a.data, a.split), ck["model_name"],
                        ck["mean_img"].numpy(), ck["std"], train=False)
    preds, ys = [], []
    with torch.no_grad():
        for x, y in DataLoader(ds, 64):
            preds += model(x.to(device)).argmax(1).cpu().tolist()
            ys += y.tolist()

    labels = list(range(len(CLASSES)))
    cm = confusion_matrix(ys, preds, labels=labels)
    print("Confusion matrix (rows = true, cols = predicted)\n", cm)
    print(classification_report(ys, preds, labels=labels, target_names=CLASSES, digits=3, zero_division=0))
    print(f"{a.split} accuracy: {(np.array(ys) == np.array(preds)).mean():.4f}")

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(labels); ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_yticks(labels); ax.set_yticklabels(CLASSES)
    for i in labels:
        for j in labels:
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); fig.tight_layout()
    out = Path(a.ckpt).parent / f"confusion_{a.split}.png"
    fig.savefig(out, dpi=150); print("saved", out)


if __name__ == "__main__":
    main()
