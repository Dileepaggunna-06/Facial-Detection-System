"""
Real-time webcam demo (paper Sec. 3.2.4) - runs fully LOCAL, no AWS / sockets needed.
Per frame: grayscale -> face detect -> 250x250 -> blur -> 6 augmented copies (mirror, ±10° rotation)
-> CNN -> majority vote (tie-break: highest summed class score).
Keys: q = quit
"""
import argparse
from collections import Counter

import cv2
import numpy as np
import torch

from common import CLASSES, get_device, detect_face, crop_face, smooth, rotate, to_model_input
from model import build_model


def tta_variants(face01):
    out = []
    for flip in (False, True):
        base = face01[:, ::-1] if flip else face01
        base = np.ascontiguousarray(base)
        for ang in (0, 10, -10):
            out.append(rotate(base, ang) if ang else base)
    return out                                              # 6 images


@torch.no_grad()
def predict(model, face_u8, ck, device):
    face01 = smooth(face_u8).astype(np.float32) / 255.0
    xs = torch.stack([to_model_input(v, ck["mean_img"].numpy(), ck["std"], ck["model_name"])
                      for v in tta_variants(face01)]).to(device)
    probs = torch.softmax(model(xs), 1).cpu().numpy()       # [6, 7]
    votes = Counter(probs.argmax(1).tolist())
    top = max(votes.values())
    tied = [c for c, v in votes.items() if v == top]
    label = tied[0] if len(tied) == 1 else max(tied, key=lambda c: probs[:, c].sum())
    return label, probs.mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/alexnet/best.pt")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--image", help="predict a single image instead of using the webcam")
    a = ap.parse_args()

    device = get_device()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    model = build_model(ck["model_name"], len(CLASSES), pretrained=False)
    model.load_state_dict(ck["state_dict"]); model.to(device).eval()

    if a.image:
        gray = cv2.imread(a.image, cv2.IMREAD_GRAYSCALE)
        box = detect_face(gray)
        assert box is not None, "no face found"
        label, p = predict(model, crop_face(gray, box), ck, device)
        print(CLASSES[label], dict(zip(CLASSES, np.round(p, 3))))
        return

    cap = cv2.VideoCapture(a.cam)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        box = detect_face(gray, fast=True)
        if box is not None:
            x, y, w, h = box
            label, p = predict(model, crop_face(gray, box), ck, device)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"{CLASSES[label]} {p[label]:.2f}", (x, max(20, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            for i, c in enumerate(CLASSES):                 # small probability bars
                cv2.rectangle(frame, (10, 20 + 22 * i), (10 + int(150 * p[i]), 34 + 22 * i), (255, 200, 0), -1)
                cv2.putText(frame, c, (170, 33 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow("Emotion AI", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
