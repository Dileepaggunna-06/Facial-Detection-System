"""Collect your own labelled faces (paper added ~20 images per class per person).
Usage: python capture_custom.py --person alice --out data/custom
Press a digit 0-6 to save the current frame as that class (0 neutral,1 anger,2 disgust,3 fear,4 happy,5 sad,6 surprise); q quits."""
import argparse, time
from pathlib import Path
import cv2
from common import CLASSES

ap = argparse.ArgumentParser()
ap.add_argument("--person", required=True)
ap.add_argument("--out", default="data/custom")
ap.add_argument("--cam", type=int, default=0)
a = ap.parse_args()

for c in CLASSES:
    (Path(a.out) / c).mkdir(parents=True, exist_ok=True)
cap = cv2.VideoCapture(a.cam)
print({i: c for i, c in enumerate(CLASSES)})
while True:
    ok, frame = cap.read()
    if not ok:
        break
    cv2.imshow("capture (0-6 save, q quit)", frame)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        break
    if ord("0") <= k <= ord("6"):
        cls = CLASSES[k - ord("0")]
        cv2.imwrite(str(Path(a.out) / cls / f"{a.person}_{int(time.time()*1000)}.jpg"), frame)
        print("saved", cls)
cap.release(); cv2.destroyAllWindows()
