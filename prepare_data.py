"""
Build the dataset (paper Sec. 3.2.1 + 3.2.2).

Expected inputs
  CK+     : <ckplus>/cohn-kanade-images/Sxxx/00y/*.png   and   <ckplus>/Emotion/Sxxx/00y/*_emotion.txt
  JAFFE   : <jaffe>/*.tiff            (names like KA.AN1.39.tiff)
  custom  : <custom>/<class_name>/<person>_<n>.jpg   (class_name in CLASSES)

Output: <out>/images/*.png, <out>/{train,val,test}.csv  (split BY PERSON, no leakage)
"""
import argparse
from pathlib import Path

import cv2
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from common import CLASSES, extract_face

# CK+ label file: 0 neu,1 ang,2 con,3 dis,4 fea,5 hap,6 sad,7 sur -> ours (contempt dropped)
CK2OURS = {1: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6}
JAFFE2OURS = {"NE": 0, "AN": 1, "DI": 2, "FE": 3, "HA": 4, "SA": 5, "SU": 6}


def save(face, out_dir, name):
    path = out_dir / "images" / f"{name}.png"
    cv2.imwrite(str(path), face)
    return f"images/{name}.png"


def read_gray(p):
    img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    return img


def do_ckplus(root, out_dir, rows):
    img_root, emo_root = Path(root) / "cohn-kanade-images", Path(root) / "Emotion"
    n_skip = 0
    for emo_file in sorted(emo_root.glob("*/*/*_emotion.txt")):
        code = int(float(emo_file.read_text().strip()))
        if code not in CK2OURS:       # drops contempt (2)
            continue
        subj, seq = emo_file.parent.parent.name, emo_file.parent.name
        frames = sorted((img_root / subj / seq).glob("*.png"))
        if len(frames) < 3:
            continue
        # first two frames = neutral, last THIRD of the sequence = target emotion
        picks = [(f, 0) for f in frames[:2]] + \
                [(f, CK2OURS[code]) for f in frames[-max(1, len(frames) // 3):]]
        for f, label in picks:
            face = extract_face(read_gray(f))
            if face is None:
                n_skip += 1
                continue
            rows.append(dict(path=save(face, out_dir, f"ck_{f.stem}"),
                             label=label, group=f"ck_{subj}", source="ckplus"))
    print(f"CK+ done (skipped {n_skip} frames with no face)")


def do_jaffe(root, out_dir, rows):
    for f in sorted(Path(root).glob("*.tif*")):
        parts = f.name.split(".")
        code = parts[1][:2]
        if code not in JAFFE2OURS:
            continue
        face = extract_face(read_gray(f), full_fallback=True)
        rows.append(dict(path=save(face, out_dir, f"jaffe_{f.stem}"),
                         label=JAFFE2OURS[code], group=f"jaffe_{parts[0]}", source="jaffe"))
    print("JAFFE done")


def do_custom(root, out_dir, rows):
    for cls_dir in sorted(Path(root).iterdir()):
        if not cls_dir.is_dir() or cls_dir.name not in CLASSES:
            continue
        label = CLASSES.index(cls_dir.name)
        for f in sorted(cls_dir.glob("*")):
            img = read_gray(f)
            if img is None:
                continue
            face = extract_face(img)
            if face is None:
                continue
            person = f.stem.split("_")[0]
            rows.append(dict(path=save(face, out_dir, f"custom_{cls_dir.name}_{f.stem}"),
                             label=label, group=f"custom_{person}", source="custom"))
    print("Custom done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckplus"), ap.add_argument("--jaffe"), ap.add_argument("--custom")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    rows = []
    if a.ckplus: do_ckplus(a.ckplus, out, rows)
    if a.jaffe: do_jaffe(a.jaffe, out, rows)
    if a.custom: do_custom(a.custom, out, rows)
    df = pd.DataFrame(rows)
    assert len(df), "no images processed - check paths"

    # ~70/10/20 split, grouped by person so one subject never appears in two splits
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=a.seed)
    tv_idx, test_idx = next(gss.split(df, groups=df.group))
    tv, test = df.iloc[tv_idx], df.iloc[test_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=a.seed)
    tr_idx, val_idx = next(gss2.split(tv, groups=tv.group))
    for name, part in [("train", tv.iloc[tr_idx]), ("val", tv.iloc[val_idx]), ("test", test)]:
        part.to_csv(out / f"{name}.csv", index=False)
        print(name, len(part), part.label.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
