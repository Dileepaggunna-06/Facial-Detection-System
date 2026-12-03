# Emotion AI – Real-Time Emotion Detection using CNN (PyTorch re-implementation)

Re-implements Gilligan & Akis: CK+ + JAFFE + custom faces -> face crop (250x250) -> Gaussian blur ->
mean-image subtraction -> mirror/±10° augmentation -> LeNet / AlexNet -> real-time webcam demo.

## Setup
    pip install -r requirements.txt

## 1. Data
- CK+  : request from http://www.jhuapl.edu/ (folders `cohn-kanade-images/` and `Emotion/`)
- JAFFE: https://zenodo.org/records/3451524 (the .tiff files)
- Custom: `python capture_custom.py --person alice` (aim for ~20 per class), saved as data/custom/<class>/<person>_<id>.jpg

## 2. Pipeline
    python prepare_data.py --ckplus data/CK+ --jaffe data/jaffe --custom data/custom --out data/processed
    python train.py --model lenet   --epochs 30
    python train.py --model alexnet --epochs 30            # add --paper_mode to train only conv1 + fc8
    python evaluate.py --ckpt runs/alexnet/best.pt
    python realtime.py --ckpt runs/alexnet/best.pt         # webcam, press q to quit
    python realtime.py --ckpt runs/alexnet/best.pt --image face.jpg

Any dataset argument can be omitted (e.g. CK+ only first, then add JAFFE, then custom, to reproduce the paper's ablation).
