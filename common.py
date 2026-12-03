"""Shared helpers: classes, face detection, preprocessing (paper Sec. 3.2.2)."""
import cv2
import numpy as np
import torch

# Paper's 7 classes (contempt dropped, neutral = class 0)
CLASSES = ["neutral", "anger", "disgust", "fear", "happy", "sad", "surprise"]
FACE_SIZE = 250          # stored face size (paper: 250x250)
CROP = 227               # AlexNet input crop
INPUT_SIZE = {"alexnet": 227, "lenet": 96}

_cascade = None


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _get_cascade():
    global _cascade
    if _cascade is None:
        _cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return _cascade


# detection parameter sets: strict -> lenient (paper: "ran it again using different parameters")
_PARAM_SETS = [(1.1, 5, 30), (1.05, 3, 20), (1.03, 2, 15), (1.2, 1, 10)]


def detect_face(gray, fast=False):
    """Return best (x, y, w, h) or None. Picks the box that is largest and/or most central."""
    h, w = gray.shape
    cascade = _get_cascade()
    boxes = []
    for scale, nbrs, min_sz in (_PARAM_SETS[:1] if fast else _PARAM_SETS):
        boxes = cascade.detectMultiScale(gray, scaleFactor=scale,
                                         minNeighbors=nbrs, minSize=(min_sz, min_sz))
        if len(boxes):
            break
    if len(boxes) == 0:
        return None
    cx, cy = w / 2, h / 2

    def score(b):
        x, y, bw, bh = b
        dist = np.hypot(x + bw / 2 - cx, y + bh / 2 - cy)
        return (bw * bh) / (1 + dist / (0.25 * max(w, h)))

    return tuple(max(boxes, key=score))


def crop_face(gray, box):
    x, y, w, h = box
    return cv2.resize(gray[y:y + h, x:x + w], (FACE_SIZE, FACE_SIZE),
                      interpolation=cv2.INTER_AREA)


def extract_face(gray, fast=False, full_fallback=False):
    """grayscale image -> 250x250 uint8 face crop (or None)."""
    box = detect_face(gray, fast=fast)
    if box is None:
        if full_fallback:   # e.g. JAFFE is already tightly cropped
            return cv2.resize(gray, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_AREA)
        return None
    return crop_face(gray, box)


def smooth(face_u8):
    """5x5 Gaussian filter (paper)."""
    return cv2.GaussianBlur(face_u8, (5, 5), 0)


def rotate(img, angle):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)


def to_model_input(face01, mean_img, std, model_name, random_crop=False):
    """
    face01: 250x250 float32 in [0,1] (already blurred, maybe augmented)
    -> (x - mean_image) / std -> crop 227 -> (resize for LeNet) -> tensor [1,S,S]
    """
    x = (face01 - mean_img) / std
    margin = FACE_SIZE - CROP
    if random_crop:
        top, left = np.random.randint(0, margin + 1, size=2)
    else:
        top = left = margin // 2
    x = x[top:top + CROP, left:left + CROP]
    s = INPUT_SIZE[model_name]
    if s != CROP:
        x = cv2.resize(x, (s, s), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0).float()
