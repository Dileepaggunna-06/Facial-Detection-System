"""Dataset with on-the-fly augmentation (mirror + ±10° rotation) and mean-image subtraction."""
import cv2
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from torch.utils.data import Dataset

from common import smooth, rotate, to_model_input


def load_split(root, split):
    df = pd.read_csv(Path(root) / f"{split}.csv")
    df["path"] = [str(Path(root) / p) for p in df.path]
    return df


class EmotionDataset(Dataset):
    def __init__(self, df, model_name, mean_img=None, std=None, train=False):
        self.model_name, self.train = model_name, train
        self.mean_img, self.std = mean_img, std
        # blurred uint8 faces kept in RAM (~190 MB for 3k images)
        self.imgs = [smooth(cv2.imread(p, cv2.IMREAD_GRAYSCALE)) for p in df.path]
        self.labels = df.label.values.astype(np.int64)

    def compute_stats(self):
        stack = np.stack(self.imgs).astype(np.float32) / 255.0
        self.mean_img = stack.mean(0)                       # the "mean image"
        self.std = float((stack - self.mean_img).std())     # one global scale
        return self.mean_img, self.std

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        face = self.imgs[i].astype(np.float32) / 255.0
        if self.train:
            if np.random.rand() < 0.5:
                face = face[:, ::-1]                          # mirror across Y axis
            face = rotate(np.ascontiguousarray(face), float(np.random.choice([-10, 0, 10])))
        x = to_model_input(face, self.mean_img, self.std, self.model_name,
                           random_crop=self.train)
        return x, int(self.labels[i])
