"""Detector pre-processing — pure NumPy/OpenCV, no PaddlePaddle."""
import cv2
import numpy as np
from dataclasses import dataclass
from typing import Tuple

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class DetInput:
    tensor: np.ndarray        # (1, 3, H, W) float32
    scale:  float             # resize scale applied (src / resized)
    pad_hw: Tuple[int, int]   # (pad_h, pad_w) added after resize


def preprocess_det(bgr: np.ndarray, limit_side: int = 960) -> DetInput:
    h, w = bgr.shape[:2]
    scale = min(limit_side / max(h, w), 1.0)
    nh = int(round(h * scale / 32) * 32)
    nw = int(round(w * scale / 32) * 32)
    resized = cv2.resize(bgr, (nw, nh))

    pad_h = (32 - nh % 32) % 32
    pad_w = (32 - nw % 32) % 32
    padded = np.pad(resized, ((0, pad_h), (0, pad_w), (0, 0)),
                    mode="constant", constant_values=0)

    rgb    = padded[:, :, ::-1].astype(np.float32) / 255.0
    norm   = (rgb - MEAN) / STD
    tensor = norm.transpose(2, 0, 1)[np.newaxis]   # (1, 3, H, W)
    return DetInput(tensor.astype(np.float32), h / nh, (pad_h, pad_w))
