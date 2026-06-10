"""
Text orientation classifier (SVTR-T, 0°/180°) pre/post processing.
Pure NumPy/OpenCV — no PaddlePaddle.
"""
import cv2
import numpy as np
from typing import Tuple


def preprocess_cls(crop: np.ndarray, h: int = 48, w: int = 192) -> np.ndarray:
    """Returns (1, 3, H, W) float32 tensor."""
    resized = cv2.resize(crop, (w, h))
    rgb     = resized[:, :, ::-1].astype(np.float32) / 255.0
    norm    = (rgb - 0.5) / 0.5
    return norm.transpose(2, 0, 1)[np.newaxis]


def postprocess_cls(logits: np.ndarray, threshold: float = 0.9) -> Tuple[int, float]:
    """
    Returns (label_idx, score).
    label_idx == 1 means 180° rotation detected; caller should cv2.ROTATE_180.
    """
    idx   = int(np.argmax(logits[0]))
    score = float(logits[0][idx])
    return idx, score
