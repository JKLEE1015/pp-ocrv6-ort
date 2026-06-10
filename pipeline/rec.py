"""
SVTR-L recognizer pre-processing and CTC decoder.
Pure NumPy — no PaddlePaddle.
"""
import numpy as np
import cv2
from typing import Tuple


def preprocess_rec(
    crop: np.ndarray,
    img_h: int = 48,
    max_w: int = 320,
) -> np.ndarray:
    """Resize-pad crop to (1, 3, img_h, max_w) float32."""
    h, w = crop.shape[:2]
    nw   = min(int(img_h * (w / h)), max_w)
    resized = cv2.resize(crop, (nw, img_h))
    padded  = np.pad(resized, ((0, 0), (0, max_w - nw), (0, 0)),
                     constant_values=0)
    rgb  = padded[:, :, ::-1].astype(np.float32) / 255.0
    norm = (rgb - 0.5) / 0.5
    return norm.transpose(2, 0, 1)[np.newaxis]   # (1, 3, 48, 320)


class CTCDecoder:
    """Greedy CTC decoder backed by a plain text character dictionary."""

    def __init__(self, dict_path: str, blank_id: int = 0):
        with open(dict_path, encoding="utf-8") as f:
            chars = [c.strip() for c in f.readlines()]
        self.chars = ["blank"] + chars   # index 0 = CTC blank
        self.blank = blank_id

    def decode(self, logits: np.ndarray, conf_thresh: float = 0.0) -> Tuple[str, float]:
        """
        Args:
            logits: (1, T, num_classes) or (T, num_classes)
        Returns:
            (text, mean_confidence)
        """
        if logits.ndim == 3:
            logits = logits[0]
        probs  = _softmax(logits)
        ids    = np.argmax(probs, axis=1)
        scores = probs[np.arange(len(ids)), ids]

        text, conf_list = [], []
        prev = self.blank
        for idx, s in zip(ids, scores):
            if idx != self.blank and idx != prev:
                if 0 < idx < len(self.chars):
                    text.append(self.chars[idx])
                    conf_list.append(float(s))
            prev = idx

        mean_conf = float(np.mean(conf_list)) if conf_list else 0.0
        return "".join(text), mean_conf


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)
