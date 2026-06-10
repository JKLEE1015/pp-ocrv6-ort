"""
DB++ post-processing — threshold → contour → unclip → score filter.
Pure NumPy/OpenCV, no PaddlePaddle dependency.
"""
import cv2
import numpy as np
from typing import List


def postprocess_det(
    prob_map: np.ndarray,
    src_h: int,
    src_w: int,
    scale: float,
    thresh: float = 0.3,
    box_thresh: float = 0.6,
    max_candidates: int = 1000,
    unclip_ratio: float = 1.6,
) -> List[np.ndarray]:
    """
    Returns list of (4, 2) int32 boxes in original image coordinates.

    Args:
        prob_map:      (1, 1, H, W) float32 sigmoid output from DB++ detector.
        src_h/src_w:   original image dimensions (before resize).
        scale:         resize scale stored in DetInput.scale.
        thresh:        binary segmentation threshold.
        box_thresh:    minimum mean probability inside a box.
        max_candidates: cap on number of contours processed.
        unclip_ratio:  Vatti polygon expansion factor.
    """
    seg = (prob_map[0, 0] > thresh).astype(np.uint8) * 255
    contours, _ = cv2.findContours(seg, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for cnt in contours[:max_candidates]:
        if cnt.shape[0] < 4:
            continue
        rect = cv2.minAreaRect(cnt)
        box  = cv2.boxPoints(rect).astype(np.float32)

        if _box_score(prob_map[0, 0], box) < box_thresh:
            continue

        box = _unclip(box, unclip_ratio)
        box = np.clip(box, 0, [seg.shape[1] - 1, seg.shape[0] - 1])
        box = (box * scale).astype(np.int32)
        box[:, 0] = np.clip(box[:, 0], 0, src_w - 1)
        box[:, 1] = np.clip(box[:, 1], 0, src_h - 1)
        boxes.append(box)

    return boxes


def _box_score(prob: np.ndarray, box: np.ndarray) -> float:
    h, w = prob.shape
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [box.astype(np.int32)], 1)
    return float(prob[mask == 1].mean()) if mask.sum() > 0 else 0.0


def _unclip(box: np.ndarray, ratio: float) -> np.ndarray:
    """Expand quadrilateral by `ratio` using polygon normal offsetting."""
    area   = cv2.contourArea(box)
    length = cv2.arcLength(box, True)
    if length == 0:
        return box
    distance = area * ratio / length
    n = len(box)
    expanded = []
    for i in range(n):
        p0 = box[(i - 1) % n]
        p1 = box[i]
        p2 = box[(i + 1) % n]
        v1 = p1 - p0; v1 = v1 / (np.linalg.norm(v1) + 1e-9)
        v2 = p2 - p1; v2 = v2 / (np.linalg.norm(v2) + 1e-9)
        normal = v1 + v2
        normal = normal / (np.linalg.norm(normal) + 1e-9)
        expanded.append(p1 + normal * distance)
    return np.array(expanded, dtype=np.float32)
