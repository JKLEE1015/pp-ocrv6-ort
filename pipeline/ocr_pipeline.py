"""
End-to-end PP-OCRv6 pipeline over ONNX Runtime.
Zero PaddlePaddle dependency at inference time.
"""
from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass
from typing import List

from .sessions        import make_session
from .preprocess      import preprocess_det
from .postprocess_det import postprocess_det
from .cls             import preprocess_cls, postprocess_cls
from .rec             import preprocess_rec, CTCDecoder


@dataclass
class OCRResult:
    box:  np.ndarray   # (4, 2) int32 — corners in original image coords
    text: str
    conf: float


class PPOCRv6Pipeline:
    """
    Three-stage OCR pipeline:
      1. DB++ detector  → bounding boxes
      2. SVTR-T classifier (optional) → orientation correction
      3. SVTR-L recognizer + CTC decoder → text + confidence

    All models are loaded from ONNX files and run via ORT with
    KleidiAI-accelerated CPUExecutionProvider on aarch64.
    """

    def __init__(
        self,
        det_model: str = "onnx_models/det_int8.onnx",
        cls_model: str = "onnx_models/cls_opt.onnx",
        rec_model: str = "onnx_models/rec_int8.onnx",
        dict_path: str = "ppocr_keys_v1.txt",
        use_cls:   bool = True,
        det_limit: int  = 960,
        rec_batch: int  = 8,
    ):
        self.det_sess = make_session(det_model)
        self.cls_sess = make_session(cls_model) if use_cls else None
        self.rec_sess = make_session(rec_model)
        self.decoder  = CTCDecoder(dict_path)
        self.use_cls  = use_cls
        self.det_limit = det_limit
        self.rec_batch = rec_batch

        self._det_in  = self.det_sess.get_inputs()[0].name
        self._det_out = self.det_sess.get_outputs()[0].name
        if self.cls_sess:
            self._cls_in  = self.cls_sess.get_inputs()[0].name
            self._cls_out = self.cls_sess.get_outputs()[0].name
        self._rec_in  = self.rec_sess.get_inputs()[0].name
        self._rec_out = self.rec_sess.get_outputs()[0].name

    def __call__(self, img_path: str) -> List[OCRResult]:
        bgr = cv2.imread(img_path)
        if bgr is None:
            raise FileNotFoundError(img_path)
        return self.infer(bgr)

    def infer(self, bgr: np.ndarray) -> List[OCRResult]:
        src_h, src_w = bgr.shape[:2]

        # ── 1. Detection ───────────────────────────────────────────────
        det_input = preprocess_det(bgr, self.det_limit)
        prob_map  = self.det_sess.run(
            [self._det_out], {self._det_in: det_input.tensor}
        )[0]
        boxes = postprocess_det(prob_map, src_h, src_w, det_input.scale)
        if not boxes:
            return []

        # ── 2. Crop + optional orientation classification ──────────────
        crops = [_four_point_crop(bgr, box) for box in boxes]
        if self.use_cls:
            crops = self._classify_and_rotate(crops)

        # ── 3. Batch recognition ───────────────────────────────────────
        results: List[OCRResult] = []
        for i in range(0, len(crops), self.rec_batch):
            batch = crops[i : i + self.rec_batch]
            tensors = np.concatenate([preprocess_rec(c) for c in batch], axis=0)
            logits_batch = self.rec_sess.run(
                [self._rec_out], {self._rec_in: tensors}
            )[0]   # (B, T, C)
            for j, logits in enumerate(logits_batch):
                text, conf = self.decoder.decode(logits[np.newaxis])
                results.append(OCRResult(box=boxes[i + j], text=text, conf=conf))

        return results

    def _classify_and_rotate(self, crops: list) -> list:
        rotated = []
        for crop in crops:
            tensor = preprocess_cls(crop)
            logits = self.cls_sess.run(
                [self._cls_out], {self._cls_in: tensor}
            )[0]
            label, score = postprocess_cls(logits)
            if label == 1 and score > 0.9:
                crop = cv2.rotate(crop, cv2.ROTATE_180)
            rotated.append(crop)
        return rotated


# ── Helpers ─────────────────────────────────────────────────────────────

def _four_point_crop(img: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Perspective-correct crop from a 4-point quadrilateral box."""
    pts = box.astype(np.float32)
    w   = int(max(np.linalg.norm(pts[0] - pts[1]),
                  np.linalg.norm(pts[2] - pts[3])))
    h   = int(max(np.linalg.norm(pts[1] - pts[2]),
                  np.linalg.norm(pts[3] - pts[0])))
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    M   = cv2.getPerspectiveTransform(pts, dst)
    return cv2.warpPerspective(img, M, (w, h))
