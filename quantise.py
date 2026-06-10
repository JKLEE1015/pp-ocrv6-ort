#!/usr/bin/env python3
"""
quantise.py — Static INT8 QDQ quantisation for KleidiAI i8mm dispatch.

ActivationSymmetric=True ensures ORT emits QLinearMatMul ops with signed
int8 activations, mapping directly onto ARM `smmla` / `i8mm` instructions.

Verify KleidiAI kernel selection after quantisation:
    KLEIDIAI_VERBOSE=1 python infer.py test.jpg
"""
import numpy as np
import cv2
import pathlib
from onnxruntime.quantization import (
    quantize_static,
    CalibrationDataReader,
    QuantFormat,
    QuantType,
)

IMG_H = 48
REC_W = 320
DET_SIZE = 960


class DetCalibReader(CalibrationDataReader):
    def __init__(self, img_dir: str, n: int = 32):
        imgs = sorted(pathlib.Path(img_dir).glob("*.jpg"))[:n]
        self._data = iter([{"x": _prep_det(str(p))} for p in imgs])

    def get_next(self):
        return next(self._data, None)


class RecCalibReader(CalibrationDataReader):
    def __init__(self, img_dir: str, n: int = 32):
        imgs = sorted(pathlib.Path(img_dir).glob("*.jpg"))[:n]
        self._data = iter([{"x": _prep_rec(str(p))} for p in imgs])

    def get_next(self):
        return next(self._data, None)


def _prep_det(path: str) -> np.ndarray:
    img = cv2.imread(path)
    h, w = img.shape[:2]
    scale = DET_SIZE / max(h, w)
    nh, nw = int(h * scale), int(w * scale)
    img = cv2.resize(img, (nw, nh))
    ph = (32 - nh % 32) % 32
    pw = (32 - nw % 32) % 32
    img = np.pad(img, ((0, ph), (0, pw), (0, 0)))
    img = img[:, :, ::-1].astype(np.float32) / 255.0
    img = (img - 0.5) / 0.5
    return img.transpose(2, 0, 1)[None]


def _prep_rec(path: str) -> np.ndarray:
    img = cv2.imread(path)
    h, w = img.shape[:2]
    nw = min(int(IMG_H * (w / h)), REC_W)
    img = cv2.resize(img, (nw, IMG_H))
    img = np.pad(img, ((0, 0), (0, REC_W - nw), (0, 0)))
    img = img[:, :, ::-1].astype(np.float32) / 255.0
    img = (img - 0.5) / 0.5
    return img.transpose(2, 0, 1)[None]


def quantise(src: str, dst: str, reader: CalibrationDataReader) -> None:
    print(f"Quantising {src} → {dst} …")
    quantize_static(
        model_input=src,
        model_output=dst,
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QInt8,
        extra_options={"ActivationSymmetric": True},
    )
    print(f"  ✓ saved {dst}")


if __name__ == "__main__":
    calib = "calib_images"
    quantise("onnx_models/det_opt.onnx", "onnx_models/det_int8.onnx",
             DetCalibReader(calib))
    quantise("onnx_models/rec_opt.onnx", "onnx_models/rec_int8.onnx",
             RecCalibReader(calib))
    # Classifier is small — keep FP32
    print("Skipping cls quantisation (model is already lightweight).")
