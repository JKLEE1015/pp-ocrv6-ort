#!/usr/bin/env python3
"""
export_onnx.py — Convert PP-OCRv6 PaddlePaddle models to ONNX (opset 11).
Run once; no Paddle needed after this step.
"""
import subprocess
import pathlib

PADDLE_DIR = pathlib.Path("paddle_models")
ONNX_DIR   = pathlib.Path("onnx_models")
ONNX_DIR.mkdir(exist_ok=True)

conversions = [
    ("ch_PP-OCRv6_det_infer",          "det.onnx",  11),
    ("ch_PP-OCRv6_rec_infer",          "rec.onnx",  11),
    ("ch_ppocr_mobile_v2.0_cls_infer", "cls.onnx",  11),
]

for model_dir, onnx_name, opset in conversions:
    src = PADDLE_DIR / model_dir
    dst = ONNX_DIR / onnx_name
    print(f"Converting {model_dir} → {onnx_name} …")
    subprocess.run([
        "paddle2onnx",
        "--model_dir",           str(src),
        "--model_filename",      "inference.pdmodel",
        "--params_filename",     "inference.pdiparams",
        "--save_file",           str(dst),
        "--opset_version",       str(opset),
        "--enable_onnx_checker", "True",
    ], check=True)
    print(f"  ✓ saved {dst}")
