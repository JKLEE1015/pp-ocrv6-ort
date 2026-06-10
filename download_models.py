#!/usr/bin/env python3
"""
download_models.py — Download PP-OCRv6 PaddlePaddle inference models.
Only needed for the one-time ONNX export step.
"""
import subprocess
import pathlib
import urllib.request

BASE = "https://paddleocr.bj.bcebos.com/PP-OCRv6/chinese"
MODELS = {
    "det": "ch_PP-OCRv6_det_infer.tar",
    "rec": "ch_PP-OCRv6_rec_infer.tar",
    "cls": "ch_ppocr_mobile_v2.0_cls_infer.tar",
}

out = pathlib.Path("paddle_models")
out.mkdir(exist_ok=True)

for name, fname in MODELS.items():
    dst = out / fname
    if not dst.exists():
        print(f"Downloading {fname} …")
        urllib.request.urlretrieve(f"{BASE}/{fname}", dst)
        subprocess.run(["tar", "xf", str(dst), "-C", str(out)], check=True)
        print(f"  ✓ {name}")
    else:
        print(f"  (skip) {fname} already present")
