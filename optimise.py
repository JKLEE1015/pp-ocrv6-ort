#!/usr/bin/env python3
"""
optimise.py — Run ORT offline graph optimiser on exported ONNX models.
Produces *_opt.onnx variants with all constant-folding and fusion applied.
"""
import onnxruntime as ort

MODELS = [
    ("onnx_models/det.onnx", "onnx_models/det_opt.onnx"),
    ("onnx_models/rec.onnx", "onnx_models/rec_opt.onnx"),
    ("onnx_models/cls.onnx", "onnx_models/cls_opt.onnx"),
]

for src, dst in MODELS:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.optimized_model_filepath = dst
    print(f"Optimising {src} → {dst} …")
    ort.InferenceSession(src, so, providers=["CPUExecutionProvider"])
    print(f"  ✓ saved {dst}")
