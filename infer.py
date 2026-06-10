#!/usr/bin/env python3
"""
infer.py — CLI entry point for PP-OCRv6 ONNX Runtime inference.

Example:
    python infer.py test.jpg
    python infer.py test.jpg --json
    python infer.py test.jpg --no-cls --det onnx_models/det_int8.onnx
"""
import argparse
import json
import cv2
import numpy as np
from pipeline.ocr_pipeline import PPOCRv6Pipeline


def draw_results(bgr, results, out_path="result.jpg"):
    vis = bgr.copy()
    for r in results:
        cv2.polylines(vis, [r.box], True, (0, 255, 0), 2)
        x, y = r.box[0]
        cv2.putText(vis, f"{r.text} ({r.conf:.2f})",
                    (int(x), int(y) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.imwrite(out_path, vis)
    print(f"Annotated image saved to {out_path}")


def main():
    ap = argparse.ArgumentParser(
        description="PP-OCRv6 No-Paddle inference via ONNX Runtime + KleidiAI"
    )
    ap.add_argument("image", help="Input image path")
    ap.add_argument("--det",    default="onnx_models/det_int8.onnx")
    ap.add_argument("--cls",    default="onnx_models/cls_opt.onnx")
    ap.add_argument("--rec",    default="onnx_models/rec_int8.onnx")
    ap.add_argument("--dict",   default="ppocr_keys_v1.txt")
    ap.add_argument("--no-cls", action="store_true",
                    help="Disable orientation classifier")
    ap.add_argument("--json",   action="store_true",
                    help="Output results as JSON")
    ap.add_argument("--vis",    action="store_true",
                    help="Save annotated result image")
    ap.add_argument("--det-limit", type=int, default=960)
    ap.add_argument("--rec-batch", type=int, default=8)
    args = ap.parse_args()

    pipe = PPOCRv6Pipeline(
        det_model  = args.det,
        cls_model  = args.cls,
        rec_model  = args.rec,
        dict_path  = args.dict,
        use_cls    = not args.no_cls,
        det_limit  = args.det_limit,
        rec_batch  = args.rec_batch,
    )

    results = pipe(args.image)

    if args.json:
        out = [{"box": r.box.tolist(), "text": r.text, "conf": round(r.conf, 4)}
               for r in results]
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        for r in results:
            print(f"[{r.conf:.2f}] {r.text}")

    if args.vis:
        bgr = cv2.imread(args.image)
        draw_results(bgr, results)


if __name__ == "__main__":
    main()
