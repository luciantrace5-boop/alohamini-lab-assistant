#!/usr/bin/env python3
"""Offline monocular metric-depth probe; never opens a camera or controls a robot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np


def parse_roi(value: str, width: int, height: int) -> tuple[str, tuple[int, int, int, int]]:
    """Parse name:x1,y1,x2,y2 with strict in-image pixel bounds."""
    name, separator, coordinates = value.partition(":")
    if not separator or not name.strip():
        raise ValueError("ROI 格式必须是 name:x1,y1,x2,y2")
    try:
        values = [int(part.strip()) for part in coordinates.split(",")]
    except ValueError as exc:
        raise ValueError("ROI 坐标必须为整数像素") from exc
    if len(values) != 4:
        raise ValueError("ROI 必须包含四个坐标")
    x1, y1, x2, y2 = values
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("ROI 必须是图像内的正面积矩形")
    return name.strip(), (x1, y1, x2, y2)


def summarize(depth: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(depth, dtype=np.float32).reshape(-1)
    values = values[np.isfinite(values) & (values > 0.0)]
    if values.size == 0:
        raise ValueError("ROI 中没有有限正深度")
    p10, p25, p50, p75, p90 = np.percentile(values, [10, 25, 50, 75, 90])
    return {
        "valid_pixels": int(values.size),
        "min_m": float(values.min()),
        "p10_m": float(p10),
        "p25_m": float(p25),
        "median_m": float(p50),
        "p75_m": float(p75),
        "p90_m": float(p90),
        "max_m": float(values.max()),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.device == "cuda" and not __import__("torch").cuda.is_available():
        raise ValueError("CUDA 不可用；请选择 --device cpu")
    code_root = args.code_root.resolve()
    weight_path = args.weights.resolve()
    if not (code_root / "depth_anything_v2" / "dpt.py").is_file():
        raise ValueError("--code-root 下缺少官方 depth_anything_v2 源码")
    if not weight_path.is_file():
        raise ValueError("度量深度权重文件不存在")
    if args.output.exists():
        raise ValueError("输出文件已存在，请使用新路径")

    import torch
    import torch.nn.functional as functional

    sys.path.insert(0, str(code_root))
    from depth_anything_v2.dpt import DepthAnythingV2

    model_load_started = time.perf_counter()
    model = DepthAnythingV2(
        encoder="vits", features=64, out_channels=[48, 96, 192, 384], max_depth=20
    )
    state = torch.load(weight_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    device = torch.device(args.device)
    model.to(device).eval()
    model_load_seconds = time.perf_counter() - model_load_started

    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("无法读取输入图片")
    height, width = image.shape[:2]

    started = time.perf_counter()
    tensor, original_size = model.image2tensor(image, input_size=args.input_size)
    tensor = tensor.to(device)
    with torch.inference_mode():
        prediction = model(tensor)
        prediction = functional.interpolate(
            prediction[:, None], original_size, mode="bilinear", align_corners=True
        )[0, 0]
    depth = prediction.detach().cpu().numpy().astype(np.float32)
    inference_seconds = time.perf_counter() - started

    regions = {"full_frame": summarize(depth)}
    for value in args.roi:
        name, (x1, y1, x2, y2) = parse_roi(value, width, height)
        if name in regions:
            raise ValueError(f"重复 ROI 名称：{name}")
        regions[name] = summarize(depth[y1:y2, x1:x2])

    depth_path = args.depth_npy
    if depth_path:
        if depth_path.exists():
            raise ValueError("深度数组输出已存在")
        np.save(depth_path, depth, allow_pickle=False)

    return {
        "schema_version": 1,
        "model": "Depth-Anything-V2-Metric-Hypersim-Small",
        "metric_units": "meters (model prediction; not yet robot-calibrated)",
        "device": str(device),
        "input_image": str(args.image.resolve()),
        "image_size_px": [width, height],
        "input_size": args.input_size,
        "model_load_seconds": model_load_seconds,
        "inference_seconds_excluding_load": inference_seconds,
        "regions": regions,
        "actionable": False,
        "note": "Offline measurement probe only; do not use as a navigation or stopping command.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--code-root", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--input-size", type=int, default=518)
    parser.add_argument("--roi", action="append", default=[], metavar="NAME:X1,Y1,X2,Y2")
    parser.add_argument("--depth-npy", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.input_size < 140 or args.input_size % 14 != 0:
            raise ValueError("input-size 必须是至少 140 的 14 倍数")
        if not args.image.is_file():
            raise ValueError("输入图片不存在")
        result = run(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        parser.exit(2, f"深度探针失败：{exc}\n")
    print(f"已保存离线深度结果：{args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
