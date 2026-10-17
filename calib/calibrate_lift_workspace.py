#!/usr/bin/env python3
"""Create a lift-camera pixel-to-table homography from four or more known points.

The user measures corresponding tabletop points in the robot-base frame. This
script has no camera or motor access; it only writes a calibration JSON file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_points(value: str, name: str) -> np.ndarray:
    points = []
    for item in value.split(";"):
        try:
            x, y = (float(v.strip()) for v in item.split(","))
        except ValueError as exc:
            raise ValueError(f"{name} 格式应为 x,y;x,y;...，实际为 {item!r}") from exc
        points.append([x, y])
    if len(points) < 4:
        raise ValueError(f"{name} 至少需要 4 个点")
    return np.asarray(points, dtype=np.float64)


def main() -> int:
    parser = argparse.ArgumentParser(description="生成升降台相机到桌面坐标的单应性标定")
    parser.add_argument("--image-points", required=True, help="像素点：u,v;u,v;u,v;u,v")
    parser.add_argument("--base-points-mm", required=True, help="对应桌面点：x,y;x,y;x,y;x,y（毫米）")
    parser.add_argument("--table-z-mm", type=float, default=0.0)
    parser.add_argument("--safe-observation-height-mm", type=float, default=180.0)
    parser.add_argument("--output", type=Path, default=Path.home() / ".config/alohamini/lift_workspace.json")
    args = parser.parse_args()

    image_points = parse_points(args.image_points, "image-points")
    base_points = parse_points(args.base_points_mm, "base-points-mm")
    if len(image_points) != len(base_points):
        raise SystemExit("image-points 与 base-points-mm 数量必须一致")
    matrix, inlier_mask = cv2.findHomography(image_points, base_points, method=0)
    if matrix is None:
        raise SystemExit("无法计算单应性矩阵，请检查点是否共线或输入是否正确")
    projected = cv2.perspectiveTransform(image_points.reshape(-1, 1, 2), matrix).reshape(-1, 2)
    error_mm = np.linalg.norm(projected - base_points, axis=1)
    payload = {
        "homography_image_to_base_mm": matrix.tolist(),
        "image_points_px": image_points.tolist(),
        "base_points_mm": base_points.tolist(),
        "table_z_mm": args.table_z_mm,
        "safe_observation_height_mm": args.safe_observation_height_mm,
        "reprojection_error_mm": {"mean": float(error_mm.mean()), "max": float(error_mm.max())},
        "warning": "仅适用于同一平面桌面。此文件不会启用机械臂动作。",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"saved={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
