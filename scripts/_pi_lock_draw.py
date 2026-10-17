#!/usr/bin/env python3
"""对刚保存的原图再锁定一次，无论交会是否通过都画出十字。"""
from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np

from lift_target_observer import localize_stereo_correspondence
from target_range import triangulate_lift_wrist

OUT = Path("/tmp/approach_from_here")
Q = np.array([21.45, 107.96, -48.97, -73.93, -0.97, 4.57, -21.19], dtype=float)
TARGET = os.environ.get("ACT_STEREO_TARGET", "绿色POWER翘板靠近ON可按区")


def draw(path: Path, jpeg: bytes, det: dict, title: str) -> None:
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return
    cv2.putText(img, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    if det.get("bbox_px"):
        x0, y0, x1, y1 = map(int, det["bbox_px"])
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 2)
    if det.get("pixel_center"):
        cx, cy = map(int, det["pixel_center"])
        cv2.drawMarker(img, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 28, 2)
    cv2.imwrite(str(path), img)


def main() -> None:
    lift = (OUT / "lift_raw.jpg").read_bytes()
    wrist = (OUT / "wrist_raw.jpg").read_bytes()
    loc = localize_stereo_correspondence(lift, wrist, TARGET, lift_wh=(640, 480), wrist_wh=(640, 480))
    pair = loc.get("pair") or {}
    draw(OUT / "lift_lock.jpg", lift, pair.get("lift") or {}, "lift/lock")
    draw(OUT / "wrist_lock.jpg", wrist, pair.get("wrist") or {}, "wrist/lock")
    print("lift", loc.get("lift_uv"), "wrist", loc.get("wrist_uv"), "accept", loc.get("accept"))
    w = pair.get("wrist") or {}
    print("wrist_src", w.get("point_source"), "green", (w.get("green_snap") or {}).get("applied"))
    if loc.get("lift_uv") and loc.get("wrist_uv"):
        try:
            tri = triangulate_lift_wrist(Q, loc["lift_uv"], loc["wrist_uv"])
            print("tri", json.dumps({k: tri.get(k) for k in ("t_lift_m", "t_wrist_m", "ray_residual_m", "wrist_depth_m")}))
        except Exception as exc:
            print("tri_fail", exc)


if __name__ == "__main__":
    main()
