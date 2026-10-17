#!/usr/bin/env python3
"""用上次模型点，按改过的绿窗规则重画十字并交会。不调用视觉模型。"""
import json
from pathlib import Path

import cv2
import numpy as np

from lift_target_observer import align_wrist_uv_with_lift_green
from target_range import triangulate_lift_wrist

OUT = Path("/tmp/approach_from_here")
lift = (OUT / "lift_raw.jpg").read_bytes()
wrist = (OUT / "wrist_raw.jpg").read_bytes()
q = json.loads((OUT / "lock_meta.json").read_text(encoding="utf-8"))["q"]
aligned = align_wrist_uv_with_lift_green(lift, wrist, [229.5, 312.0], [293.5, 202.0])
print(json.dumps(aligned, ensure_ascii=False))
tri = triangulate_lift_wrist(q, aligned["lift_pixel_center"], aligned["pixel_center"])
print(
    "residual_mm",
    round(float(tri["ray_residual_m"]) * 1000, 1),
    "depth_mm",
    round(float(tri["wrist_depth_m"]) * 1000, 1),
)


def draw(path, jpeg, uv, box):
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if box:
        x0, y0, x1, y1 = [int(v) for v in box]
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 2)
    u, v = int(round(uv[0])), int(round(uv[1]))
    cv2.drawMarker(img, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
    cv2.imwrite(str(path), img)


draw(OUT / "lift_lock.jpg", lift, aligned["lift_pixel_center"], aligned["lift_green_bbox"])
draw(OUT / "wrist_lock.jpg", wrist, aligned["pixel_center"], aligned["wrist_green_bbox"])
im = cv2.imread(str(OUT / "lift_lock.jpg"))
cv2.imwrite(str(OUT / "lift_lock_zoom.jpg"), im[220:420, 140:420])
wim = cv2.imread(str(OUT / "wrist_lock.jpg"))
cv2.imwrite(str(OUT / "wrist_lock_zoom.jpg"), wim[120:260, 220:400])
