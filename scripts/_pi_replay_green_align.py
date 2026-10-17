#!/usr/bin/env python3
"""在已保存的原图上重跑一次锁定，打印绿窗对齐，并画出两张十字。"""
import json
import os
from pathlib import Path

import cv2
import numpy as np

from lift_target_observer import localize_stereo_correspondence
from target_range import triangulate_lift_wrist

OUT = Path("/tmp/approach_from_here")
TARGET = os.environ.get("ACT_STEREO_TARGET", "绿色POWER翘板靠近ON可按区")


def _ann(path: Path, jpeg: bytes, det: dict) -> None:
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    uv = det.get("pixel_center")
    box = det.get("bbox_px")
    if box and len(box) == 4:
        x0, y0, x1, y1 = [int(v) for v in box]
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 2)
    if uv and len(uv) >= 2:
        u, v = int(round(uv[0])), int(round(uv[1]))
        cv2.drawMarker(img, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
    cv2.imwrite(str(path), img)


def main() -> None:
    lift = (OUT / "lift_raw.jpg").read_bytes()
    wrist = (OUT / "wrist_raw.jpg").read_bytes()
    q = json.loads((OUT / "lock_meta.json").read_text(encoding="utf-8")).get("q")
    loc = localize_stereo_correspondence(
        lift, wrist, TARGET, lift_wh=(640, 480), wrist_wh=(640, 480)
    )
    pair = loc.get("pair") or {}
    align = pair.get("wrist_green_align") or {}
    tri = None
    if loc.get("lift_uv") and loc.get("wrist_uv") and q:
        try:
            tri = triangulate_lift_wrist(q, loc["lift_uv"], loc["wrist_uv"])
        except Exception as exc:
            tri = {"error": str(exc)}
    _ann(OUT / "lift_lock.jpg", lift, pair.get("lift") or {})
    _ann(OUT / "wrist_lock.jpg", wrist, pair.get("wrist") or {})
    print(
        json.dumps(
            {
                "lift_uv": loc.get("lift_uv"),
                "wrist_uv": loc.get("wrist_uv"),
                "lift_before": (pair.get("lift") or {}).get("pixel_center_before_green_align"),
                "wrist_before": (pair.get("wrist") or {}).get("pixel_center_before_green_align"),
                "lift_src": (pair.get("lift") or {}).get("point_source"),
                "wrist_src": (pair.get("wrist") or {}).get("point_source"),
                "align": align,
                "accept": loc.get("accept"),
                "gates_failed": (loc.get("gates") or {}).get("failed"),
                "residual_mm": None
                if not tri or "ray_residual_m" not in tri
                else round(float(tri["ray_residual_m"]) * 1000, 1),
                "depth_mm": None
                if not tri or "wrist_depth_m" not in tri
                else round(float(tri["wrist_depth_m"]) * 1000, 1),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
