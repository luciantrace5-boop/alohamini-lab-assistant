#!/usr/bin/env python3
"""Retry power ranging with a more specific lift query."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from lift_target_observer import _normalize_detection, _vision_request
from teach_left_arm_safe_limits import connect_read_only, read_pose
from test_analytic_ibvs import LEFT_ARM_PORT
from target_range import triangulate_lift_wrist, wrist_camera_pose
from vision_scene_analyzer import capture_jpeg

W, H = 640, 480
QUERIES = [
    "实验台前面的直流稳压电源",
    "米色电源箱",
    "桌上的稳压电源",
    "电源",
]


def detect(jpeg: bytes, query: str) -> dict:
    return _normalize_detection(_vision_request(jpeg, query), W, H)


def annotate(path: str, det: dict, tag: str) -> None:
    img = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if det.get("found") and det.get("bbox_px"):
        x0, y0, x1, y1 = map(int, det["bbox_px"])
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 2)
        cx, cy = det["pixel_center"]
        cv2.drawMarker(img, (int(cx), int(cy)), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.putText(
            img,
            f"{tag} {float(det.get('confidence') or 0):.2f}",
            (x0, max(20, y0 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
        )
    cv2.imwrite(path, img)


def main() -> int:
    bus, _ = connect_read_only(LEFT_ARM_PORT)
    try:
        degrees, torques = read_pose(bus)
    finally:
        bus.disconnect(disable_torque=False)
    q = np.asarray(degrees, float)
    print("q_deg", [round(float(x), 2) for x in q], "torque", [int(t) for t in torques])

    lift_jpeg = capture_jpeg("/dev/video2", W, H)
    wrist_jpeg = capture_jpeg("/dev/video0", W, H)
    Path("/tmp/range_lift.jpg").write_bytes(lift_jpeg)
    Path("/tmp/range_wrist.jpg").write_bytes(wrist_jpeg)

    lift_det = None
    for query in QUERIES:
        det = detect(lift_jpeg, query)
        print("lift try", query, "->", det.get("found"), det.get("confidence"), det.get("reason"))
        if det.get("found"):
            lift_det = det
            break
    wrist_det = None
    for query in QUERIES:
        det = detect(wrist_jpeg, query)
        print("wrist try", query, "->", det.get("found"), det.get("confidence"), det.get("reason"))
        if det.get("found"):
            wrist_det = det
            break

    if lift_det is None or wrist_det is None:
        print("FAIL: still missing detection")
        return 2

    annotate("/tmp/range_lift.jpg", lift_det, "lift")
    annotate("/tmp/range_wrist.jpg", wrist_det, "wrist")
    print("lift_uv", lift_det["pixel_center"], "wrist_uv", wrist_det["pixel_center"])

    try:
        report = triangulate_lift_wrist(q, lift_det["pixel_center"], wrist_det["pixel_center"])
    except Exception as exc:
        print("FAIL:", exc)
        _, ow, ax = wrist_camera_pose(q)
        print("wrist_pos_mm", (ow * 1000).round(1).tolist())
        return 1

    summary = {
        "ok": True,
        "wrist_depth_mm": round(report["wrist_depth_m"] * 1000),
        "wrist_distance_mm": round(report["wrist_distance_m"] * 1000),
        "ray_residual_mm": round(report["ray_residual_m"] * 1000, 1),
        "t_lift_m": round(report["t_lift_m"], 3),
        "t_wrist_m": round(report["t_wrist_m"], 3),
        "target_id1_mm": [round(x * 1000) for x in report["target_id1_m"]],
        "lift_uv": report["lift_uv"],
        "wrist_uv": report["wrist_uv"],
        "wrist_cam_pos_mm": [round(x * 1000, 1) for x in report["wrist_camera_position_id1_m"]],
        "lift_ext": report.get("lift_extrinsic_source"),
    }
    print("SUCCESS")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    Path("/tmp/alohamini_target_range.json").write_text(text, encoding="utf-8")
    Path.home().joinpath(".cache/lerobot/target_range.json").write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
