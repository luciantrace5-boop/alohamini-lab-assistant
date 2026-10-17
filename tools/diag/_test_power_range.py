#!/usr/bin/env python3
"""Detect 电源 in lift+wrist and try stereo ranging at current pose."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from lift_target_observer import _normalize_detection, _vision_request
from teach_left_arm_safe_limits import connect_read_only, read_pose
from test_analytic_ibvs import JOINT_NAMES, LEFT_ARM_PORT
from target_range import lift_camera_pose, triangulate_lift_wrist, wrist_camera_pose
from vision_scene_analyzer import capture_jpeg

W, H = 640, 480


def main() -> int:
    bus, _ = connect_read_only(LEFT_ARM_PORT)
    try:
        degrees, torques = read_pose(bus)
    finally:
        bus.disconnect(disable_torque=False)
    q = np.asarray(degrees, float)
    print("q_deg", [round(float(x), 2) for x in q])
    print("torque", [int(t) for t in torques])
    R, t, src = lift_camera_pose()
    print("lift_ext", src, t.tolist())

    lift_jpeg = capture_jpeg("/dev/video2", W, H)
    wrist_jpeg = capture_jpeg("/dev/video0", W, H)
    Path("/tmp/range_lift.jpg").write_bytes(lift_jpeg)
    Path("/tmp/range_wrist.jpg").write_bytes(wrist_jpeg)

    lift_det = _normalize_detection(_vision_request(lift_jpeg, "电源"), W, H)
    wrist_det = _normalize_detection(_vision_request(wrist_jpeg, "电源"), W, H)
    print("lift_det", json.dumps(lift_det, ensure_ascii=False))
    print("wrist_det", json.dumps(wrist_det, ensure_ascii=False))

    for path, det in (("/tmp/range_lift.jpg", lift_det), ("/tmp/range_wrist.jpg", wrist_det)):
        img = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if det.get("found") and det.get("bbox_px"):
            x0, y0, x1, y1 = map(int, det["bbox_px"])
            cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 2)
            cx, cy = det["pixel_center"]
            cv2.drawMarker(img, (int(cx), int(cy)), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
            label = f"power {float(det.get('confidence') or 0):.2f}"
            cv2.putText(
                img, label, (x0, max(20, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
            )
        cv2.imwrite(path, img)

    if not lift_det.get("found") or not wrist_det.get("found"):
        print("FAIL: power not found in both views")
        return 2

    try:
        report = triangulate_lift_wrist(q, lift_det["pixel_center"], wrist_det["pixel_center"])
    except Exception as exc:
        print("FAIL:", exc)
        _, ow, ax = wrist_camera_pose(q)
        print("wrist_pos_mm", (ow * 1000).round(1).tolist(), "optical", np.round(ax, 3).tolist())
        return 1

    summary = {
        "method": report["method"],
        "wrist_depth_mm": round(report["wrist_depth_m"] * 1000),
        "wrist_distance_mm": round(report["wrist_distance_m"] * 1000),
        "ray_residual_mm": None
        if report["ray_residual_m"] is None
        else round(report["ray_residual_m"] * 1000, 1),
        "t_lift_m": report.get("t_lift_m"),
        "t_wrist_m": report.get("t_wrist_m"),
        "target_id1_m": report["target_id1_m"],
        "lift_extrinsic_source": report.get("lift_extrinsic_source"),
        "lift_uv": report["lift_uv"],
        "wrist_uv": report["wrist_uv"],
        "wrist_cam_pos_mm": [round(x * 1000, 1) for x in report["wrist_camera_position_id1_m"]],
        "q_deg": [round(float(x), 2) for x in q],
    }
    print("SUCCESS")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    Path("/tmp/alohamini_target_range.json").write_text(text, encoding="utf-8")
    Path.home().joinpath(".cache/lerobot/target_range.json").write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
