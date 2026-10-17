#!/usr/bin/env python3
"""Stereo range on a shared local feature of the power supply."""
from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np

os.environ["VISION_API_TIMEOUT"] = "180"

from lift_target_observer import _normalize_detection, _vision_request
from teach_left_arm_safe_limits import connect_read_only, read_pose
from test_analytic_ibvs import LEFT_ARM_PORT
from target_range import closest_points_on_rays, lift_camera_pose, pixel_to_ray, wrist_camera_pose, _load_camera, LIFT_K_PATH, LEFT_K_PATH, _camera_depth
from vision_scene_analyzer import capture_jpeg

W, H = 640, 480
# Same physical feature in both views
QUERY = "电源前面板左上角那块数码管显示屏的中心"


def main() -> int:
    bus, _ = connect_read_only(LEFT_ARM_PORT)
    try:
        degrees, _ = read_pose(bus)
    finally:
        bus.disconnect(disable_torque=False)
    q = np.asarray(degrees, float)
    print("q_deg", [round(float(x), 2) for x in q])

    lift_jpeg = capture_jpeg("/dev/video2", W, H)
    wrist_jpeg = capture_jpeg("/dev/video0", W, H)
    Path("/tmp/range_lift.jpg").write_bytes(lift_jpeg)
    Path("/tmp/range_wrist.jpg").write_bytes(wrist_jpeg)

    lift_det = _normalize_detection(_vision_request(lift_jpeg, QUERY), W, H)
    wrist_det = _normalize_detection(_vision_request(wrist_jpeg, QUERY), W, H)
    print("lift", json.dumps(lift_det, ensure_ascii=False))
    print("wrist", json.dumps(wrist_det, ensure_ascii=False))

    for path, det in (("/tmp/range_lift.jpg", lift_det), ("/tmp/range_wrist.jpg", wrist_det)):
        img = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if det.get("found") and det.get("bbox_px"):
            x0, y0, x1, y1 = map(int, det["bbox_px"])
            cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 2)
            cx, cy = map(int, det["pixel_center"])
            cv2.drawMarker(img, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
        cv2.imwrite(path, img)

    if not lift_det.get("found") or not wrist_det.get("found"):
        print("FAIL: detection")
        return 2

    R, o_lift, src = lift_camera_pose()
    lift_k, lift_d = _load_camera(LIFT_K_PATH)
    left_k, left_d = _load_camera(LEFT_K_PATH)
    T, o_w, _ = wrist_camera_pose(q)
    ray_l = R @ pixel_to_ray(lift_k, lift_d, lift_det["pixel_center"])
    ray_w = T[:3, :3] @ pixel_to_ray(left_k, left_d, wrist_det["pixel_center"])
    pt, res, tl, tw = closest_points_on_rays(o_lift, ray_l, o_w, ray_w)
    depth, dist, xyz = _camera_depth(T, pt)
    print(
        json.dumps(
            {
                "lift_ext": src,
                "lift_uv": lift_det["pixel_center"],
                "wrist_uv": wrist_det["pixel_center"],
                "t_lift_m": round(tl, 3),
                "t_wrist_m": round(tw, 3),
                "residual_mm": round(res * 1000, 1),
                "wrist_depth_mm": round(depth * 1000),
                "wrist_distance_mm": round(dist * 1000),
                "target_id1_mm": [round(x * 1000) for x in pt.tolist()],
                "in_front_both": bool(tl > 0.05 and tw > 0.05),
                "wrist_cam_mm": [round(x * 1000, 1) for x in o_w.tolist()],
                "target_in_cam_mm": [round(x * 1000) for x in xyz.tolist()],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    ok = tl > 0.08 and tw > 0.08 and res < 0.08 and 0.10 <= depth <= 1.20
    print("PASS" if ok else "FAIL_GEOM")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
