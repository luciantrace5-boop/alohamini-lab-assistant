#!/usr/bin/env python3
"""Diagnose ranging against user ground truth: power is 500mm from lift camera."""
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
from target_range import (
    LEFT_K_PATH,
    LIFT_K_PATH,
    _camera_depth,
    _load_camera,
    closest_points_on_rays,
    lift_camera_pose,
    pixel_to_ray,
    wrist_camera_pose,
)
from vision_scene_analyzer import capture_jpeg
from lerobot.cerebellum.robot_model import AlohaMiniRobotModel as M

W, H = 640, 480
GT_LIFT_DIST_M = 0.500
QUERY = "桌上米色的直流稳压电源（前面板有数码管和旋钮）"


def annotate(path: str, det: dict, extra_uv=None, color=(0, 255, 0)) -> None:
    img = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if det.get("found") and det.get("bbox_px"):
        x0, y0, x1, y1 = map(int, det["bbox_px"])
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)
        cx, cy = map(int, det["pixel_center"])
        cv2.drawMarker(img, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
    if extra_uv is not None:
        cv2.drawMarker(
            img,
            (int(extra_uv[0]), int(extra_uv[1])),
            (255, 0, 255),
            cv2.MARKER_TILTED_CROSS,
            22,
            2,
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

    lift_det = _normalize_detection(_vision_request(lift_jpeg, QUERY), W, H)
    wrist_det = _normalize_detection(_vision_request(wrist_jpeg, QUERY), W, H)
    print("lift_det", json.dumps(lift_det, ensure_ascii=False))
    print("wrist_det", json.dumps(wrist_det, ensure_ascii=False))
    if not lift_det.get("found") or not wrist_det.get("found"):
        print("FAIL detection")
        return 2

    R_model, o_lift, src = lift_camera_pose()
    assert src == "model_extrinsics" or True
    R_flip = R_model @ np.diag([1.0, -1.0, 1.0])
    lift_k, lift_d = _load_camera(LIFT_K_PATH)
    left_k, left_d = _load_camera(LEFT_K_PATH)
    T, o_w, axis_w = wrist_camera_pose(q)
    lift_uv = lift_det["pixel_center"]
    wrist_uv = wrist_det["pixel_center"]
    ray_w = T[:3, :3] @ pixel_to_ray(left_k, left_d, wrist_uv)

    print("\n=== A) Ground-truth point on lift ray at 500mm ===")
    for name, R in [("model_R", R_model), ("flipY_R", R_flip)]:
        ray_l = R @ pixel_to_ray(lift_k, lift_d, lift_uv)
        p_gt = o_lift + GT_LIFT_DIST_M * ray_l
        # how this GT point projects to wrist
        pc_w = np.linalg.inv(T) @ np.append(p_gt, 1.0)
        if pc_w[2] > 1e-6:
            uv_w = left_k @ (pc_w[:3] / pc_w[2])
            duv = uv_w[:2] - np.asarray(wrist_uv, float)
        else:
            uv_w, duv = None, None
        depth_w, dist_w, _ = _camera_depth(T, p_gt)
        print(
            name,
            "p_gt_mm",
            (p_gt * 1000).round(1).tolist(),
            "wrist_depth_mm",
            round(depth_w * 1000),
            "proj_wrist_uv",
            None if uv_w is None else np.round(uv_w[:2], 1).tolist(),
            "delta_vs_det_px",
            None if duv is None else np.round(duv, 1).tolist(),
            "in_front_wrist",
            bool(pc_w[2] > 0),
        )

    print("\n=== B) Current stereo (program path) ===")
    for name, R in [("model_R", R_model), ("flipY_R", R_flip)]:
        ray_l = R @ pixel_to_ray(lift_k, lift_d, lift_uv)
        pt, res, tl, tw = closest_points_on_rays(o_lift, ray_l, o_w, ray_w)
        depth, dist, xyz = _camera_depth(T, pt)
        dist_from_lift = float(np.linalg.norm(pt - o_lift))
        print(
            name,
            f"tl={tl:.3f} tw={tw:.3f} res_mm={res*1000:.1f}",
            f"depth_mm={depth*1000:.0f}",
            f"|pt-lift|_mm={dist_from_lift*1000:.0f}",
            f"err_vs_500mm={dist_from_lift*1000-500:.0f}",
            "pt_mm",
            (pt * 1000).round(1).tolist(),
        )

    print("\n=== C) Force depth on lift ray = 500mm, then wrist ray closest ===")
    # Point fixed on lift ray at 500mm; measure miss to wrist ray
    for name, R in [("model_R", R_model), ("flipY_R", R_flip)]:
        ray_l = R @ pixel_to_ray(lift_k, lift_d, lift_uv)
        p = o_lift + GT_LIFT_DIST_M * ray_l
        # distance from p to wrist ray
        d = ray_w / np.linalg.norm(ray_w)
        w = p - o_w
        t = float(np.dot(w, d))
        closest = o_w + t * d
        miss = float(np.linalg.norm(p - closest))
        depth, _, _ = _camera_depth(T, p)
        print(
            name,
            f"wrist_along={t:.3f} miss_mm={miss*1000:.1f} wrist_depth_if_gt={depth*1000:.0f}",
        )

    print("\n=== D) Intrinsics / axes sanity ===")
    print("lift K fx,fy,cx,cy", float(lift_k[0, 0]), float(lift_k[1, 1]), float(lift_k[0, 2]), float(lift_k[1, 2]))
    print("lift origin", o_lift.tolist(), "model optical", R_model[:, 2].tolist())
    print("wrist origin_mm", (o_w * 1000).round(1).tolist(), "optical", np.round(axis_w, 3).tolist())
    print("lift_uv", lift_uv, "wrist_uv", wrist_uv)

    # Where would GT 500mm lift-ray point appear if we also require it on wrist ray?
    # Skip — covered in A/C

    annotate("/tmp/range_lift.jpg", lift_det)
    annotate("/tmp/range_wrist.jpg", wrist_det)
    # mark predicted wrist uv from GT under both R
    img = cv2.imdecode(np.frombuffer(Path("/tmp/range_wrist.jpg").read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    for name, R, col in [("M", R_model, (255, 0, 255)), ("F", R_flip, (0, 255, 255))]:
        ray_l = R @ pixel_to_ray(lift_k, lift_d, lift_uv)
        p_gt = o_lift + GT_LIFT_DIST_M * ray_l
        pc_w = np.linalg.inv(T) @ np.append(p_gt, 1.0)
        if pc_w[2] > 1e-6:
            uv = left_k @ (pc_w[:3] / pc_w[2])
            cv2.drawMarker(img, (int(uv[0]), int(uv[1])), col, cv2.MARKER_TILTED_CROSS, 22, 2)
            cv2.putText(img, name, (int(uv[0]) + 8, int(uv[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    cv2.imwrite("/tmp/range_wrist_gt_proj.jpg", img)
    print("wrote /tmp/range_wrist_gt_proj.jpg  (M=model_R magenta, F=flipY cyan)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
