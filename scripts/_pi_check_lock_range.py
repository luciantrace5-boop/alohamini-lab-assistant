#!/usr/bin/env python3
"""核对这次锁定像素和交会三维点：绿块、重投影、爪尖前方距离。"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from lerobot.cerebellum.robot_model import AlohaMiniRobotModel
from target_range import (
    LIFT_K_PATH,
    LEFT_K_PATH,
    _camera_depth,
    _load_camera,
    closest_points_on_rays,
    lift_camera_pose,
    pixel_to_ray,
    triangulate_lift_wrist,
    wrist_camera_pose,
)
from lift_target_observer import align_wrist_uv_with_lift_green
from visual_approach import claw_to_target, tip_height_error_m, tip_lateral_error_m

OUT = Path("/tmp/approach_from_here")


def green_blobs(path: Path) -> list[dict]:
    img = cv2.imread(str(path))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (35, 40, 40), (95, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rows = []
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
        area = float(cv2.contourArea(c))
        if area < 40:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        m = cv2.moments(c)
        rows.append(
            {
                "area": round(area),
                "bbox": [int(x), int(y), int(x + bw), int(y + bh)],
                "centroid": [
                    round(m["m10"] / max(m["m00"], 1e-6), 1),
                    round(m["m01"] / max(m["m00"], 1e-6), 1),
                ],
            }
        )
    return rows


def project(T_id1_cam, K, dist, point) -> np.ndarray:
    p = np.linalg.inv(T_id1_cam) @ np.append(np.asarray(point, dtype=float).reshape(3), 1.0)
    if p[2] <= 1e-6:
        return np.array([np.nan, np.nan])
    pix, _ = cv2.projectPoints(
        p[:3].reshape(1, 1, 3),
        np.zeros(3),
        np.zeros(3),
        K,
        dist,
    )
    return pix.reshape(2)


def main() -> None:
    meta = json.loads((OUT / "lock_meta.json").read_text(encoding="utf-8"))
    q = np.asarray(meta["q"], dtype=float)
    lift_uv = meta["lift_uv"]
    wrist_uv = meta["wrist_uv"]
    print("lock_uv lift", lift_uv, "wrist", wrist_uv)
    aligned = align_wrist_uv_with_lift_green(
        (OUT / "lift_raw.jpg").read_bytes(),
        (OUT / "wrist_raw.jpg").read_bytes(),
        lift_uv,
        wrist_uv,
    )
    print("align", aligned)
    robot = AlohaMiniRobotModel()
    if aligned.get("ok"):
        tri_a = triangulate_lift_wrist(q, lift_uv, aligned["pixel_center"])
        point_a = np.asarray(tri_a["target_id1_m"], dtype=float)
        dist_a, ahead_a = claw_to_target(robot, q, point_a)
        print(
            f"aligned Z={tri_a['wrist_depth_m']*1000:.1f} res={tri_a['ray_residual_m']*1000:.1f} "
            f"tip dist={dist_a*1000:.1f} ahead={ahead_a*1000:.1f} "
            f"dz={tip_height_error_m(robot, q, point_a)*1000:.1f}"
        )
    print("lift green", green_blobs(OUT / "lift_raw.jpg"))
    print("wrist green", green_blobs(OUT / "wrist_raw.jpg"))

    tri = triangulate_lift_wrist(q, lift_uv, wrist_uv)
    point = np.asarray(tri["target_id1_m"], dtype=float)
    dist, ahead = claw_to_target(robot, q, point)
    dz = tip_height_error_m(robot, q, point)
    dy = tip_lateral_error_m(robot, q, point)
    print(
        f"init point_mm {[round(x * 1000, 1) for x in point.tolist()]} "
        f"Z={tri['wrist_depth_m']*1000:.1f} res={tri['ray_residual_m']*1000:.1f} "
        f"t_lift={tri['t_lift_m']*1000:.0f} t_wrist={tri['t_wrist_m']*1000:.0f}"
    )
    print(
        f"init tip dist={dist*1000:.1f} ahead={ahead*1000:.1f} "
        f"dz={dz*1000:.1f} dy={dy*1000:.1f}"
    )

    lift_k, lift_dist = _load_camera(LIFT_K_PATH)
    left_k, left_dist = _load_camera(LEFT_K_PATH)
    R_lift, origin_lift, _ = lift_camera_pose()
    T_lift = np.eye(4)
    T_lift[:3, :3] = R_lift
    T_lift[:3, 3] = origin_lift
    T_wrist, origin_wrist, _ = wrist_camera_pose(q)
    ray_l = R_lift @ pixel_to_ray(lift_k, lift_dist, lift_uv)
    ray_w = T_wrist[:3, :3] @ pixel_to_ray(left_k, left_dist, wrist_uv)
    mid, residual, t_l, t_w = closest_points_on_rays(origin_lift, ray_l, origin_wrist, ray_w)
    p_l = origin_lift + t_l * ray_l
    p_w = origin_wrist + t_w * ray_w
    print(
        f"ray gap {residual*1000:.1f}mm  "
        f"lift_hit_mm {[round(x*1000,1) for x in p_l]}  "
        f"wrist_hit_mm {[round(x*1000,1) for x in p_w]}"
    )
    print(f"mid-lift {(mid-p_l)*1000} mm   mid-wrist {(mid-p_w)*1000} mm")
    uv_l = project(T_lift, lift_k, lift_dist, point)
    uv_w = project(T_wrist, left_k, left_dist, point)
    print(
        f"reproject lift {np.round(uv_l,1).tolist()} d={np.linalg.norm(uv_l-lift_uv):.1f}px  "
        f"wrist {np.round(uv_w,1).tolist()} d={np.linalg.norm(uv_w-wrist_uv):.1f}px"
    )

    final = json.loads(Path("/tmp/alohamini_target_range.json").read_text(encoding="utf-8"))
    qf = np.asarray(final["q_deg"], dtype=float)
    pf = np.asarray(final["target_id1_m"], dtype=float)
    print(f"point moved during approach {(pf-point)*1000} mm  norm={np.linalg.norm(pf-point)*1000:.1f}")
    d0, a0 = claw_to_target(robot, qf, point)
    df, af = claw_to_target(robot, qf, pf)
    print(
        f"end tip vs INIT  dist={d0*1000:.1f} ahead={a0*1000:.1f} "
        f"dz={tip_height_error_m(robot, qf, point)*1000:.1f}"
    )
    print(
        f"end tip vs FINAL dist={df*1000:.1f} ahead={af*1000:.1f} "
        f"dz={tip_height_error_m(robot, qf, pf)*1000:.1f}"
    )
    print("end q", np.round(qf[:4], 2).tolist(), "lock q", np.round(q[:4], 2).tolist())


if __name__ == "__main__":
    main()
