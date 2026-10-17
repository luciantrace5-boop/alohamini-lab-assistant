#!/usr/bin/env python3
"""Diagnose why lift-wrist stereo fails with model extrinsics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from lerobot.cerebellum.robot_model import AlohaMiniRobotModel as M
from target_range import (
    LEFT_K_PATH,
    LIFT_K_PATH,
    _camera_depth,
    _load_camera,
    _load_handeye,
    closest_points_on_rays,
    pixel_to_ray,
)

lift_uv = [187.0, 279.5]
wrist_uv = [341.0, 222.0]
q = np.array([-4.7, 106.7, -38.2, -90.1, 1.1, -4.4, -17.7], float)

lift_k, lift_d = _load_camera(LIFT_K_PATH)
left_k, left_d = _load_camera(LEFT_K_PATH)
R0 = np.asarray(M.LIFT_CAMERA_ROTATION_FROM_LEFT_ID1, float)
o0 = np.asarray(M.LIFT_CAMERA_POSITION_FROM_LEFT_ID1_M, float)
The = _load_handeye()
robot = M()
T = robot.forward_kinematics(np.radians(q)) @ The


def eval_pose(T_cam, R, o, tag: str) -> None:
    ray_l = R @ pixel_to_ray(lift_k, lift_d, lift_uv)
    ray_w = T_cam[:3, :3] @ pixel_to_ray(left_k, left_d, wrist_uv)
    pt, res, tl, tw = closest_points_on_rays(o, ray_l, T_cam[:3, 3], ray_w)
    depth, dist, _ = _camera_depth(T_cam, pt)
    ok = tl > 0.08 and tw > 0.08 and res < 0.08 and 0.1 <= depth <= 1.2
    print(
        f"{tag}: tl={tl:.3f} tw={tw:.3f} res_mm={res*1000:.0f} "
        f"depth_mm={depth*1000:.0f} dist_mm={dist*1000:.0f} ok={ok}"
    )


print("wrist t", np.round(T[:3, 3], 3))
eval_pose(T, R0, o0, "baseline model")
eval_pose(T, R0.T, o0, "R.T")
eval_pose(T, R0 @ np.diag([1.0, 1.0, -1.0]), o0, "flip cam Z")
eval_pose(T, R0 @ np.diag([1.0, -1.0, 1.0]), o0, "flip cam Y")
eval_pose(T, R0 @ np.diag([-1.0, 1.0, 1.0]), o0, "flip cam X")
eval_pose(robot.forward_kinematics(np.radians(q)) @ np.linalg.inv(The), R0, o0, "handeye inverted")

ray_w = T[:3, :3] @ pixel_to_ray(left_k, left_d, wrist_uv)
ow = T[:3, 3]
best = None
for dx in np.linspace(-0.08, 0.08, 17):
    for dy in np.linspace(-0.08, 0.08, 17):
        for dz in np.linspace(-0.08, 0.08, 17):
            o = o0 + np.array([dx, dy, dz])
            ray_l = R0 @ pixel_to_ray(lift_k, lift_d, lift_uv)
            pt, res, tl, tw = closest_points_on_rays(o, ray_l, ow, ray_w)
            depth, _, _ = _camera_depth(T, pt)
            if tl > 0.15 and tw > 0.15 and res < 0.03 and 0.25 <= depth <= 0.55:
                score = res + abs(depth - 0.40) * 0.01
                if best is None or score < best[0]:
                    best = (score, o.copy(), tl, tw, res, depth, pt.copy())
print("best small offset", None if best is None else {
    "o": best[1].tolist(),
    "delta_mm": ((best[1] - o0) * 1000).tolist(),
    "tl": best[2],
    "tw": best[3],
    "res_mm": best[4] * 1000,
    "depth_mm": best[5] * 1000,
})

axes = [
    np.array(v, float)
    for v in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
]
best_r = None
for z in axes:
    for y in axes:
        if abs(np.dot(z, y)) > 0.1:
            continue
        x = np.cross(y, z)
        if np.linalg.norm(x) < 0.5:
            continue
        x = x / np.linalg.norm(x)
        R = np.column_stack([x, y, z])
        if abs(np.linalg.det(R) - 1) > 1e-6:
            continue
        ray_l = R @ pixel_to_ray(lift_k, lift_d, lift_uv)
        pt, res, tl, tw = closest_points_on_rays(o0, ray_l, ow, ray_w)
        depth, _, _ = _camera_depth(T, pt)
        if tl > 0.2 and tw > 0.2 and res < 0.05 and 0.3 <= depth <= 0.5:
            if best_r is None or res < best_r[0]:
                best_r = (res, R.copy(), tl, tw, depth, pt.copy())
print("best axis-aligned R found", best_r is not None)
if best_r:
    print("res_mm", best_r[0] * 1000, "depth_mm", best_r[4] * 1000)
    print(best_r[1])

# Where does wrist ray at 0.40 m land, and what lift pixel would that need?
p40 = ow + 0.40 * (T[:3, 2] / np.linalg.norm(T[:3, 2]))
print("point on wrist axis @0.40m", np.round(p40, 3))
# lift camera coords of that point
p_lift = R0.T @ (p40 - o0)  # if R maps cam->id1, then cam = R.T @ (p-o)
print("that point in lift cam (model R)", np.round(p_lift, 3), "depth", p_lift[2])
if p_lift[2] > 0:
    uv = lift_k @ (p_lift / p_lift[2])
    print("projected lift uv", uv[:2])
    print("actual lift uv", lift_uv, "delta", uv[:2] - np.array(lift_uv))
