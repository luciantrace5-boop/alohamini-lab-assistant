#!/usr/bin/env python3
"""Same-session stereo check + arm-parameter sanity."""
from __future__ import annotations

import numpy as np

from lerobot.cerebellum.robot_model import AlohaMiniRobotModel as M
from target_range import (
    LEFT_K_PATH,
    LIFT_K_PATH,
    _camera_depth,
    _load_camera,
    closest_points_on_rays,
    pixel_to_ray,
    wrist_camera_pose,
)

# Same session from /tmp/lift_to_left_view_plan.json visual_approach
lift_uv = [282.5, 277.5]
wrist_uv = [318.0, 253.0]  # final_pixel
q = np.array(
    [
        17.846153259277344,
        96.35164642333984,
        -46.68132019042969,
        -67.42857360839844,
        1.1428571939468384,
        -4.131868362426758,
        -17.230770111083984,
    ],
    float,
)
stored = np.array([0.5238748925516565, -0.1555231326807305, 0.04580258600343309])

R = np.asarray(M.LIFT_CAMERA_ROTATION_FROM_LEFT_ID1, float)
o = np.asarray(M.LIFT_CAMERA_POSITION_FROM_LEFT_ID1_M, float)
lift_k, lift_d = _load_camera(LIFT_K_PATH)
left_k, left_d = _load_camera(LEFT_K_PATH)
T, ow, axis = wrist_camera_pose(q)

print("q [ID1,2,3,4,5=roll,7=yaw,6=grip]", np.round(q, 1))
print("cam origin", np.round(ow, 3), "optical", np.round(axis, 3))
print("stored target", np.round(stored, 3))
depth_s, dist_s, xyz_s = _camera_depth(T, stored)
print(f"stored in cam: depth={depth_s:.3f} dist={dist_s:.3f} xyz={np.round(xyz_s,3)}  (Z>0 => in front)")

ray_l = R @ pixel_to_ray(lift_k, lift_d, lift_uv)
ray_w = T[:3, :3] @ pixel_to_ray(left_k, left_d, wrist_uv)
pt, res, tl, tw = closest_points_on_rays(o, ray_l, ow, ray_w)
depth, dist, xyz = _camera_depth(T, pt)
print("\n=== stereo same-session ===")
print(f"tl={tl:.3f} tw={tw:.3f} res_mm={res*1000:.1f} depth={depth:.3f}")
print("pt", np.round(pt, 3), "xyz_cam", np.round(xyz, 3))
print("in front of wrist?" , xyz[2] > 0, "in front of lift?", tl > 0)

# How far is stored target from each ray?
def ray_dist(origin, direction, point):
    d = direction / np.linalg.norm(direction)
    w = point - origin
    return np.linalg.norm(w - np.dot(w, d) * d), float(np.dot(w, d))

dl, tl_s = ray_dist(o, ray_l, stored)
dw, tw_s = ray_dist(ow, ray_w, stored)
print(f"\nstored vs lift ray: perp_mm={dl*1000:.1f} along={tl_s:.3f}")
print(f"stored vs wrist ray: perp_mm={dw*1000:.1f} along={tw_s:.3f}")

# Project stored into both cameras
def project(K, T_id1_cam, p):
    pc = np.linalg.inv(T_id1_cam) @ np.append(p, 1.0)
    if pc[2] <= 0:
        return None, pc[:3]
    uv = K @ (pc[:3] / pc[2])
    return uv[:2], pc[:3]

T_lift = np.eye(4)
T_lift[:3, :3] = R
T_lift[:3, 3] = o
uv_l, pc_l = project(lift_k, T_lift, stored)
uv_w, pc_w = project(left_k, T, stored)
print("\nproject stored -> lift uv", None if uv_l is None else np.round(uv_l, 1), "det", lift_uv, "pc", np.round(pc_l, 3))
print("project stored -> wrist uv", None if uv_w is None else np.round(uv_w, 1), "det", wrist_uv, "pc", np.round(pc_w, 3))

# Zero / mid pose understanding summary
robot = M()
print("\n=== my current arm understanding (for user to correct) ===")
print("base: +X forward, +Y left, +Z up")
print("q order: ID1,2,3,4,5(roll),7(yaw),6(grip) — serial chain 1-2-3-4-7-5")
print("ID1+: arm swings right; ID2+: upper arm swings down; ID3+: forearm down; ID4+: palm down")
print("FK tip at claw tip along +X_ee; camera via T_base_ee @ T_cam2ee")
print("zero tip", np.round(robot.forward_kinematics(np.zeros(7))[:3, 3], 3))
