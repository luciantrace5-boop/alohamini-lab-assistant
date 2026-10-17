#!/usr/bin/env python3
from __future__ import annotations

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

lift_uv = np.array([187.0, 279.5])
wrist_uv = np.array([341.0, 222.0])
q = np.array([-4.7, 106.7, -38.2, -90.1, 1.1, -4.4, -17.7], float)

lift_k, lift_d = _load_camera(LIFT_K_PATH)
left_k, left_d = _load_camera(LEFT_K_PATH)
R0 = np.asarray(M.LIFT_CAMERA_ROTATION_FROM_LEFT_ID1, float)
o0 = np.asarray(M.LIFT_CAMERA_POSITION_FROM_LEFT_ID1_M, float)
T = M().forward_kinematics(np.radians(q)) @ _load_handeye()

ray_w = T[:3, :3] @ pixel_to_ray(left_k, left_d, wrist_uv)
ow = T[:3, 3]


def project_lift(p_id1, R=R0, o=o0):
    pc = R.T @ (p_id1 - o)
    if pc[2] <= 1e-6:
        return None, pc
    uv = lift_k @ (pc / pc[2])
    return uv[:2], pc


print("=== points along TRUE wrist pixel ray ===")
for depth in (0.20, 0.30, 0.40, 0.50, 0.60):
    p = ow + depth * ray_w
    uv, pc = project_lift(p)
    print(
        f"wrist_depth={depth:.2f} p={np.round(p,3)} "
        f"lift_uv={None if uv is None else np.round(uv,1)} "
        f"delta_from_det={None if uv is None else np.round(uv-lift_uv,1)} "
        f"pc={np.round(pc,3)}"
    )

print("\n=== with flip-Y rotation (R @ diag(1,-1,1)) ===")
R_fy = R0 @ np.diag([1.0, -1.0, 1.0])
for depth in (0.20, 0.30, 0.40, 0.50):
    p = ow + depth * ray_w
    uv, pc = project_lift(p, R_fy, o0)
    print(
        f"wrist_depth={depth:.2f} lift_uv={None if uv is None else np.round(uv,1)} "
        f"delta={None if uv is None else np.round(uv-lift_uv,1)}"
    )

print("\n=== search R = R0 @ Rz(a)@Ry(b)@Rx(c) small angles for best uv match at 0.40m ===")
p40 = ow + 0.40 * ray_w
best = None
for ax in np.linspace(-30, 30, 21):
    for ay in np.linspace(-30, 30, 21):
        for az in np.linspace(-30, 30, 21):
            axr, ayr, azr = np.radians([ax, ay, az])
            Rx = np.array(
                [[1, 0, 0], [0, np.cos(axr), -np.sin(axr)], [0, np.sin(axr), np.cos(axr)]]
            )
            Ry = np.array(
                [[np.cos(ayr), 0, np.sin(ayr)], [0, 1, 0], [-np.sin(ayr), 0, np.cos(ayr)]]
            )
            Rz = np.array(
                [[np.cos(azr), -np.sin(azr), 0], [np.sin(azr), np.cos(azr), 0], [0, 0, 1]]
            )
            # perturbation in camera frame then to id1
            R = R0 @ Rz @ Ry @ Rx
            uv, pc = project_lift(p40, R, o0)
            if uv is None:
                continue
            err = float(np.linalg.norm(uv - lift_uv))
            if best is None or err < best[0]:
                best = (err, ax, ay, az, uv.copy(), pc.copy())
print("best cam-frame rotation deg", best)

print("\n=== stereo with flip Y (full metrics) ===")
ray_l = R_fy @ pixel_to_ray(lift_k, lift_d, lift_uv)
pt, res, tl, tw = closest_points_on_rays(o0, ray_l, ow, ray_w)
depth, dist, _ = _camera_depth(T, pt)
print(f"tl={tl:.3f} tw={tw:.3f} res_mm={res*1000:.0f} depth={depth*1000:.0f} pt={np.round(pt,3)}")

# Oral orientation check: image-up should be +Z id1.
# image-up = -Y_cam. Direction of -Y_cam in id1 = -R[:,1]
print("\noral check model R: image-up in id1", np.round(-R0[:, 1], 3), "expect ~[0,0,1]")
print("oral check flipY R: image-up in id1", np.round(-R_fy[:, 1], 3))
print("optical axis model", np.round(R0[:, 2], 3), "flipY", np.round(R_fy[:, 2], 3))
