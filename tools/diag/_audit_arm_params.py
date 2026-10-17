#!/usr/bin/env python3
"""Audit arm parameter understanding vs wrist-behind intersection."""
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
    wrist_camera_pose,
)

np.set_printoptions(precision=3, suppress=True)
robot = M()
The = _load_handeye()
he = np.load(Path.home() / ".cache/lerobot/hand_eye_calibration.npz", allow_pickle=True)

print("=== hand-eye meta ===")
for k in (
    "ee_forward_axis",
    "camera_optical_axis",
    "dist_m",
    "angle_deg",
    "active_motor_ids",
    "method",
):
    if k in he.files:
        print(k, he[k])
print("T_cam2ee\n", np.asarray(he["T_cam2ee"], float))
print("R_cam2ee columns = cam X/Y/Z in ee:\n", np.asarray(he["R_cam2ee"], float))
print("optical Z_cam in ee (should ~ forward +X):", np.asarray(he["R_cam2ee"], float)[:, 2])

print("\n=== zero pose: tip and camera ===")
q0 = np.zeros(7)
T_ee0 = robot.forward_kinematics(np.radians(q0))
T_cam0 = T_ee0 @ The
print("tip pos", T_ee0[:3, 3], "tip +X_ee in id1", T_ee0[:3, 0])
print("cam pos", T_cam0[:3, 3], "cam +Z (optical) in id1", T_cam0[:3, 2])
print("cam looks mostly +X?", abs(T_cam0[0, 2]) > 0.8)

print("\n=== observe-like pose from recover plan ===")
plan = json.loads(Path("/tmp/lift_recover_plan.json").read_text())
q = np.array(plan["observation_joint_deg"], float)
print("q_deg [ID1,2,3,4,5,7,6]", np.round(q, 1))
print("model JOINT_NAMES", M.JOINT_NAMES)
T_ee = robot.forward_kinematics(np.radians(q))
T_cam = T_ee @ The
print("tip", np.round(T_ee[:3, 3], 3), "cam", np.round(T_cam[:3, 3], 3))
print("optical", np.round(T_cam[:3, 2], 3), "pitch_down_deg", np.degrees(np.arcsin(-T_cam[2, 2])))

# If array were wrongly physical-id ordered [1,2,3,4,5,6,7] with gripper at idx5:
q_swap = q.copy()
q_swap[5], q_swap[6] = q[6], q[5]  # put gripper into yaw slot
T_bad = robot.forward_kinematics(np.radians(q_swap)) @ The
print("\nif gripper/yaw swapped: cam", np.round(T_bad[:3, 3], 3), "optical", np.round(T_bad[:3, 2], 3))

lift_uv = plan["lift_detection"]["pixel_center"]
# no wrist uv in recover — use Sep12 reported pair with THIS q instead of mixed q
wrist_uv = [341.0, 222.0]
print("\n=== stereo with recover q + Sep12 wrist uv (may be mismatched session) ===")
R = np.asarray(M.LIFT_CAMERA_ROTATION_FROM_LEFT_ID1, float)
o = np.asarray(M.LIFT_CAMERA_POSITION_FROM_LEFT_ID1_M, float)
lift_k, lift_d = _load_camera(LIFT_K_PATH)
left_k, left_d = _load_camera(LEFT_K_PATH)
ray_l = R @ pixel_to_ray(lift_k, lift_d, lift_uv)
ray_w = T_cam[:3, :3] @ pixel_to_ray(left_k, left_d, wrist_uv)
pt, res, tl, tw = closest_points_on_rays(o, ray_l, T_cam[:3, 3], ray_w)
print(f"tl={tl:.3f} tw={tw:.3f} res_mm={res*1000:.0f} pt={pt}")
print("cam origin", T_cam[:3, 3])
print("point relative cam (should +Z if in front):", np.linalg.inv(T_cam)[:3, :3] @ (pt - T_cam[:3, 3]))

print("\n=== kinematic chain order check ===")
print("KINEMATIC_CHAIN q indices in serial order:", [c[0] for c in M.KINEMATIC_CHAIN])
print("expected serial physical IDs:", [1, 2, 3, 4, 7, 5])
print("external q indices map to IDs:", [1, 2, 3, 4, 5, 7, 6])

# Where is tip relative to cam: cam should be behind tip along -X_ee roughly
p_cam_in_ee = np.linalg.inv(T_ee) @ np.append(T_cam[:3, 3], 1)
print("\ncam origin in ee frame (handeye t):", p_cam_in_ee[:3], "file t", he["t_cam2ee"])

# Mid-chain frames at observe
frames = robot.forward_kinematics(np.radians(q), return_all=True)
print("\nframe origins along chain (len includes extras):", len(frames))
for i, F in enumerate(frames):
    print(f"  frame[{i}] origin", np.round(F[:3, 3], 3))
