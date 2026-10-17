#!/usr/bin/env python3
"""打印腕相机相对爪尖的固定外参，以及贴合时刻两者到目标的距离。"""
import json
from pathlib import Path

import numpy as np

from lerobot.cerebellum.robot_model import AlohaMiniRobotModel
from target_range import HANDEYE_PATH, wrist_camera_pose

robot = AlohaMiniRobotModel()
data = np.load(HANDEYE_PATH)
key = "T_cam2ee" if "T_cam2ee" in data.files else "T_ee2cam"
T = np.asarray(data[key], dtype=float)
if key == "T_ee2cam":
    T = np.linalg.inv(T)
# T_cam2ee：相机坐标系点变到末端（爪尖）坐标系。相机原点在爪尖系的位置 = T[:3, 3]。
cam_in_tip = T[:3, 3]
print("handeye_key", key)
print(
    "相机原点在爪尖坐标系 mm  +X前 +Y左 +Z上:",
    [round(float(v) * 1000, 1) for v in cam_in_tip],
)
print(
    "相机到爪尖直线距离 mm:",
    round(float(np.linalg.norm(cam_in_tip)) * 1000, 1),
)
print(
    "模型注释 CAMERA_ABOVE_J5 mm:",
    round(float(robot.CAMERA_ABOVE_J5_M) * 1000, 1),
    "J5_TO_CLAW_TIP mm:",
    round(float(robot.J5_TO_CLAW_TIP) * 1000, 1),
    "爪尖额外偏置 mm:",
    [round(float(v) * 1000, 1) for v in robot.CLAW_LEFT_TIP_OFFSET_EE_M],
)

report = json.loads(Path("/tmp/approach_from_here/approach_report.json").read_text(encoding="utf-8"))
latest = report.get("target_range") or {}
q = np.asarray(latest.get("q_deg") or report.get("q_deg"), dtype=float)
target = np.asarray(latest["target_id1_m"], dtype=float)
tip, _ = robot.press_tip_pose(np.radians(q))
_, cam, axis = wrist_camera_pose(q)
print("贴合时刻 q_deg", [round(float(v), 2) for v in q])
print("相机到锁定点 mm", round(float(np.linalg.norm(target - cam)) * 1000, 1))
print("爪尖到锁定点 mm", round(float(np.linalg.norm(target - tip)) * 1000, 1))
print("相机到爪尖 mm", round(float(np.linalg.norm(cam - tip)) * 1000, 1))
print("锁定点在相机系 mm +X右 +Y下 +Z前", [round(float(v) * 1000, 1) for v in (np.linalg.inv(
    robot.forward_kinematics(np.radians(q)) @ T
) @ np.append(target, 1.0))[:3]])
