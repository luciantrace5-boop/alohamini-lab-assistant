#!/usr/bin/env python3
"""口述升降外参 (+30,-165,-100) mm，腕相机平移 80mm、光轴先保持现状，再微转。不写标定。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from lerobot.cerebellum.robot_model import AlohaMiniRobotModel
from target_range import LEFT_K_PATH, LIFT_K_PATH, _load_camera, _load_handeye, closest_points_on_rays, pixel_to_ray

SNAP = json.loads(Path("/tmp/wrist_pose_snapshot_20261012/snapshot.json").read_text(encoding="utf-8"))
Q = np.asarray(SNAP["q_deg"], dtype=float)
WRIST_UV = SNAP["target_uv_wrist_px"]
LIFT_UV = SNAP["target_uv_lift_px"]


def _rot_between(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    c = np.cross(a, b)
    s = float(np.linalg.norm(c))
    d = float(np.clip(np.dot(a, b), -1, 1))
    if s < 1e-10:
        return np.eye(3) if d > 0 else np.diag([1.0, -1.0, -1.0])
    axis = c / s
    ang = float(np.arctan2(s, d))
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], float)
    return np.eye(3) + np.sin(ang) * k + (1 - np.cos(ang)) * (k @ k)


def _axis_from_pitch_yaw(pitch_down_deg, yaw_left_deg):
    a = np.radians(pitch_down_deg)
    b = np.radians(yaw_left_deg)
    return np.array([np.cos(a) * np.cos(b), np.sin(b), -np.sin(a) * np.cos(b)], float)


def _angles(axis):
    x, y, z = [float(v) for v in axis]
    pitch = float(np.degrees(np.arctan2(-z, x)))
    yaw = float(np.degrees(np.arctan2(y, np.hypot(x, z))))
    return pitch, yaw


def _report(tag, robot, tip, forward, cam, R_ee, R_wrist, ray_cam, origin_lift, ray_lift):
    ray_b = R_ee @ (R_wrist @ ray_cam)
    try:
        pt, res, tl, tw = closest_points_on_rays(origin_lift, ray_lift, cam, ray_b)
    except RuntimeError as exc:
        print(tag, "失败", exc)
        return
    if tl < 0.05 or tw < 0.02:
        print(f"{tag}  交会在相机后方  t_lift={tl*1000:.0f} t_wrist={tw*1000:.0f}")
        return
    delta = pt - tip
    ahead = float(np.dot(delta, forward)) * 1000
    height = float(delta[2]) * 1000
    dist = float(np.linalg.norm(delta)) * 1000
    print(
        f"{tag}  残差 {res*1000:5.1f}  前方 {ahead:6.1f}  高度差 {height:6.1f}  "
        f"爪尖到点 {dist:6.1f}  沿像素射线 {tw*1000:6.1f}"
    )


def main() -> int:
    robot = AlohaMiniRobotModel()
    left_k, left_dist = _load_camera(LEFT_K_PATH)
    lift_k, lift_dist = _load_camera(LIFT_K_PATH)
    T_now = _load_handeye()
    t_ee = np.array([-0.100, 0.0, 0.080], float)
    tip, forward = robot.press_tip_pose(np.radians(Q))
    T_ee = robot.forward_kinematics(np.radians(Q))
    R_ee = T_ee[:3, :3]
    cam = T_ee[:3, 3] + R_ee @ t_ee
    R_cur = T_now[:3, :3].copy()
    pitch0, yaw0 = _angles(R_cur[:, 2])
    ray_cam = pixel_to_ray(left_k, left_dist, WRIST_UV)
    origin_lift = np.asarray(robot.LIFT_CAMERA_POSITION_FROM_LEFT_ID1_M, float)
    R_lift = np.asarray(robot.LIFT_CAMERA_ROTATION_FROM_LEFT_ID1, float)
    ray_lift = R_lift @ pixel_to_ray(lift_k, lift_dist, LIFT_UV)
    print(
        "升降位置改回口述 mm",
        [round(float(v) * 1000, 1) for v in origin_lift],
        "光轴水平向前。腕平移 80mm。",
        f"腕光轴当前 下倾 {pitch0:+.2f}° 左右 {yaw0:+.2f}°。",
    )
    print("单位 mm。正前方=爪尖前方，正高度差=目标在爪尖上方。")
    _report("光轴不变", robot, tip, forward, cam, R_ee, R_cur, ray_cam, origin_lift, ray_lift)
    print("--- 只改下倾，左右仍为 0 ---")
    for dp in (-6, -4, -2, 2, 4, 6):
        z_new = _axis_from_pitch_yaw(pitch0 + dp, yaw0)
        R = _rot_between(R_cur[:, 2], z_new) @ R_cur
        _report(f"下倾 {pitch0+dp:5.1f}°", robot, tip, forward, cam, R_ee, R, ray_cam, origin_lift, ray_lift)
    print("--- 下倾保持当前，只改左右（正=朝左）---")
    for dy in (-4, -2, 2, 4):
        z_new = _axis_from_pitch_yaw(pitch0, yaw0 + dy)
        R = _rot_between(R_cur[:, 2], z_new) @ R_cur
        _report(f"左右 {yaw0+dy:+5.1f}°", robot, tip, forward, cam, R_ee, R, ray_cam, origin_lift, ray_lift)
    print("未写入手眼或升降标定。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
