#!/usr/bin/env python3
"""用新/旧升降内参，分别套实测升降外参和口述外参，微转腕光轴。不写任何标定。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from lerobot.cerebellum.robot_model import AlohaMiniRobotModel
from target_range import _load_camera, _load_handeye, closest_points_on_rays, lift_camera_pose, pixel_to_ray

SNAP = json.loads(Path("/tmp/wrist_pose_snapshot_20261012/snapshot.json").read_text(encoding="utf-8"))
Q = np.asarray(SNAP["q_deg"], dtype=float)
WRIST_UV = SNAP["target_uv_wrist_px"]
LIFT_UV = SNAP["target_uv_lift_px"]
OLD_K = Path.home() / ".cache/lerobot/lift_camera_intrinsics_backup_20261013.npz"
NEW_K = Path.home() / "lift_intrinsics_new.npz"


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


def _report(tag, tip, forward, cam, R_ee, R_wrist, ray_cam, origin_lift, ray_lift):
    ray_b = R_ee @ (R_wrist @ ray_cam)
    try:
        pt, res, tl, tw = closest_points_on_rays(origin_lift, ray_lift, cam, ray_b)
    except RuntimeError as exc:
        print(f"{tag}  失败 {exc}")
        return
    if tl < 0.05 or tw < 0.02:
        print(f"{tag}  交会在相机后方  升降 {tl*1000:.0f}  腕 {tw*1000:.0f}")
        return
    delta = pt - tip
    ahead = float(np.dot(delta, forward)) * 1000
    height = float(delta[2]) * 1000
    dist = float(np.linalg.norm(delta)) * 1000
    print(
        f"{tag}  残差 {res*1000:6.1f}  前方 {ahead:7.1f}  高度差 {height:7.1f}  "
        f"爪尖到点 {dist:7.1f}  沿像素射线 {tw*1000:7.1f}"
    )


def _sweep(title, tip, forward, cam, R_ee, R_cur, pitch0, yaw0, ray_cam, origin, ray_lift):
    print(f"\n== {title} ==")
    _report("光轴不变", tip, forward, cam, R_ee, R_cur, ray_cam, origin, ray_lift)
    print("-- 只改下倾，左右不变 --")
    for dp in (-6, -4, -2, 2, 4, 6):
        z_new = _axis_from_pitch_yaw(pitch0 + dp, yaw0)
        R = _rot_between(R_cur[:, 2], z_new) @ R_cur
        _report(f"下倾 {pitch0+dp:5.1f}°", tip, forward, cam, R_ee, R, ray_cam, origin, ray_lift)
    print("-- 下倾不变，只改左右（正=朝左）--")
    for dy in (-4, -2, 2, 4):
        z_new = _axis_from_pitch_yaw(pitch0, yaw0 + dy)
        R = _rot_between(R_cur[:, 2], z_new) @ R_cur
        _report(f"左右 {yaw0+dy:+5.1f}°", tip, forward, cam, R_ee, R, ray_cam, origin, ray_lift)


def main() -> int:
    robot = AlohaMiniRobotModel()
    left_k, left_dist = _load_camera(Path.home() / ".cache/lerobot/camera_intrinsics.npz")
    old_k, old_d = _load_camera(OLD_K)
    new_k, new_d = _load_camera(NEW_K)
    T_now = _load_handeye()
    t_ee = np.array([-0.100, 0.0, 0.080], float)
    tip, forward = robot.press_tip_pose(np.radians(Q))
    T_ee = robot.forward_kinematics(np.radians(Q))
    R_ee = T_ee[:3, :3]
    cam = T_ee[:3, 3] + R_ee @ t_ee
    R_cur = T_now[:3, :3].copy()
    pitch0, yaw0 = _angles(R_cur[:, 2])
    ray_cam = pixel_to_ray(left_k, left_dist, WRIST_UV)
    R_meas, origin_meas, tag = lift_camera_pose()
    origin_oral = np.asarray(robot.LIFT_CAMERA_POSITION_FROM_LEFT_ID1_M, float)
    R_oral = np.asarray(robot.LIFT_CAMERA_ROTATION_FROM_LEFT_ID1, float)
    old_ray = pixel_to_ray(old_k, old_d, LIFT_UV)
    new_ray = pixel_to_ray(new_k, new_d, LIFT_UV)
    ang = float(np.degrees(np.arccos(np.clip(np.dot(old_ray, new_ray), -1, 1))))
    print(
        f"腕平移 -100/0/80 mm。腕光轴 下倾 {pitch0:+.2f}° 左右 {yaw0:+.2f}°。"
        f"升降像素 {LIFT_UV} 的射线，新旧内参夹角 {ang:.2f}°。"
    )
    print(f"实测升降外参：{tag}  位置mm {[round(float(v)*1000,1) for v in origin_meas]}")
    print(f"口述升降位置mm {[round(float(v)*1000,1) for v in origin_oral]}")
    print("单位 mm。正前方=爪尖前方，正高度差=目标在爪尖上方。未写标定。")
    poses = (
        ("实测升降位置 + 旧内参", origin_meas, R_meas @ old_ray),
        ("实测升降位置 + 新内参", origin_meas, R_meas @ new_ray),
        ("口述升降位置 + 旧内参", origin_oral, R_oral @ old_ray),
        ("口述升降位置 + 新内参", origin_oral, R_oral @ new_ray),
    )
    for title, origin, ray_lift in poses:
        _sweep(title, tip, forward, cam, R_ee, R_cur, pitch0, yaw0, ray_cam, origin, ray_lift)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
