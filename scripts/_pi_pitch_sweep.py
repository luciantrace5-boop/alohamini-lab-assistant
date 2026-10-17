#!/usr/bin/env python3
"""左右偏航锁定为当前光轴，只扫向下倾角，重算 80mm 下的交会距离。不写标定。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from lerobot.cerebellum.robot_model import AlohaMiniRobotModel
from target_range import (
    LEFT_K_PATH,
    LIFT_K_PATH,
    _load_camera,
    _load_handeye,
    closest_points_on_rays,
    lift_camera_pose,
    pixel_to_ray,
)

SNAP = json.loads(Path("/tmp/wrist_pose_snapshot_20261012/snapshot.json").read_text(encoding="utf-8"))
Q = np.asarray(SNAP["q_deg"], dtype=float)
WRIST_UV = SNAP["target_uv_wrist_px"]
LIFT_UV = SNAP["target_uv_lift_px"]


def _rot_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    c = np.cross(a, b)
    s = float(np.linalg.norm(c))
    d = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if s < 1e-10:
        return np.eye(3) if d > 0 else np.diag([1.0, -1.0, -1.0])
    axis = c / s
    ang = float(np.arctan2(s, d))
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=float)
    return np.eye(3) + np.sin(ang) * k + (1.0 - np.cos(ang)) * (k @ k)


def _axis_from_pitch_yaw(pitch_down_deg: float, yaw_left_deg: float) -> np.ndarray:
    a = np.radians(pitch_down_deg)
    b = np.radians(yaw_left_deg)
    return np.array(
        [np.cos(a) * np.cos(b), np.sin(b), -np.sin(a) * np.cos(b)],
        dtype=float,
    )


def _angles(axis: np.ndarray) -> tuple[float, float]:
    x, y, z = [float(v) for v in axis]
    pitch = float(np.degrees(np.arctan2(-z, x)))
    yaw = float(np.degrees(np.arctan2(y, np.hypot(x, z))))
    return pitch, yaw


def main() -> int:
    robot = AlohaMiniRobotModel()
    left_k, left_dist = _load_camera(LEFT_K_PATH)
    lift_k, lift_dist = _load_camera(LIFT_K_PATH)
    T_now = _load_handeye()
    t_ee = np.array([-0.100, 0.0, 0.080], dtype=float)
    tip, forward = robot.press_tip_pose(np.radians(Q))
    T_ee = robot.forward_kinematics(np.radians(Q))
    R_ee = T_ee[:3, :3]
    cam = T_ee[:3, 3] + R_ee @ t_ee
    R_cur = T_now[:3, :3].copy()
    pitch0, yaw0 = _angles(R_cur[:, 2])
    ray_cam = pixel_to_ray(left_k, left_dist, WRIST_UV)
    R_lift, origin_lift, _ = lift_camera_pose()
    ray_lift = R_lift @ pixel_to_ray(lift_k, lift_dist, LIFT_UV)
    print(
        f"左右偏航锁定 {yaw0:+.2f}°（正=朝左）。当前向下倾角 {pitch0:+.2f}°。"
        "平移 80mm。距离按目标像素射线重新交会，不用 70mm 的旧点。"
    )
    print("倾角°  残差mm  前方mm  高度差mm  爪尖到点mm  沿像素射线mm")
    rows = []
    for pitch in np.arange(pitch0 - 25.0, pitch0 + 25.0 + 1e-6, 2.0):
        z_new = _axis_from_pitch_yaw(float(pitch), yaw0)
        R = _rot_between(R_cur[:, 2], z_new) @ R_cur
        got, yaw_chk = _angles(R[:, 2])
        ray_b = R_ee @ (R @ ray_cam)
        try:
            pt, res, tl, tw = closest_points_on_rays(origin_lift, ray_lift, cam, ray_b)
        except RuntimeError:
            print(f"{pitch:6.1f}  射线近乎平行")
            continue
        if tl < 0.05 or tw < 0.02:
            print(f"{pitch:6.1f}  交会在相机后方")
            continue
        delta = pt - tip
        ahead = float(np.dot(delta, forward)) * 1000
        height = float(delta[2]) * 1000
        dist = float(np.linalg.norm(delta)) * 1000
        ray_mm = tw * 1000
        mark = "  ←当前" if abs(pitch - pitch0) < 0.6 else ""
        print(
            f"{got:6.1f}  {res*1000:7.1f}  {ahead:7.1f}  {height:8.1f}  {dist:10.1f}  {ray_mm:12.1f}{mark}"
        )
        rows.append((got, ahead, height, dist, ray_mm, res * 1000, yaw_chk))
    if rows:
        # 爪尖直线距离最小的倾角
        best = min(rows, key=lambda r: r[3])
        print(
            f"爪尖到交会点最近出现在倾角 {best[0]:.1f}°："
            f"直线 {best[3]:.1f} mm，前方 {best[1]:.1f} mm，高度差 {best[2]:.1f} mm，"
            f"沿像素射线 {best[4]:.1f} mm，残差 {best[5]:.1f} mm。"
            f"该行偏航 {best[6]:+.2f}°。"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
