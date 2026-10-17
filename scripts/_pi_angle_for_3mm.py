#!/usr/bin/env python3
"""新升降内参下，求腕光轴转到多少度，爪尖到交会点为 3mm。不写标定。"""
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
NEW_K = Path.home() / "lift_intrinsics_new.npz"
TARGET_M = 0.003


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


def _rot_angle_deg(R):
    c = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def _metrics(pt, tip, forward):
    delta = pt - tip
    ahead = float(np.dot(delta, forward)) * 1000
    height = float(delta[2]) * 1000
    dist = float(np.linalg.norm(delta)) * 1000
    return ahead, height, dist


def _aim(R_cur, R_ee, ray_cam, desired_base):
    desired_ee = R_ee.T @ desired_base
    R = _rot_between(R_cur @ ray_cam, desired_ee) @ R_cur
    pitch, yaw = _angles(R[:, 2])
    turn = _rot_angle_deg(R.T @ R_cur)
    return R, pitch, yaw, turn


def _eval(R, tip, forward, cam, R_ee, ray_cam, origin, ray_lift):
    ray_b = R_ee @ (R @ ray_cam)
    pt, res, tl, tw = closest_points_on_rays(origin, ray_lift, cam, ray_b)
    ahead, height, dist = _metrics(pt, tip, forward)
    return pt, res, tl, tw, ahead, height, dist


def _line_points(origin, direction, tip):
    d = direction / np.linalg.norm(direction)
    w = origin - tip
    t_near = -float(np.dot(w, d))
    b = 2.0 * float(np.dot(w, d))
    c = float(np.dot(w, w) - TARGET_M ** 2)
    disc = b * b - 4.0 * c
    hits = []
    if disc >= 0:
        root = float(np.sqrt(disc))
        hits = [(-b - root) / 2.0, (-b + root) / 2.0]
    return d, t_near, hits


def _report_pose(title, origin, ray_lift, tip, forward, cam, R_ee, R_cur, pitch0, yaw0, ray_cam):
    print(f"\n== {title} ==")
    d, t_near, hits = _line_points(origin, ray_lift, tip)
    p_near = origin + t_near * d
    ahead, height, dist = _metrics(p_near, tip, forward)
    print(
        f"升降射线上离爪尖最近 {dist:.1f} mm（前方 {ahead:.1f}，高度差 {height:.1f}，"
        f"沿升降射线 {t_near*1000:.0f} mm）。"
    )
    if dist > 3.05:
        print("这条射线没有进入爪尖 3 mm 的范围，残差为 0 时爪尖到点到不了 3 mm。")
    R, pitch, yaw, turn = _aim(R_cur, R_ee, ray_cam, p_near - cam)
    pt, res, tl, tw, ahead, height, dist = _eval(R, tip, forward, cam, R_ee, ray_cam, origin, ray_lift)
    print(
        f"把像素射线对准该最近点：下倾 {pitch:.2f}°（{pitch-pitch0:+.2f}°），"
        f"左右 {yaw:+.2f}°（{yaw-yaw0:+.2f}°），相对当前转 {turn:.2f}°。"
        f"交会残差 {res*1000:.2f} mm，爪尖到点 {dist:.1f} mm，前方 {ahead:.1f}，高度差 {height:.1f}。"
    )
    if hits:
        for t in hits:
            if t < 0.02:
                print(f"3 mm 交点在升降相机后方 {t*1000:.0f} mm，丢掉。")
                continue
            P = origin + t * d
            R, pitch, yaw, turn = _aim(R_cur, R_ee, ray_cam, P - cam)
            pt, res, tl, tw, ahead, height, got = _eval(
                R, tip, forward, cam, R_ee, ray_cam, origin, ray_lift
            )
            print(
                f"爪尖到点刚好 3 mm：下倾 {pitch:.2f}°（{pitch-pitch0:+.2f}°），"
                f"左右 {yaw:+.2f}°（{yaw-yaw0:+.2f}°），相对当前转 {turn:.2f}°。"
                f"残差 {res*1000:.2f} mm，前方 {ahead:.1f}，高度差 {height:.1f}，"
                f"沿像素射线 {tw*1000:.1f} mm。"
            )

    best = None
    nearest = None
    pitches = np.arange(-30.0, 90.0 + 1e-9, 0.5)
    yaws = np.arange(-60.0, 60.0 + 1e-9, 0.5)
    for pitch in pitches:
        for yaw in yaws:
            z_new = _axis_from_pitch_yaw(float(pitch), float(yaw))
            R = _rot_between(R_cur[:, 2], z_new) @ R_cur
            try:
                pt, res, tl, tw, ahead, height, dist = _eval(
                    R, tip, forward, cam, R_ee, ray_cam, origin, ray_lift
                )
            except RuntimeError:
                continue
            if tl < 0.05 or tw < 0.02:
                continue
            turn = abs(float(pitch) - pitch0) + abs(float(yaw) - yaw0)
            item = (abs(dist - 3.0), turn, float(pitch), float(yaw), dist, ahead, height, res * 1000, tw * 1000)
            if best is None or item < best:
                best = item
            near_item = (dist, turn, float(pitch), float(yaw), ahead, height, res * 1000)
            if nearest is None or near_item < nearest:
                nearest = near_item
    if nearest is not None:
        dist, turn, pitch, yaw, ahead, height, res = nearest
        print(
            f"只改下倾和左右、不另加绕光轴滚转时，爪尖到点最近 {dist:.1f} mm："
            f"下倾 {pitch:.1f}°（{pitch-pitch0:+.1f}°），左右 {yaw:+.1f}°（{yaw-yaw0:+.1f}°），"
            f"前方 {ahead:.1f}，高度差 {height:.1f}，残差 {res:.1f} mm。"
        )
    if best is not None and best[4] <= 3.5:
        _, _, pitch, yaw, dist, ahead, height, res, ray = best
        print(
            f"该转法里最接近 3 mm 的是 {dist:.1f} mm："
            f"下倾 {pitch:.1f}°（{pitch-pitch0:+.1f}°），左右 {yaw:+.1f}°（{yaw-yaw0:+.1f}°），"
            f"前方 {ahead:.1f}，高度差 {height:.1f}，残差 {res:.1f} mm。"
        )


def main() -> int:
    robot = AlohaMiniRobotModel()
    left_k, left_dist = _load_camera(Path.home() / ".cache/lerobot/camera_intrinsics.npz")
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
    ray_lift_meas = R_meas @ pixel_to_ray(new_k, new_d, LIFT_UV)
    ray_lift_oral = R_oral @ pixel_to_ray(new_k, new_d, LIFT_UV)
    print(
        f"新升降内参，腕平移 80 mm。当前腕光轴下倾 {pitch0:.2f}°，左右 {yaw0:+.2f}°。"
        "目标是爪尖到交会点 3 mm。未写标定。"
    )
    print(f"实测：{tag}")
    _report_pose("实测升降位置 + 新内参", origin_meas, ray_lift_meas, tip, forward, cam, R_ee, R_cur, pitch0, yaw0, ray_cam)
    _report_pose("口述升降位置 + 新内参", origin_oral, ray_lift_oral, tip, forward, cam, R_ee, R_cur, pitch0, yaw0, ray_cam)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
