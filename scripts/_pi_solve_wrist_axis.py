#!/usr/bin/env python3
"""用「爪尖距目标 3mm、无高度差」和双目射线，解腕相机朝向。不改标定、不动手臂。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from lerobot.cerebellum.robot_model import AlohaMiniRobotModel
from raise_and_wave_left_arm import LeftArmInterface
from target_range import (
    HANDEYE_PATH,
    LEFT_K_PATH,
    LIFT_K_PATH,
    _load_camera,
    _load_handeye,
    closest_points_on_rays,
    lift_camera_pose,
    pixel_to_ray,
)

REPORT = Path("/tmp/approach_from_here/approach_report.json")
LOCK = Path("/tmp/approach_from_here/lock_meta.json")
TRUE_GAP_M = 0.003


def _skew(v: np.ndarray) -> np.ndarray:
    x, y, z = [float(a) for a in v]
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=float)


def _rot_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    c = np.cross(a, b)
    s = float(np.linalg.norm(c))
    d = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if s < 1e-9:
        if d > 0:
            return np.eye(3)
        axis = np.array([1.0, 0.0, 0.0])
        if abs(a[0]) > 0.9:
            axis = np.array([0.0, 1.0, 0.0])
        axis = axis - a * np.dot(axis, a)
        axis = axis / np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    axis = c / s
    ang = float(np.arctan2(s, d))
    k = _skew(axis)
    return np.eye(3) + np.sin(ang) * k + (1.0 - np.cos(ang)) * (k @ k)


def _euler_xyz_deg(R: np.ndarray) -> list[float]:
    sy = float(np.clip(-R[2, 0], -1.0, 1.0))
    pitch = np.arcsin(sy)
    if abs(sy) < 0.999:
        roll = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = np.arctan2(-R[1, 2], R[1, 1])
        yaw = 0.0
    return [round(float(np.degrees(v)), 2) for v in (roll, pitch, yaw)]


def _ray_distance(origin: np.ndarray, direction: np.ndarray, point: np.ndarray) -> float:
    d = direction / np.linalg.norm(direction)
    return float(np.linalg.norm(np.cross(point - origin, d)))


def _Rx(deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = float(np.cos(a)), float(np.sin(a))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def _Ry(deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = float(np.cos(a)), float(np.sin(a))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def _Rz(deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = float(np.cos(a)), float(np.sin(a))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def _score_orientation(
    R_ee, R0, t_cam, tip, forward, cam_from_ee_only, origin_lift, ray_lift, ray_cam, T_ee, roll, pitch, yaw
):
    R_new = R0 @ _Rz(roll) @ _Ry(pitch) @ _Rx(yaw)
    cam_origin = T_ee[:3, 3] + R_ee @ t_cam
    ray_wrist = (R_ee @ R_new) @ ray_cam
    point, residual, t_lift, t_wrist = closest_points_on_rays(
        origin_lift, ray_lift, cam_origin, ray_wrist
    )
    delta = point - tip
    ahead = float(np.dot(delta, forward))
    height = float(delta[2])
    # 前方 3mm、高度差 0。横向只作很轻的偏好，避免光轴甩到侧面。
    lateral = float(np.linalg.norm(delta - ahead * forward - np.array([0.0, 0.0, height])))
    cost = (ahead - TRUE_GAP_M) ** 2 + height ** 2 + (0.15 * lateral) ** 2
    return cost, ahead, height, lateral, residual, t_lift, t_wrist, point, R_new


def main() -> int:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    latest = report.get("target_range") or {}
    q_report = np.asarray(latest.get("q_deg") or lock["q"], dtype=float)
    lift_uv = latest.get("lift_uv") or lock["lift_uv"]
    wrist_uv = latest.get("wrist_uv") or report.get("final_pixel") or lock["wrist_uv"]

    arm = LeftArmInterface(port="/dev/am_arm_follower_left")
    arm.connect()
    q = arm.get_joint_positions().astype(float)
    arm.bus.disconnect(disable_torque=False)

    robot = AlohaMiniRobotModel()
    T_cam2ee = _load_handeye()
    t_mm = [round(float(v) * 1000, 1) for v in T_cam2ee[:3, 3]]
    tip, forward = robot.press_tip_pose(np.radians(q))
    T_ee = robot.forward_kinematics(np.radians(q))
    R_ee = T_ee[:3, :3]
    cam_origin = T_ee[:3, 3] + R_ee @ T_cam2ee[:3, 3]
    fwd_h = np.array([forward[0], forward[1], 0.0], dtype=float)
    fwd_h = fwd_h / np.linalg.norm(fwd_h)
    true_target = tip + TRUE_GAP_M * fwd_h

    target_model = np.asarray(latest["target_id1_m"], dtype=float)
    delta_model = target_model - tip
    print("q_now", [round(float(v), 2) for v in q])
    print("q_report", [round(float(v), 2) for v in q_report])
    print("dq_deg", round(float(np.max(np.abs(q[:4] - q_report[:4]))), 2))
    print("lift_uv", [round(float(v), 1) for v in lift_uv], "wrist_uv", [round(float(v), 1) for v in wrist_uv])
    print("相机平移在爪尖系 mm +X前 +Y左 +Z上", t_mm, "保持不动")
    print(
        "模型：前方",
        round(float(np.dot(delta_model, forward)) * 1000, 1),
        "mm 高度差",
        round(float(delta_model[2]) * 1000, 1),
        "mm 直线",
        round(float(np.linalg.norm(delta_model)) * 1000, 1),
        "mm",
    )
    print(
        "实测约束：前方",
        round(TRUE_GAP_M * 1000, 1),
        "mm 高度差 0  前向水平分量 z",
        round(float(forward[2]), 3),
    )

    left_k, left_dist = _load_camera(LEFT_K_PATH)
    lift_k, lift_dist = _load_camera(LIFT_K_PATH)
    R_lift, origin_lift, lift_source = lift_camera_pose()
    ray_lift = R_lift @ pixel_to_ray(lift_k, lift_dist, lift_uv)
    ray_cam = pixel_to_ray(left_k, left_dist, wrist_uv)
    print("升降外参", lift_source)
    print("真目标到升降射线 mm", round(_ray_distance(origin_lift, ray_lift, true_target) * 1000, 1))

    d_base = true_target - cam_origin
    d_ee = R_ee.T @ d_base
    ray_ee = T_cam2ee[:3, :3] @ ray_cam
    R_align = _rot_between(ray_ee, d_ee)
    R_new = R_align @ T_cam2ee[:3, :3]
    R_delta = T_cam2ee[:3, :3].T @ R_new
    T_new = np.array(T_cam2ee, dtype=float, copy=True)
    T_new[:3, :3] = R_new
    T_wrist = T_ee @ T_new
    ray_wrist = T_wrist[:3, :3] @ ray_cam
    point, residual, t_lift, t_wrist = closest_points_on_rays(
        origin_lift, ray_lift, cam_origin, ray_wrist
    )
    delta = point - tip
    axis_old = R_ee @ T_cam2ee[:3, 2]
    axis_new = R_ee @ R_new[:, 2]
    axis_ang = float(np.degrees(np.arccos(np.clip(np.dot(axis_old, axis_new), -1.0, 1.0))))
    print("光轴需要转的角度 deg", round(axis_ang, 2))
    print("相机系内修正 roll/pitch/yaw deg", _euler_xyz_deg(R_delta))
    print(
        "修正后交会：前方",
        round(float(np.dot(delta, forward)) * 1000, 1),
        "mm 高度差",
        round(float(delta[2]) * 1000, 1),
        "mm 直线",
        round(float(np.linalg.norm(delta)) * 1000, 1),
        "mm 残差",
        round(residual * 1000, 1),
        "mm",
    )
    print("t_lift_mm", round(t_lift * 1000, 1), "t_wrist_mm", round(t_wrist * 1000, 1))
    print("腕射线对准真目标的剩余偏差 mm", round(_ray_distance(cam_origin, ray_wrist, true_target) * 1000, 2))

    # 升降射线和爪尖同高度的交点：只依赖升降外参，不依赖腕相机朝向。
    if abs(float(ray_lift[2])) > 1e-6:
        t_plane = float((tip[2] - origin_lift[2]) / ray_lift[2])
        p_plane = origin_lift + t_plane * ray_lift
        d_plane = p_plane - tip
        print(
            "升降射线交爪尖高度面：距离",
            round(float(np.linalg.norm(d_plane)) * 1000, 1),
            "mm 前方",
            round(float(np.dot(d_plane, forward)) * 1000, 1),
            "mm t",
            round(t_plane * 1000, 1),
        )

    R0 = T_cam2ee[:3, :3]
    t_cam = T_cam2ee[:3, 3].copy()
    best = None
    for roll in np.linspace(-12, 12, 13):
        for pitch in np.linspace(-20, 20, 41):
            for yaw in np.linspace(-20, 20, 41):
                R_try = R0 @ _Rz(float(roll)) @ _Ry(float(pitch)) @ _Rx(float(yaw))
                ray_wrist = (R_ee @ R_try) @ ray_cam
                point, residual, _, _ = closest_points_on_rays(
                    origin_lift, ray_lift, cam_origin, ray_wrist
                )
                delta = point - tip
                ahead = float(np.dot(delta, forward))
                height = float(delta[2])
                dist = float(np.linalg.norm(delta))
                lateral = float(np.linalg.norm(delta - ahead * forward))
                cost = (dist - TRUE_GAP_M) ** 2 + height ** 2
                if ahead < 0:
                    cost += ahead ** 2 * 4
                cost += max(0.0, residual - 0.008) ** 2 * 4
                cost += (0.05 * lateral) ** 2
                item = (cost, float(roll), float(pitch), float(yaw), ahead, height, dist, residual, lateral)
                if best is None or item[0] < best[0]:
                    best = item
    cost, roll, pitch, yaw, ahead, height, dist, residual, lateral = best
    print(
        "搜索最优 相机系 roll/pitch/yaw",
        [round(roll, 2), round(pitch, 2), round(yaw, 2)],
        "前方",
        round(ahead * 1000, 1),
        "高度差",
        round(height * 1000, 1),
        "直线",
        round(dist * 1000, 1),
        "残差",
        round(residual * 1000, 1),
        "离前向",
        round(lateral * 1000, 1),
        "cost",
        round(cost * 1e6, 2),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
