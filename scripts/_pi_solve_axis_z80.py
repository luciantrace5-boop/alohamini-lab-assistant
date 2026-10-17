#!/usr/bin/env python3
"""80mm 平移下，用目标像素射线（不是光轴）和右半爪约束解光轴角。不写标定。"""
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
TRUE_GAP_M = 0.003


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


def _spin_about(axis: np.ndarray, deg: float) -> np.ndarray:
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    ang = np.radians(deg)
    x, y, z = a
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=float)
    return np.eye(3) + np.sin(ang) * k + (1.0 - np.cos(ang)) * (k @ k)


def _project(K, p_cam):
    z = float(p_cam[2])
    if z <= 1e-6:
        return None
    return [
        float(K[0, 0] * p_cam[0] / z + K[0, 2]),
        float(K[1, 1] * p_cam[1] / z + K[1, 2]),
    ]


def _ray_gap(origin, direction, point) -> float:
    d = direction / np.linalg.norm(direction)
    return float(np.linalg.norm(np.cross(point - origin, d)))


def _fmt_axis(axis_ee: np.ndarray) -> str:
    x, y, z = [float(v) for v in axis_ee]
    pitch_down = np.degrees(np.arctan2(-z, x))
    yaw_left = np.degrees(np.arctan2(y, np.hypot(x, z)))
    return (
        f"相对爪尖正前：俯仰 {pitch_down:+.2f}°（正=光轴朝下），"
        f"偏航 {yaw_left:+.2f}°（正=朝左）"
    )


def main() -> int:
    robot = AlohaMiniRobotModel()
    left_k, left_dist = _load_camera(LEFT_K_PATH)
    lift_k, lift_dist = _load_camera(LIFT_K_PATH)
    T_now = _load_handeye()
    t_ee = np.array([-0.100, 0.0, 0.080], dtype=float)
    y_right = float(robot.CLAW_RIGHT_TIP_Y_EE_M)

    tip, forward = robot.press_tip_pose(np.radians(Q))
    T_ee = robot.forward_kinematics(np.radians(Q))
    R_ee = T_ee[:3, :3]
    cam = T_ee[:3, 3] + R_ee @ t_ee
    fwd_h = np.array([forward[0], forward[1], 0.0])
    fwd_h = fwd_h / np.linalg.norm(fwd_h)
    true_g = tip + TRUE_GAP_M * fwd_h
    right_base = tip + R_ee @ np.array([0.0, y_right, 0.0])
    right_ee = np.array([0.0, y_right, 0.0])
    v_right = right_ee - t_ee

    ray_cam = pixel_to_ray(left_k, left_dist, WRIST_UV)
    optical = np.array([0.0, 0.0, 1.0])
    off_deg = float(np.degrees(np.arccos(np.clip(np.dot(ray_cam, optical), -1.0, 1.0))))
    R_lift, origin_lift, lift_source = lift_camera_pose()
    ray_lift = R_lift @ pixel_to_ray(lift_k, lift_dist, LIFT_UV)
    # 快照里的三维点是平移还在 70mm 时交会的，这里丢掉，用 80mm 原点重算。
    R_cur = T_now[:3, :3].copy()
    ray_cur = R_ee @ (R_cur @ ray_cam)
    pt80, res80, tl80, tw80 = closest_points_on_rays(origin_lift, ray_lift, cam, ray_cur)
    d80 = pt80 - tip
    p80 = R_cur.T @ (R_ee.T @ (pt80 - cam))
    print("丢弃 70mm 交会点。现有光轴 + 平移 80mm，沿目标像素射线重新交会：")
    print(
        "  残差",
        round(res80 * 1000, 2),
        "mm 前方",
        round(float(np.dot(d80, forward)) * 1000, 1),
        "高度差",
        round(float(d80[2]) * 1000, 1),
        "爪尖到点",
        round(float(np.linalg.norm(d80)) * 1000, 1),
    )
    print(
        "  沿像素射线",
        round(tw80 * 1000, 1),
        "mm 光轴深度",
        round(float(p80[2]) * 1000, 1),
        "mm（两者不是同一个数）",
    )
    d_ee = R_ee.T @ (true_g - cam)
    d_ee = d_ee / np.linalg.norm(d_ee)

    print("主点 cx,cy", round(float(left_k[0, 2]), 2), round(float(left_k[1, 2]), 2))
    print("目标像素", WRIST_UV, "相对主点", [round(WRIST_UV[0] - left_k[0, 2], 1), round(WRIST_UV[1] - left_k[1, 2], 1)])
    print(f"目标射线偏离光轴 {off_deg:.2f}°（这是中心像素投影，不是沿光轴）")
    print(f"右半爪在爪尖系 Y {y_right*1000:.1f} mm，相机到右半爪的向量 mm", [round(float(v)*1000, 1) for v in v_right])
    print("真目标到升降射线 mm", round(_ray_gap(origin_lift, ray_lift, true_g) * 1000, 2), "升降", lift_source)

    R_base = _rot_between(ray_cam, d_ee)
    best = None
    for deg in np.linspace(0.0, 360.0, 3601):
        R = _spin_about(d_ee, float(deg)) @ R_base
        p_right = R.T @ v_right
        p_left = R.T @ (np.zeros(3) - t_ee)
        if float(p_right[2]) <= 0 or float(p_left[2]) <= 0:
            continue
        # 右半爪落在相机竖轴上：相机系 x≈0，且在画面下方（+Y）
        cost = abs(float(p_right[0])) + (0.0 if p_right[1] > 0 else 1.0)
        if best is None or cost < best[0]:
            best = (cost, float(deg), R, p_right, p_left)
    _, roll_deg, R, p_right, p_left = best
    axis_ee = R[:, 2]
    ray_base = R_ee @ (R @ ray_cam)
    point, residual, t_lift, t_wrist = closest_points_on_rays(origin_lift, ray_lift, cam, ray_base)
    delta = point - tip
    print("--- 像素射线对准 3mm 点，滚转让右半爪落在相机 Y 轴 ---")
    print("光轴", _fmt_axis(axis_ee))
    print("光轴在爪尖系的方向", [round(float(v), 4) for v in axis_ee])
    print(
        "右半爪相机系 mm",
        [round(float(v) * 1000, 2) for v in p_right],
        "像素",
        _project(left_k, p_right),
    )
    print(
        "左尖相机系 mm",
        [round(float(v) * 1000, 2) for v in p_left],
        "像素",
        _project(left_k, p_left),
    )
    g_cam = R.T @ (R_ee.T @ (true_g - cam))
    print("真目标沿像素射线的距离 mm", round(float(np.linalg.norm(R_ee.T @ (true_g - cam))) * 1000, 1))
    print("真目标的光轴深度 mm", round(float(g_cam[2]) * 1000, 1), "相机系", [round(float(v)*1000, 1) for v in g_cam])
    print(
        "和升降射线的最近交会：残差",
        round(residual * 1000, 2),
        "mm 前方",
        round(float(np.dot(delta, forward)) * 1000, 1),
        "高度差",
        round(float(delta[2]) * 1000, 1),
        "直线",
        round(float(np.linalg.norm(delta)) * 1000, 1),
        "t_lift",
        round(t_lift * 1000, 1),
        "t_wrist",
        round(t_wrist * 1000, 1),
    )
    print("腕射线到真目标 mm", round(_ray_gap(cam, ray_base, true_g) * 1000, 3), "滚转搜索", round(roll_deg, 2))

    # 滚转仍由右半爪钉住，只搜索光轴俯仰/偏航，使两条射线残差最小。
    def orient(pitch_down_deg: float, yaw_left_deg: float):
        pitch = np.radians(pitch_down_deg)
        yaw = np.radians(yaw_left_deg)
        cp, sp = float(np.cos(pitch)), float(np.sin(pitch))
        cy, sy = float(np.cos(yaw)), float(np.sin(yaw))
        z = np.array([cp * cy, cp * sy, -sp], dtype=float)
        z = z / np.linalg.norm(z)
        # 右半爪落在相机竖轴（YZ 平面，x=0）且在画面下方（+Y）
        x = np.cross(v_right, z)
        if float(np.linalg.norm(x)) < 1e-8:
            return None
        x = x / np.linalg.norm(x)
        y = np.cross(z, x)
        return np.column_stack([x, y, z])

    search_best = None
    residual_best = None
    for pitch in np.linspace(-5.0, 55.0, 121):
        for yaw in np.linspace(-35.0, 35.0, 141):
            R_try = orient(float(pitch), float(yaw))
            if R_try is None:
                continue
            ray_b = R_ee @ (R_try @ ray_cam)
            try:
                pt, res, tl, tw = closest_points_on_rays(origin_lift, ray_lift, cam, ray_b)
            except RuntimeError:
                continue
            if tl < 0.05 or tw < 0.02:
                continue
            dlt = pt - tip
            ahead = float(np.dot(dlt, forward))
            height = float(dlt[2])
            item = (res, ahead, height, float(pitch), float(yaw), R_try, pt, tw)
            if residual_best is None or item[0] < residual_best[0]:
                residual_best = item
            cost = res ** 2 + (ahead - TRUE_GAP_M) ** 2 + height ** 2
            packed = (cost,) + item
            if search_best is None or packed[0] < search_best[0]:
                search_best = packed

    def _report(title, item):
        res, ahead, height, pitch, yaw, R_try, pt, tw = item
        p_right = R_try.T @ v_right
        p_left = R_try.T @ (np.zeros(3) - t_ee)
        print(title)
        print("光轴", _fmt_axis(R_try[:, 2]))
        print(
            "残差",
            round(res * 1000, 2),
            "mm 前方",
            round(ahead * 1000, 1),
            "高度差",
            round(height * 1000, 1),
            "爪尖到交会点",
            round(float(np.linalg.norm(pt - tip)) * 1000, 1),
            "mm 沿像素射线",
            round(tw * 1000, 1),
        )
        print(
            "右半爪像素",
            _project(left_k, p_right),
            "左尖像素",
            _project(left_k, p_left),
            "右半爪相机 x mm",
            round(float(p_right[0]) * 1000, 2),
        )

    _report("--- 只把残差做到最小（右半爪仍钉在相机竖轴）---", residual_best)
    _report("--- 残差小，同时尽量靠近前方 3mm、高度差 0 ---", search_best[1:])
    print("未写入手眼文件。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
