#!/usr/bin/env python3
"""Lift-camera-to-left-camera handoff.

升降台相机给出目标方位后，一次规划出观察位 ID1--ID4，默认一步写入目标角，
用空白帧等待到位；可选再做腕相机饲服靠近。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from gravity_compensation import ShoulderLiftCompensator
from lift_target_observer import (
    _normalize_detection,
    _vision_request,
    localize_stereo_correspondence,
    stereo_soft_gates,
)
from raise_and_wave_left_arm import GRAVITY_MODEL_PATH
from test_analytic_ibvs import (
    CAMERA_DEVICE,
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    JOINT_NAMES,
    LEFT_ARM_PORT,
    LeftArmInterface,
)
from lerobot.cerebellum.robot_model import AlohaMiniRobotModel
from target_range import TargetRangeEstimator
from vision_scene_analyzer import capture_jpeg
from visual_approach import id3_goal_delta, run_visual_approach, schedule_joint_delta

PROJECT_DIR = Path(__file__).resolve().parent


def _background_log(text: str) -> None:
    """完整数值结果只写后台日志，不刷进对话终端。"""
    path = Path(os.environ.get("LAB_QA_FULL_LOG", "/tmp/lab_qa_full.log"))
    body = text if str(text).endswith("\n") else str(text) + "\n"
    try:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(body)
    except OSError:
        pass
LIFT_K = Path.home() / ".cache/lerobot/lift_camera_intrinsics.npz"
LEFT_K = Path.home() / ".cache/lerobot/camera_intrinsics.npz"
HANDEYE = Path.home() / ".cache/lerobot/hand_eye_calibration.npz"
SAFE_LIMITS = PROJECT_DIR / "left_arm_safe_limits.json"
R_ID1_CAM = AlohaMiniRobotModel.LIFT_CAMERA_ROTATION_FROM_LEFT_ID1
P_ID1_CAM_M = AlohaMiniRobotModel.LIFT_CAMERA_POSITION_FROM_LEFT_ID1_M
POSE_JOINTS = np.array([0, 1, 2, 3], dtype=int)  # physical ID1--ID4
# 2026-10-14 用户摆定的左臂观察位。顺序 ID1,ID2,ID3,ID4,ID5,ID7,ID6。每次先整臂摆回这里。
FIXED_OBSERVE_Q_DEG = np.array(
    [10.73, 107.52, -25.23, -92.40, -3.34, 3.34, -21.27], dtype=float
)
MIN_CONFIDENCE = 0.70
MIN_MARGIN_PX = 48.0
_HAND_EYE_CACHE: np.ndarray | None = None
_LEFT_K_CACHE: np.ndarray | None = None


def target_ray(u: float, v: float) -> np.ndarray:
    if not LIFT_K.exists():
        raise RuntimeError(f"缺少升降台相机内参：{LIFT_K}")
    data = np.load(LIFT_K)
    K = np.asarray(data["K"], float)
    dist = np.asarray(data["dist"], float)
    ray = cv2.undistortPoints(np.array([[[u, v]]], np.float32), K, dist)[0, 0]
    return np.array([ray[0], ray[1], 1.0], float) / np.linalg.norm([ray[0], ray[1], 1.0])


def clamp_plan(q: np.ndarray, limits, phase: str) -> np.ndarray:
    """Keep a planned pose within calibrated servo ranges; never silently clip."""
    result = np.asarray(q, dtype=float).copy()
    for index in POSE_JOINTS:
        lo, hi = limits[index]
        if result[index] < lo or result[index] > hi:
            raise RuntimeError(
                f"{phase} 的 ID{index + 1}={result[index]:.1f}° 超出校准行程 [{lo:.1f}, {hi:.1f}]°"
            )
    return result


def prepare_hold_pose(
    q: np.ndarray, limits, max_out_of_range_deg: float = 3.0
) -> tuple[np.ndarray, list[str]]:
    """Clip a measured pose into calibrated limits for torque lock.

    ``lock_current_pose`` refuses any out-of-range reading. After free motion the
    wrist can sit 0.5–1° past the soft limit (e.g. -92.5° vs -92.1°). Recover by
    locking to the nearest in-range hold target so torque pulls it back in.
    Large excursions still raise.
    """
    measured = np.asarray(q, dtype=float).copy()
    hold = measured.copy()
    notes: list[str] = []
    hard: list[str] = []
    for index, (lo, hi) in enumerate(limits):
        value = float(measured[index])
        if value < lo:
            hold[index] = lo
            msg = f"ID{index + 1}={value:.1f}° < {lo:.1f}°"
            if lo - value > max_out_of_range_deg:
                hard.append(msg)
            else:
                notes.append(msg + f" → 先锁到 {lo:.1f}°")
        elif value > hi:
            hold[index] = hi
            msg = f"ID{index + 1}={value:.1f}° > {hi:.1f}°"
            if value - hi > max_out_of_range_deg:
                hard.append(msg)
            else:
                notes.append(msg + f" → 先锁到 {hi:.1f}°")
    if hard:
        raise RuntimeError(
            "当前姿态明显超出校准行程，请扶稳后手动收回再试: " + "; ".join(hard)
        )
    return hold, notes


def load_seed_pose(kind: str) -> np.ndarray:
    """Dry-run / offline planning seed. Prefer taught home over all-zero."""
    if kind == "zero":
        return np.zeros(7)
    if kind == "home":
        if not SAFE_LIMITS.exists():
            print(f"警告：缺少 {SAFE_LIMITS}，dry-run 改用零位种子。", file=sys.stderr)
            return np.zeros(7)
        raw = json.loads(SAFE_LIMITS.read_text(encoding="utf-8"))
        poses = {item["name"]: item["joint_degrees"] for item in raw.get("taught_safe_poses", [])}
        if "home" not in poses:
            raise RuntimeError(f"{SAFE_LIMITS} 中没有 home 姿态")
        return np.array([float(poses["home"][name]) for name in JOINT_NAMES], dtype=float)
    path = Path(kind)
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "joint_degrees" in data:
        data = data["joint_degrees"]
    if isinstance(data, dict):
        return np.array([float(data[name]) for name in JOINT_NAMES], dtype=float)
    arr = np.asarray(data, dtype=float).reshape(-1)
    if arr.size < 7:
        raise RuntimeError(f"种子姿态长度不足 7：{path}")
    return arr[:7].copy()


def _load_handeye() -> np.ndarray:
    global _HAND_EYE_CACHE
    if _HAND_EYE_CACHE is None:
        if not HANDEYE.exists():
            raise RuntimeError(f"缺少左臂手眼外参：{HANDEYE}")
        _HAND_EYE_CACHE = np.asarray(np.load(HANDEYE)["T_cam2ee"], dtype=float)
    return _HAND_EYE_CACHE


def _load_left_k() -> np.ndarray:
    global _LEFT_K_CACHE
    if _LEFT_K_CACHE is None:
        if not LEFT_K.exists():
            raise RuntimeError(f"缺少左腕相机内参：{LEFT_K}")
        _LEFT_K_CACHE = np.asarray(np.load(LEFT_K)["K"], dtype=float)
    return _LEFT_K_CACHE


def _wrist_camera_pose(q_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (camera_position_id1, optical_axis_id1). Optical axis is camera +Z."""
    robot = AlohaMiniRobotModel()
    T = robot.forward_kinematics(np.radians(q_deg)) @ _load_handeye()
    return T[:3, 3].copy(), T[:3, 2].copy()


def _left_camera_projection(
    q_deg: np.ndarray, target_id1: np.ndarray
) -> tuple[float, float, float, float]:
    """Return predicted (u, v, depth, distance) of target in wrist camera."""
    K = _load_left_k()
    robot = AlohaMiniRobotModel()
    T_id1_cam = robot.forward_kinematics(np.radians(q_deg)) @ _load_handeye()
    p_cam = np.linalg.inv(T_id1_cam) @ np.append(target_id1, 1.0)
    if p_cam[2] <= 1e-6:
        return float("nan"), float("nan"), float(p_cam[2]), float("inf")
    projected = K @ p_cam[:3]
    return (
        float(projected[0] / projected[2]),
        float(projected[1] / projected[2]),
        float(p_cam[2]),
        float(np.linalg.norm(p_cam[:3])),
    )


def locked_target_from_lift(
    u: float, v: float, nominal_range_m: float
) -> tuple[np.ndarray, np.ndarray, str]:
    """升降台标定外参 + 画面锁定点，沿射线放到名义距离。保留射线高度，不压到 z=0。"""
    from target_range import lift_camera_pose

    rotation, origin, tag = lift_camera_pose()
    ray = rotation @ target_ray(float(u), float(v))
    ray = ray / max(float(np.linalg.norm(ray)), 1e-9)
    point = np.asarray(origin, dtype=float) + float(nominal_range_m) * ray
    return point, ray, tag


def _candidate_values(lo: float, hi: float, current: float, count: int = 15) -> np.ndarray:
    if hi <= lo:
        return np.array([float(np.clip(current, lo, hi))], dtype=float)
    values = np.linspace(lo, hi, count)
    return np.unique(np.append(values, np.clip(current, lo, hi)))


def select_preferred_pose(
    current: np.ndarray,
    target_id1: np.ndarray,
    limits,
    phase: str,
    width: int,
    height: int,
    args,
) -> tuple[np.ndarray, float, dict]:
    """Choose an ID1--ID4 pose where the wrist camera can see the target.

    Observation prioritizes a near-horizontal forward camera (like the lift view) and
    tightly limits ID4 downward motion. Approach may tip down to get closer for IBVS.
    ID5 / ID7 / gripper stay unchanged.
    """
    current = np.asarray(current, dtype=float)
    # 方位应对准「相机指向目标的射线」，不要用假定距离外推点相对 ID1 原点的角
    # （相机不在 ID1 原点，近场名义距离一错，ID1 会偏）
    delta = np.asarray(target_id1, dtype=float).reshape(3) - np.asarray(P_ID1_CAM_M, dtype=float).reshape(3)
    if float(np.linalg.norm(delta[:2])) < 1e-6:
        delta = np.asarray(target_id1, dtype=float).reshape(3)
    bearing = float(-np.degrees(np.arctan2(delta[1], delta[0])))
    bearing = float(np.clip(bearing, limits[0][0] + 2.0, limits[0][1] - 2.0))

    if phase == "observation":
        plan_target = _observation_target(target_id1, args.observe_target_z_m)
        # Absolute level preference for ID4 (more negative ≈ palm/camera up / level).
        # Do NOT lock to the current ID4: after a failed look-down run the arm may
        # start at ~-64°, and a relative window would keep staring at the floor.
        level = float(args.observe_id4_level_deg)
        q4_lo = limits[3][0] + 2.0
        q4_hi = min(limits[3][1] - 2.0, level + args.observe_max_id4_down_deg)
        if q4_hi < q4_lo:
            q4_lo, q4_hi = q4_hi, q4_lo
        q2_lo = limits[1][0] + 2.0
        q2_hi = limits[1][1] - 2.0
        q3_lo = limits[2][0] + 2.0
        q3_hi = limits[2][1] - 2.0
        reference = current.copy()
        reference[0] = bearing
        reference[1] = np.clip(current[1] - args.observe_id2_lift_deg, q2_lo, q2_hi)
        # ID3 越大越靠后。后缩才给后面的 ID3− 前推留行程。
        reference[2] = np.clip(current[2] + args.observe_id3_retract_deg, q3_lo, q3_hi)
        reference[3] = float(np.clip(level, q4_lo, q4_hi))
    else:
        plan_target = np.asarray(target_id1, dtype=float)
        q2_lo, q2_hi = limits[1][0] + 2.0, limits[1][1] - 2.0
        q3_lo, q3_hi = limits[2][0] + 2.0, limits[2][1] - 2.0
        q4_lo, q4_hi = limits[3][0] + 2.0, limits[3][1] - 2.0
        reference = current.copy()
        reference[0] = bearing
        reference[1] = np.clip(current[1] + args.approach_id2_down_deg, q2_lo, q2_hi)
        reference[2] = np.clip(current[2] + args.approach_id3_forward_deg, q3_lo, q3_hi)
        reference[3] = np.clip(current[3] + args.approach_id4_down_deg, q4_lo, q4_hi)

    q2_values = _candidate_values(q2_lo, q2_hi, current[1])
    q3_values = _candidate_values(q3_lo, q3_hi, current[2])
    q4_values = _candidate_values(q4_lo, q4_hi, current[3], count=9 if phase == "observation" else 15)

    center = np.array([width / 2.0, height / 2.0])
    span = np.array(
        [
            max(q2_hi - q2_lo, 1.0),
            max(q3_hi - q3_lo, 1.0),
            max(q4_hi - q4_lo, 1.0),
        ]
    )
    best = None
    visible_count = 0
    for q2 in q2_values:
        for q3 in q3_values:
            for q4 in q4_values:
                q = current.copy()
                q[:4] = [bearing, q2, q3, q4]
                u, v, depth, distance = _left_camera_projection(q, plan_target)
                if not np.isfinite(u) or depth <= 0:
                    continue
                margin = min(u, width - u, v, height - v)
                if margin < MIN_MARGIN_PX:
                    continue
                visible_count += 1
                centrality = float(np.linalg.norm(np.array([u, v]) - center))
                _, optical = _wrist_camera_pose(q)
                # optical_z < 0 looks down; optical_x ≈ 1 looks forward.
                pitch_down_deg = float(np.degrees(np.arcsin(np.clip(-optical[2], -1.0, 1.0))))
                forward = float(optical[0])
                normalized_deviation = np.array(
                    [
                        (q2 - reference[1]) / span[0],
                        (q3 - reference[2]) / span[1],
                        (q4 - reference[3]) / span[2],
                    ]
                )
                posture_cost = float(np.dot([2.0, 1.0, 3.0], normalized_deviation**2))
                if phase == "observation":
                    # Match lift-camera style: nearly level forward view.
                    level_cost = 0.08 * max(0.0, pitch_down_deg) ** 2 + 4.0 * max(0.0, 0.85 - forward) ** 2
                    id4_level_cost = 0.02 * (q4 - reference[3]) ** 2
                    # Extra penalty only for going more downward than the absolute level band.
                    id4_down = max(0.0, q4 - (level + args.observe_max_id4_down_deg))
                    id4_cost = 0.25 * id4_down**2 + id4_level_cost
                    # 前伸吃掉按压行程；ID4 不够负就还没抬起来。
                    id3_forward = max(0.0, float(current[2]) - float(q3))
                    id3_short = max(0.0, float(reference[2]) - float(q3))
                    id4_not_up = max(0.0, float(q4) - float(reference[3]))
                    room_cost = (
                        0.006 * id3_forward**2
                        + 0.0008 * id3_short**2
                        + 0.004 * id4_not_up**2
                    )
                    score = (
                        0.0015 * margin
                        - 0.0008 * centrality
                        - posture_cost
                        - level_cost
                        - id4_cost
                        - room_cost
                    )
                else:
                    direction_bonus = 0.1 * float(
                        max(0.0, q2 - current[1]) / span[0]
                        + max(0.0, q3 - current[2]) / span[1]
                        + max(0.0, q4 - current[3]) / span[2]
                    )
                    score = (
                        1.2 / max(distance, 0.05)
                        + 0.002 * margin
                        - 0.001 * centrality
                        - posture_cost
                        + direction_bonus
                    )
                candidate = (
                    score,
                    q,
                    {
                        "predicted_pixel": [u, v],
                        "predicted_margin_px": margin,
                        "predicted_depth_m": depth,
                        "predicted_distance_m": distance,
                        "selection_score": score,
                        "plan_target_id1_m": plan_target.tolist(),
                        "optical_axis_id1": optical.tolist(),
                        "camera_pitch_down_deg": pitch_down_deg,
                        "posture_reference_id2_to_id4_deg": reference[1:4].tolist(),
                        "id4_search_deg": [q4_lo, q4_hi],
                        "visible_candidates": visible_count,
                    },
                )
                if best is None or candidate[0] > best[0]:
                    best = candidate
    if best is None:
        raise RuntimeError(
            f"没有找到目标位于左腕预测画面内的 {phase} 候选姿态 "
            f"(bearing={bearing:.1f}°, plan_target={np.round(plan_target, 3).tolist()}, "
            f"ID4范围=[{q4_lo:.1f},{q4_hi:.1f}])"
        )
    best[2]["visible_candidates"] = visible_count
    return best[1], bearing, best[2]


def bearing_from_lift_ray(ray_id1: np.ndarray) -> float:
    """只用射线水平方位作 ID1 种子角（与假定距离无关）。"""
    ray = np.asarray(ray_id1, dtype=float).reshape(3)
    return float(-np.degrees(np.arctan2(ray[1], ray[0])))


def bearing_band_from_ray(
    ray_id1: np.ndarray,
    *,
    cam_pos_id1: np.ndarray,
    near_m: float = 0.12,
    far_m: float = 0.70,
) -> tuple[float, float, float]:
    """在近/远两种假定距离下，估计目标相对 ID1 原点的方位区间。

    返回 (seed_deg, lo_deg, hi_deg)。seed 用射线方位；lo/hi 覆盖近场畸变。
    """
    ray = np.asarray(ray_id1, dtype=float).reshape(3)
    cam = np.asarray(cam_pos_id1, dtype=float).reshape(3)
    seed = bearing_from_lift_ray(ray)
    angles = [seed]
    for dist in (near_m, far_m, 0.5 * (near_m + far_m)):
        p = cam + float(dist) * ray
        angles.append(float(-np.degrees(np.arctan2(p[1], p[0]))))
    return seed, float(min(angles)), float(max(angles))


def lift_bbox_near_field(bbox_px: list | None, width: int, height: int) -> bool:
    """升降画面里目标框太大 → 多半过近，距离名义值不可信。"""
    if not bbox_px or len(bbox_px) < 4 or width <= 0 or height <= 0:
        return False
    bw = abs(float(bbox_px[2]) - float(bbox_px[0]))
    bh = abs(float(bbox_px[3]) - float(bbox_px[1]))
    return (bw / width) >= 0.28 or (bh / height) >= 0.35 or (bw * bh) / (width * height) >= 0.12


def _optical_pitch_down_deg(q_deg: np.ndarray) -> float:
    """光轴相对水平的下倾角（度）。0=水平；正=向下看。"""
    _, optical = _wrist_camera_pose(q_deg)
    return float(np.degrees(np.arcsin(np.clip(-float(optical[2]), -1.0, 1.0))))


def _optical_forward_x(q_deg: np.ndarray) -> float:
    _, optical = _wrist_camera_pose(q_deg)
    return float(optical[0])


def solve_level_observe_pose(
    bearing_deg: float,
    current: np.ndarray,
    limits,
    *,
    pitch_down_target_deg: float = 15.0,
    pitch_tol_deg: float = 10.0,
    retract_extra_deg: float = 70.0,
    max_pitch_deg: float | None = None,
) -> tuple[np.ndarray, dict]:
    """起点姿态：光轴斜向下约 pitch_down_target（默认 15°±tol），并尽量靠后少前伸。

    俯仰优先用 ID4（可抬腕）；ID2 尽量贴近当前，不给大行程。
    ID3 越大越靠后。俯仰只在这一步约束；后续扫视/粗饲进不再锁俯仰。
    ``max_pitch_deg`` 保留兼容：若传入则当作 tol（旧调用）。
    """
    if max_pitch_deg is not None:
        pitch_tol_deg = float(max_pitch_deg)
    target_pitch = float(pitch_down_target_deg)
    tol = float(pitch_tol_deg)
    pitch_lo, pitch_hi = target_pitch - tol, target_pitch + tol
    bearing = float(np.clip(bearing_deg, limits[0][0] + 2.0, limits[0][1] - 2.0))
    q2_now = float(current[1])
    # ID2 只在当前附近小搜；俯仰主要靠 ID4
    q2_lo = float(np.clip(q2_now - 6.0, limits[1][0] + 2.0, limits[1][1] - 2.0))
    q2_hi = float(np.clip(q2_now + 6.0, limits[1][0] + 2.0, limits[1][1] - 2.0))
    if q2_hi < q2_lo:
        q2_lo, q2_hi = q2_hi, q2_lo
    q2_vals = np.unique(
        np.clip(
            np.concatenate(([q2_now], np.linspace(q2_lo, q2_hi, 5))),
            limits[1][0] + 2.0,
            limits[1][1] - 2.0,
        )
    )
    q3_vals = np.linspace(limits[2][0] + 4.0, limits[2][1] - 4.0, 15)
    # ID4 密搜：负向抬爪尖，用腕角凑斜下俯仰
    q4_vals = np.linspace(limits[3][0] + 2.0, limits[3][1] - 2.0, 33)
    # ID3+ = 靠后；默认尽量靠后，避免观察段前伸
    q3_front = float(limits[2][0] + 4.0)
    q3_back_max = float(limits[2][1] - 4.0)
    q3_back_pref = float(np.clip(q3_front + retract_extra_deg, q3_front, q3_back_max))
    q3_min_allowed = float(
        np.clip(q3_front + max(25.0, retract_extra_deg * 0.45), q3_front, q3_back_max)
    )
    best = None
    for q2 in q2_vals:
        for q3 in q3_vals:
            if float(q3) < q3_min_allowed - 1e-6:
                continue
            for q4 in q4_vals:
                q = np.asarray(current, dtype=float).copy()
                q[0], q[1], q[2], q[3] = bearing, float(q2), float(q3), float(q4)
                pitch = _optical_pitch_down_deg(q)
                if pitch < pitch_lo or pitch > pitch_hi:
                    continue
                fwd = _optical_forward_x(q)
                if fwd < 0.55:
                    continue
                pitch_cost = ((pitch - target_pitch) / max(tol, 1.0)) ** 2
                retract_cost = ((q3 - q3_back_pref) / 40.0) ** 2
                id2_cost = ((float(q2) - q2_now) / 6.0) ** 2
                # 俯仰 + 靠后；重罚动 ID2；fwd 很弱
                score = -3.0 * pitch_cost - 2.0 * retract_cost - 2.5 * id2_cost + 0.1 * fwd
                if best is None or score > best[0]:
                    best = (score, q.copy(), pitch, fwd)
    if best is None:
        raise RuntimeError(
            f"找不到斜下观察姿态（ID1={bearing:.1f}°，"
            f"pitch∈[{pitch_lo:.0f},{pitch_hi:.0f}]°，优先 ID4、少动 ID2）"
        )
    meta = {
        "mode": "look_down_yaw",
        "bearing_deg": bearing,
        "pitch_down_deg": best[2],
        "pitch_down_target_deg": target_pitch,
        "pitch_tol_deg": tol,
        "optical_forward_x": best[3],
        "retract_extra_deg": retract_extra_deg,
        "q3_min_allowed": q3_min_allowed,
        "id2_prefer_current": q2_now,
    }
    return best[1], meta


def _retune_id4_for_level(
    q: np.ndarray,
    limits,
    *,
    pitch_down_target_deg: float = 15.0,
    pitch_tol_deg: float = 10.0,
    allow_id2_nudge_deg: float = 2.0,
    max_pitch_deg: float | None = None,
) -> np.ndarray:
    """仅起点用：优先只调 ID4 收到斜下俯仰；ID2 默认几乎不动。"""
    if max_pitch_deg is not None:
        pitch_tol_deg = float(max_pitch_deg)
    target_pitch = float(pitch_down_target_deg)
    tol = float(pitch_tol_deg)
    q = np.asarray(q, dtype=float).copy()
    id2_anchor = float(q[1])
    best = (
        abs(_optical_pitch_down_deg(q) - target_pitch),
        0.0,
        float(q[1]),
        float(q[3]),
    )
    # 先只搜 ID4；不够再允许极小 ID2
    id2_vals = [0.0]
    if allow_id2_nudge_deg > 0:
        id2_vals.extend(
            float(v)
            for v in np.linspace(-allow_id2_nudge_deg, allow_id2_nudge_deg, 5)
            if abs(v) > 1e-6
        )
    for dq2 in id2_vals:
        id2 = float(np.clip(id2_anchor + dq2, limits[1][0] + 2.0, limits[1][1] - 2.0))
        for q4 in np.linspace(limits[3][0] + 2.0, limits[3][1] - 2.0, 49):
            trial = q.copy()
            trial[1] = id2
            trial[3] = float(q4)
            if _optical_forward_x(trial) <= 0.55:
                continue
            err = abs(_optical_pitch_down_deg(trial) - target_pitch)
            # 同等俯仰时：少动 ID2 远优于动 ID2；允许抬 ID4
            score = err + 0.35 * abs(dq2)
            if score < best[0] + 0.35 * best[1]:
                best = (err, abs(dq2), id2, float(q4))
    q[1], q[3] = best[2], best[3]
    pitch = _optical_pitch_down_deg(q)
    if pitch < target_pitch - tol - 2.0 or pitch > target_pitch + tol + 2.0:
        raise RuntimeError(
            f"无法主要靠 ID4 收到斜下俯仰（pitch={pitch:.1f}°，目标 {target_pitch:.0f}±{tol:.0f}°）"
        )
    if abs(pitch - target_pitch) > tol:
        print(
            f"   警告：起点俯仰 pitch={pitch:.2f}°（目标 {target_pitch:.0f}±{tol:.0f}°，仍继续）",
            flush=True,
        )
    return q


def center_target_level(
    arm: LeftArmInterface,
    *,
    target: str,
    left_device: str,
    width: int,
    height: int,
    debug_dir: Path,
    max_steps: int = 3,
    settle_s: float = 0.35,
    min_conf: float = MIN_CONFIDENCE,
    gain_u_deg_per_px: float = 0.03,
    arrive_px: float = 80.0,
    max_step_id1_deg: float = 4.0,
    **_ignored,
) -> tuple[np.ndarray, dict, dict]:
    """粗饲进：只小幅纠 ID1 左右；不动 ID3（禁止前伸），不管俯仰。看到即可。"""
    limits = arm.joint_limits
    steps: list[dict] = []
    q_now = arm.get_joint_positions().astype(float)
    id3_hold = float(q_now[2])
    last_good: dict = {}
    last_jpeg = b""
    for i in range(max_steps):
        jpeg, det = _detect(left_device, target, width, height)
        if not det.get("found") or float(det.get("confidence") or 0) < min_conf:
            steps.append({"step": i, "found": False, "reason": det.get("reason")})
            break
        last_good = det
        last_jpeg = jpeg
        cx, cy = [float(v) for v in det["pixel_center"]]
        err_u = cx - 0.5 * width
        err_v = cy - 0.5 * height
        pitch0 = _optical_pitch_down_deg(q_now)
        steps.append(
            {
                "step": i,
                "found": True,
                "uv": [cx, cy],
                "err_px": [err_u, err_v],
                "pitch_down_deg": pitch0,
                "confidence": float(det.get("confidence") or 0),
            }
        )
        print(
            f"   粗饲进{i+1}: uv=({cx:.0f},{cy:.0f}) err=({err_u:+.0f},{err_v:+.0f}) "
            f"pitch={pitch0:.2f}° conf={det.get('confidence')}（不前伸）"
        )
        if abs(err_u) <= arrive_px:
            _save_detection_image(jpeg, det, debug_dir / "left_after_observe.jpg")
            return q_now, det, {"mode": "coarse_yaw_center", "steps": steps, "arrived": True}
        # 限幅按期望实测。这里不封顶，每步走剩余误差的一半，太小则抬到 1.5°。
        goal = arm.get_joint_goals().astype(float)
        d_id1 = float(schedule_joint_delta(np.array([-gain_u_deg_per_px * err_u]), min_deg=1.5)[0])
        goal[0] = float(np.clip(float(q_now[0]) + d_id1, limits[0][0] + 2.0, limits[0][1] - 2.0))
        goal[2] = id3_hold  # 死锁 ID3，禁止前伸
        goal = clamp_plan(goal, limits, "粗饲进")
        move_coordinated(arm, q_now, goal, f"粗饲进步{i+1}")
        time.sleep(settle_s)
        q_now = arm.get_joint_positions().astype(float)
        q_now[2] = id3_hold
    if last_good.get("found"):
        _save_detection_image(last_jpeg, last_good, debug_dir / "left_after_observe.jpg")
        return q_now, last_good, {
            "mode": "coarse_yaw_center",
            "steps": steps,
            "arrived": False,
            "kept_last_good": True,
            "note": "已看到目标，粗饲进即可；精对准交给底盘/靠近",
        }
    jpeg, det = _detect(left_device, target, width, height)
    if det.get("found"):
        _save_detection_image(jpeg, det, debug_dir / "left_after_observe.jpg")
    return q_now, det, {"mode": "coarse_yaw_center", "steps": steps, "arrived": False}


def center_target_wrist_id7(
    arm: LeftArmInterface,
    *,
    target: str,
    left_device: str,
    width: int,
    height: int,
    debug_dir: Path,
    max_steps: int = 24,
    settle_s: float = 0.35,
    min_conf: float = MIN_CONFIDENCE,
    gain_u_id7: float = 0.045,
    gain_v_id4: float = 0.035,
    arrive_u_px: float = 70.0,
    arrive_v_px: float = 90.0,
    max_step_id7_deg: float = 18.0,
    max_step_id4_deg: float = 15.0,
) -> tuple[np.ndarray, dict, dict]:
    """腕相机轻居中：收到位为止。单步走完这一帧的角误差，上限 ID7 18°、ID4 15°。"""
    steps: list[dict] = []
    q_now = arm.get_joint_positions().astype(float)
    last_good: dict = {}
    last_jpeg = b""

    def _step_deg(raw: float, limit: float) -> float:
        raw = float(raw)
        if abs(raw) <= 6.0:
            return raw
        return float(np.clip(raw, -float(limit), float(limit)))

    print(
        f"   腕轻居中：目标={target!r} 直到居中 "
        f"（单步上限 ID7 {max_step_id7_deg:.0f}° / ID4 {max_step_id4_deg:.0f}°，"
        f"阈值 {arrive_u_px:.0f}/{arrive_v_px:.0f}px）",
        flush=True,
    )
    for i in range(max_steps):
        jpeg, det = _detect(left_device, target, width, height)
        if not det.get("found") or float(det.get("confidence") or 0) < min_conf:
            steps.append({"step": i, "found": False, "reason": det.get("reason")})
            break
        last_good = det
        last_jpeg = jpeg
        cx, cy = [float(v) for v in det["pixel_center"]]
        err_u = cx - 0.5 * width
        err_v = cy - 0.5 * height
        steps.append(
            {
                "step": i,
                "found": True,
                "uv": [cx, cy],
                "err_px": [err_u, err_v],
                "id7_deg": float(q_now[5]),
                "id4_deg": float(q_now[3]),
                "confidence": float(det.get("confidence") or 0),
            }
        )
        print(
            f"   腕居中{i+1}: uv=({cx:.0f},{cy:.0f}) err=({err_u:+.0f},{err_v:+.0f}) "
            f"ID7={q_now[5]:.1f}° ID4={q_now[3]:.1f}° conf={det.get('confidence')}",
            flush=True,
        )
        if abs(err_u) <= arrive_u_px and abs(err_v) <= arrive_v_px:
            _save_detection_image(jpeg, det, debug_dir / "left_after_observe.jpg")
            return q_now, det, {
                "mode": "wrist_id7_id4_center",
                "steps": steps,
                "arrived": True,
            }
        # ID7 增大=向右挥。目标在画面左侧（err_u<0）应减小 ID7。
        # 这一帧的角误差一次走完，单步不超过提高后的上限。
        d_id7 = _step_deg(gain_u_id7 * err_u, max_step_id7_deg)
        # 图像 y 向下为正：目标偏下 → ID4+（低头）；偏上 → ID4−（抬尖）
        d_id4 = _step_deg(gain_v_id4 * err_v, max_step_id4_deg)
        d_id3 = 0.0
        id4_floor = float(arm.joint_limits[3][0]) + 2.0
        # ID4 已贴下限仍要抬尖：期望实测交给 ID3，命令再按阻力表放大。
        if d_id4 < -0.35 and float(q_now[3]) <= id4_floor + 1.0:
            d_id3 = d_id4
            d_id4 = 0.0
        if abs(d_id7) < 0.35 and abs(d_id4) < 0.35 and abs(d_id3) < 0.35:
            _save_detection_image(jpeg, det, debug_dir / "left_after_observe.jpg")
            return q_now, det, {
                "mode": "wrist_id7_id4_center",
                "steps": steps,
                "arrived": True,
                "note": "步长过小，视为已居中",
            }
        steps[-1]["d_id7_deg"] = d_id7
        steps[-1]["d_id4_deg"] = d_id4
        steps[-1]["d_id3_deg"] = d_id3
        if abs(d_id3) >= 0.35:
            print(
                f"   腕居中{i+1} ID4={q_now[3]:.1f}° 已到下限，"
                f"ID3 微动 {d_id3:+.1f}°，ID7 {d_id7:+.1f}°（冻结 ID1/ID2）",
                flush=True,
            )
        else:
            print(
                f"   腕居中{i+1} 只动 ID7 {d_id7:+.1f}°、ID4 {d_id4:+.1f}°"
                f"（冻结 ID1/ID2/ID3）",
                flush=True,
            )
        if abs(d_id7) >= 0.35:
            q_now = _move_id7_deg(arm, float(q_now[5]) + d_id7, settle_s=settle_s)
        if abs(d_id3) >= 0.35:
            q_now = _move_id3_delta(arm, d_id3, settle_s=settle_s)
        elif abs(d_id4) >= 0.35:
            q_now = _move_id4_delta(arm, d_id4, settle_s=settle_s)
    if last_good.get("found"):
        _save_detection_image(last_jpeg, last_good, debug_dir / "left_after_observe.jpg")
        return q_now, last_good, {
            "mode": "wrist_id7_id4_center",
            "steps": steps,
            "arrived": False,
            "kept_last_good": True,
        }
    jpeg, det = _detect(left_device, target, width, height)
    if det.get("found"):
        _save_detection_image(jpeg, det, debug_dir / "left_after_observe.jpg")
    return q_now, det, {"mode": "wrist_id7_id4_center", "steps": steps, "arrived": False}


def observe_by_level_yaw_sweep(
    arm: LeftArmInterface,
    *,
    target: str,
    bearing_deg: float,
    left_device: str,
    width: int,
    height: int,
    debug_dir: Path,
    settle_s: float = 0.45,
    min_conf: float = MIN_CONFIDENCE,
    bearing_lo_deg: float | None = None,
    bearing_hi_deg: float | None = None,
    id1_step_deg: float = 6.0,
    pitch_down_target_deg: float = 15.0,
    pitch_tol_deg: float = 10.0,
    retract_extra_deg: float = 70.0,
    max_pitch_deg: float | None = None,
) -> tuple[np.ndarray, dict, dict]:
    """起点斜下 15°±10° 且靠后；只左右扫 ID1；看到后粗纠左右（不前伸、不再锁俯仰）。"""
    if max_pitch_deg is not None:
        pitch_tol_deg = float(max_pitch_deg)
    limits = arm.joint_limits
    measured = arm.get_joint_positions().astype(float)
    current, _ = prepare_hold_pose(measured, limits)
    seed_bearing = float(np.clip(bearing_deg, limits[0][0] + 2.0, limits[0][1] - 2.0))
    lo = seed_bearing if bearing_lo_deg is None else float(bearing_lo_deg)
    hi = seed_bearing if bearing_hi_deg is None else float(bearing_hi_deg)
    if hi < lo:
        lo, hi = hi, lo
    if hi - lo < 8.0:
        lo -= 8.0
        hi += 8.0
    lo = float(np.clip(lo, limits[0][0] + 2.0, limits[0][1] - 2.0))
    hi = float(np.clip(hi, limits[0][0] + 2.0, limits[0][1] - 2.0))
    if hi < lo:
        lo, hi = hi, lo

    base, base_meta = solve_level_observe_pose(
        seed_bearing,
        current,
        limits,
        pitch_down_target_deg=pitch_down_target_deg,
        pitch_tol_deg=pitch_tol_deg,
        retract_extra_deg=retract_extra_deg,
    )
    bearings: list[float] = [seed_bearing]
    delta = abs(id1_step_deg)
    k = 1
    while True:
        left = seed_bearing - k * delta
        right = seed_bearing + k * delta
        added = False
        if left >= lo - 1e-6:
            bearings.append(float(np.clip(left, lo, hi)))
            added = True
        if right <= hi + 1e-6:
            bearings.append(float(np.clip(right, lo, hi)))
            added = True
        if not added:
            break
        k += 1
        if k > 30:
            break
    uniq: list[float] = []
    for b in bearings:
        b = float(np.clip(b, lo, hi))
        if not uniq or abs(b - uniq[-1]) > 0.5:
            uniq.append(b)
    bearings = uniq

    print(
        f"   斜下左右扫视：种子ID1={seed_bearing:.1f}° 带[{lo:.1f},{hi:.1f}]° "
        f"共{len(bearings)}个方位；pitch目标={pitch_down_target_deg:.0f}±{pitch_tol_deg:.0f}°；靠后 "
        f"ID2/3/4={base[1]:.1f}/{base[2]:.1f}/{base[3]:.1f}° "
        f"(pitch={base_meta['pitch_down_deg']:.2f}°)"
    )
    arm.lock_current_pose(current)
    move_coordinated(arm, current, clamp_plan(base, limits, "斜下观察起点"), "斜下观察起点")
    time.sleep(settle_s)
    q_now = arm.get_joint_positions().astype(float)
    pitch_start = _optical_pitch_down_deg(q_now)
    pitch_lo = pitch_down_target_deg - pitch_tol_deg
    pitch_hi = pitch_down_target_deg + pitch_tol_deg
    if pitch_start < pitch_lo - 2.0 or pitch_start > pitch_hi + 2.0:
        # 仅起点一次：把俯仰拉回目标带
        q_fix = _retune_id4_for_level(
            q_now,
            limits,
            pitch_down_target_deg=pitch_down_target_deg,
            pitch_tol_deg=pitch_tol_deg,
        )
        q_fix[2] = float(q_now[2])  # 不借 ID3 前伸
        move_coordinated(
            arm,
            arm.get_joint_positions().astype(float),
            clamp_plan(q_fix, limits, "起点锁俯仰"),
            "起点锁俯仰",
        )
        q_now = arm.get_joint_positions().astype(float)

    id2_hold, id3_hold, id4_hold = float(q_now[1]), float(q_now[2]), float(q_now[3])
    steps: list[dict] = []
    found_det: dict | None = None
    found_jpeg = b""
    for bearing in bearings:
        goal = q_now.copy()
        goal[0] = bearing
        goal[1], goal[2], goal[3] = id2_hold, id3_hold, id4_hold  # 只转 ID1
        goal = clamp_plan(goal, limits, "斜下扫视方位")
        if abs(float(bearing) - float(q_now[0])) > 0.4:
            move_coordinated(arm, q_now, goal, f"斜下扫视 ID1={bearing:.1f}°")
            time.sleep(settle_s)
            q_now = arm.get_joint_positions().astype(float)
            # 保持 ID2/3/4 不因耦合漂移而前伸：以 hold 为目标再对齐一次太重，只记录
        pitch = _optical_pitch_down_deg(q_now)
        jpeg, det = _detect(left_device, target, width, height)
        step = {
            "id1_deg": bearing,
            "q_deg": q_now.tolist(),
            "pitch_down_deg": pitch,
            "found": bool(det.get("found")),
            "confidence": float(det.get("confidence") or 0.0),
            "bbox_px": det.get("bbox_px"),
            "reason": det.get("reason"),
        }
        steps.append(step)
        print(
            f"   斜下扫视 ID1={bearing:.1f}° pitch={pitch:.2f}° "
            f"found={det.get('found')} conf={det.get('confidence')}"
        )
        if det.get("found") and float(det.get("confidence") or 0) >= min_conf:
            found_det = det
            found_jpeg = jpeg
            break

    meta: dict = {
        "mode": "look_down_yaw_sweep",
        "bearing_seed_deg": seed_bearing,
        "bearing_band_deg": [lo, hi],
        "base_pose": base_meta,
        "yaw_steps": steps,
        "pitch_down_target_deg": pitch_down_target_deg,
        "pitch_tol_deg": pitch_tol_deg,
    }
    if found_det is None:
        jpeg, det = _detect(left_device, target, width, height)
        _save_detection_image(jpeg, det, debug_dir / "left_after_observe.jpg")
        meta["note"] = "斜下左右扫视未检出目标"
        return q_now, det, meta

    # 已看到：粗纠左右即可；精对准交给底盘/靠近
    print("   已看到目标，粗纠左右（不前伸、不再锁俯仰）")
    q_now, det, center_meta = center_target_level(
        arm,
        target=target,
        left_device=left_device,
        width=width,
        height=height,
        debug_dir=debug_dir,
        min_conf=min_conf,
    )
    if not det.get("found") and found_det.get("found"):
        det = found_det
        if found_jpeg:
            _save_detection_image(found_jpeg, found_det, debug_dir / "left_after_observe.jpg")
        center_meta = dict(center_meta)
        center_meta["recovered_first_sight"] = True
    meta["center"] = center_meta
    meta["bearing_used_deg"] = float(q_now[0])
    meta["final_pitch_down_deg"] = _optical_pitch_down_deg(q_now)
    return q_now, det, meta


def _move_id3_delta(arm: LeftArmInterface, delta_deg: float, *, settle_s: float = 0.35) -> np.ndarray:
    """只微改 ID3。Goal 保留 ID2 持重偏置；其余关节按当前实测握住。"""
    limits = arm.joint_limits
    lo, hi = float(limits[2][0]), float(limits[2][1])
    command = _bus_retry(lambda: arm.get_joint_goals().astype(float), "读Goal")
    before = _bus_retry(lambda: arm.get_joint_positions().astype(float), "读当前位置")
    command[0] = float(before[0])
    goal_delta = id3_goal_delta(before, float(delta_deg))
    command[2] = float(np.clip(float(before[2]) + goal_delta, lo + 2.0, hi - 2.0))
    command[3] = float(before[3])
    for i in (4, 5, 6):
        command[i] = float(before[i])
    cmd = command.copy()

    def _write() -> None:
        arm.set_joint_positions(cmd)

    _bus_retry(_write, "写ID3 Goal")
    time.sleep(settle_s)
    measured, _ = _bus_retry(
        lambda: arm.wait_for_command_response(before, cmd, timeout=2.5),
        "等待ID3到位",
    )
    return measured.astype(float)


def _move_id4_delta(arm: LeftArmInterface, delta_deg: float, *, settle_s: float = 0.35) -> np.ndarray:
    """只改 ID4。Goal 保留 ID2 持重偏置；ID1/ID3 按当前实测握住，避免追回估姿终点。"""
    limits = arm.joint_limits
    lo, hi = float(limits[3][0]), float(limits[3][1])
    command = _bus_retry(lambda: arm.get_joint_goals().astype(float), "读Goal")
    before = _bus_retry(lambda: arm.get_joint_positions().astype(float), "读当前位置")
    command[0] = float(before[0])
    command[2] = float(before[2])
    command[3] = float(np.clip(float(before[3]) + float(delta_deg), lo + 2.0, hi - 2.0))
    for i in (4, 5, 6):
        command[i] = float(before[i])
    cmd = command.copy()

    def _write() -> None:
        arm.set_joint_positions(cmd)

    _bus_retry(_write, "写ID4 Goal")
    time.sleep(settle_s)
    measured, _ = _bus_retry(
        lambda: arm.wait_for_command_response(before, cmd, timeout=2.5),
        "等待ID4到位",
    )
    return measured.astype(float)


def _move_id7_deg(arm: LeftArmInterface, id7_deg: float, *, settle_s: float = 0.35) -> np.ndarray:
    """只改 ID7（wrist_yaw / 招手轴），Goal 基底保留 ID2 持重偏置。"""
    limits = arm.joint_limits
    lo, hi = float(limits[5][0]), float(limits[5][1])
    command = _bus_retry(lambda: arm.get_joint_goals().astype(float), "读Goal")
    before = _bus_retry(lambda: arm.get_joint_positions().astype(float), "读当前位置")
    command[5] = float(np.clip(id7_deg, lo + 2.0, hi - 2.0))
    # 非 ID2 与 Present 对齐，避免整臂 Present 覆盖抹掉 ID2 Goal 偏置
    for i in (0, 2, 3, 4, 6):
        command[i] = float(before[i])
    cmd = command.copy()

    def _write() -> None:
        arm.set_joint_positions(cmd)

    _bus_retry(_write, "写ID7 Goal")
    time.sleep(settle_s)
    measured, _ = _bus_retry(
        lambda: arm.wait_for_command_response(before, cmd, timeout=2.5),
        "等待ID7到位",
    )
    return measured.astype(float)


def id3_tip_up_from_lift_bbox(
    bbox_px: list | tuple | None,
    *,
    image_h: int = 480,
) -> tuple[float, str]:
    """按升降画面目标竖直位置决定相对「小臂竖直」再翘起多少度（ID3+）。

    画面上方(目标高) → 多翘；中部 → 约 +5°；下方 → 少翘/不翘。
    """
    if not bbox_px or len(bbox_px) < 4 or image_h <= 0:
        return 5.0, "无升降框，默认中部翘起 +5°"
    cy = 0.5 * (float(bbox_px[1]) + float(bbox_px[3]))
    frac = cy / float(image_h)  # 0=顶 1=底
    if frac <= 0.28:
        return 14.0, f"升降目标偏高(cy_frac={frac:.2f})，ID3 多翘 +14°"
    if frac <= 0.42:
        return 10.0, f"升降目标略高(cy_frac={frac:.2f})，ID3 翘 +10°"
    if frac <= 0.58:
        return 5.0, f"升降目标居中(cy_frac={frac:.2f})，ID3 翘 +5°"
    if frac <= 0.72:
        return 2.0, f"升降目标略低(cy_frac={frac:.2f})，ID3 少翘 +2°"
    return 0.0, f"升降目标偏低(cy_frac={frac:.2f})，保持小臂竖直 +0°"


def lift_vertical_nudge(
    current: np.ndarray,
    pixel_center,
    limits,
    image_h: int,
) -> tuple[np.ndarray, dict]:
    """固定观察位到位之后的微调：升降画面偏上则 ID2 略抬，偏下则 ID3 略往下翻。"""
    q = np.asarray(current, dtype=float).copy()
    h = max(float(image_h), 1.0)
    cy = float(pixel_center[1]) if pixel_center is not None and len(pixel_center) >= 2 else 0.5 * h
    frac = float(np.clip(cy / h, 0.0, 1.0))
    high_edge, low_edge = 0.40, 0.60
    note = f"升降目标近中线(cy_frac={frac:.2f})，停在固定观察位"
    if frac < high_edge:
        # ID2 减小 = 大臂上抬。中线到画面顶最多 8°。
        lift = 8.0 * (high_edge - frac) / high_edge
        lo = float(limits[1][0] + 2.0)
        hi = float(limits[1][1] - 2.0)
        q[1] = float(np.clip(float(current[1]) - lift, lo, hi))
        note = (
            f"升降目标偏上(cy_frac={frac:.2f})，ID2 略抬 "
            f"{float(current[1]) - q[1]:.1f}°（{current[1]:.1f}°→{q[1]:.1f}°）"
        )
    elif frac > low_edge:
        # ID3 增大 = 小臂向下翻。中线到画面底最多 8°。
        down = 8.0 * (frac - low_edge) / (1.0 - low_edge)
        lo = float(limits[2][0] + 2.0)
        hi = float(limits[2][1] - 2.0)
        q[2] = float(np.clip(float(current[2]) + down, lo, hi))
        note = (
            f"升降目标偏下(cy_frac={frac:.2f})，ID3 略往下翻 "
            f"+{q[2] - float(current[2]):.1f}°（{current[2]:.1f}°→{q[2]:.1f}°）"
        )
    return q, {
        "mode": "fixed_pose_then_lift_nudge",
        "cy_frac": frac,
        "id2_delta_deg": float(q[1] - current[1]),
        "id3_delta_deg": float(q[2] - current[2]),
        "note": note,
    }


def observe_by_id4_raise_id7_sweep(
    arm: LeftArmInterface,
    *,
    target: str,
    left_device: str,
    width: int,
    height: int,
    debug_dir: Path,
    settle_s: float = 0.40,
    min_conf: float = MIN_CONFIDENCE,
    id4_raise_deg: float = 18.0,
    id7_step_deg: float = 10.0,
    id7_span_deg: float = 50.0,
    # 升降射线 + 假定距离估出的 ID1–ID4 观察位（先到位，再抬 ID4 / 扫 ID7）
    seed_q_deg: np.ndarray | list | tuple | None = None,
    # 兼容旧调用：若无 seed_q，可只给 ID1 估计角
    id1_seed_deg: float | None = None,
    lift_bbox_px: list | tuple | None = None,
    center_after: bool = True,
) -> tuple[np.ndarray, dict, dict]:
    """腕相机找目标：
    ① 先把左臂整臂摆到记录好的固定观察位，走完再做下一步
    ② 升降画面偏上则 ID2 略抬，偏下则 ID3 略往下翻；走完看一眼
    ③ 没看到先扫 ID7；仍没有就 ID3 期望实测 +2°（阻力补偿后写 Goal），再扫 ID7，循环
    ④ 然后把目标收到腕画面中心
    """
    limits = arm.joint_limits
    measured = arm.get_joint_positions().astype(float)
    current, _ = prepare_hold_pose(measured, limits)
    arm.lock_current_pose(current)
    q_now = current.copy()

    id3_vertical = 0.0
    id3_goal = float(q_now[2])
    found_det: dict | None = None
    found_jpeg = b""

    def _seen(det: dict) -> bool:
        return bool(det.get("found")) and float(det.get("confidence") or 0) >= min_conf

    def _watch() -> bool:
        """腕相机看一眼。看见则记下并让运动停下。"""
        nonlocal found_det, found_jpeg
        jpeg, det = _detect(left_device, target, width, height)
        live = arm.get_joint_positions().astype(float)
        print(
            f"   途中看目标 ID3={live[2]:.1f}° ID4={live[3]:.1f}° "
            f"found={det.get('found')} conf={det.get('confidence')}",
            flush=True,
        )
        if _seen(det):
            found_det, found_jpeg = det, jpeg
            return True
        return False

    # ① 固定观察位：整臂走完，途中不看
    if seed_q_deg is not None:
        seed = np.asarray(seed_q_deg, dtype=float).reshape(-1)
        goal = q_now.copy()
        n = min(len(goal), len(seed))
        for i in range(n):
            lo = float(limits[i][0])
            hi = float(limits[i][1])
            goal[i] = float(np.clip(float(seed[i]), lo, hi))
        peak = float(np.max(np.abs(goal - q_now)))
        print(
            f"   固定观察位：ID1–7 "
            f"{q_now[0]:.1f}/{q_now[1]:.1f}/{q_now[2]:.1f}/{q_now[3]:.1f}/"
            f"{q_now[4]:.1f}/{q_now[5]:.1f}/{q_now[6]:.1f}° → "
            f"{goal[0]:.1f}/{goal[1]:.1f}/{goal[2]:.1f}/{goal[3]:.1f}/"
            f"{goal[4]:.1f}/{goal[5]:.1f}/{goal[6]:.1f}° "
            f"（峰值 {peak:.1f}°）",
            flush=True,
        )
        if peak > 0.8 and found_det is None:
            move_coordinated(
                arm,
                q_now,
                goal,
                "固定观察位",
                follow_rest=True,
                fast_half=True,
            )
            time.sleep(settle_s)
            q_now = arm.get_joint_positions().astype(float)
        id3_goal = float(q_now[2])
        id3_vertical = float(q_now[2])
        if lift_bbox_px is not None and len(lift_bbox_px) >= 4:
            cy = 0.5 * (float(lift_bbox_px[1]) + float(lift_bbox_px[3]))
            nudged, nudge_meta = lift_vertical_nudge(
                q_now, [0.0, cy], limits, height
            )
            print(f"   {nudge_meta['note']}", flush=True)
            nudge_peak = float(np.max(np.abs(nudged[:4] - q_now[:4])))
            if nudge_peak > 0.8:
                move_coordinated(
                    arm,
                    q_now,
                    nudged,
                    "观察位画面微调",
                )
                time.sleep(settle_s)
                q_now = arm.get_joint_positions().astype(float)
                id3_goal = float(q_now[2])
    elif id1_seed_deg is not None:
        id1_lo = float(limits[0][0] + 2.0)
        id1_hi = float(limits[0][1] - 2.0)
        id1_goal = float(np.clip(float(id1_seed_deg), id1_lo, id1_hi))
        if abs(id1_goal - float(q_now[0])) > 0.5:
            goal = arm.get_joint_goals().astype(float)
            print(
                f"   ID1 对准升降估计角：{q_now[0]:.1f}° → {id1_goal:.1f}°（无完整估姿时的回退）",
                flush=True,
            )
            goal[0] = id1_goal
            move_coordinated(
                arm,
                q_now,
                clamp_plan(goal, limits, "ID1估计角"),
                "ID1估计角",
            )
            time.sleep(settle_s)
            q_now = arm.get_joint_positions().astype(float)

    def _id7_bearings(id7_now: float) -> tuple[list[float], float, float]:
        id7_lo = float(limits[5][0] + 3.0)
        id7_hi = float(limits[5][1] - 3.0)
        span = abs(id7_span_deg)
        sweep_lo = float(np.clip(id7_now - span, id7_lo, id7_hi))
        sweep_hi = float(np.clip(id7_now + span, id7_lo, id7_hi))
        if sweep_hi < sweep_lo:
            sweep_lo, sweep_hi = sweep_hi, sweep_lo
        step = max(4.0, abs(id7_step_deg))
        bearings: list[float] = [id7_now]
        k = 1
        while True:
            left = id7_now - k * step
            right = id7_now + k * step
            added = False
            if left >= sweep_lo - 1e-6:
                bearings.append(float(np.clip(left, sweep_lo, sweep_hi)))
                added = True
            if right <= sweep_hi + 1e-6:
                bearings.append(float(np.clip(right, sweep_lo, sweep_hi)))
                added = True
            if not added:
                break
            k += 1
            if k > 40:
                break
        uniq: list[float] = []
        for b in bearings:
            if not uniq or abs(b - uniq[-1]) > 0.5:
                uniq.append(float(b))
        return uniq, sweep_lo, sweep_hi

    def _run_id7_sweep(q_cur: np.ndarray, *, pass_tag: str) -> tuple[np.ndarray, dict | None, bytes, list[dict], list[float]]:
        id7_now = float(q_cur[5])
        bearings, sweep_lo, sweep_hi = _id7_bearings(id7_now)
        step = max(4.0, abs(id7_step_deg))
        print(
            f"   ID7 招手遍历{pass_tag}：当前={id7_now:.1f}° 带[{sweep_lo:.1f},{sweep_hi:.1f}]° "
            f"共{len(bearings)}点 步长={step:.0f}°",
            flush=True,
        )
        steps_local: list[dict] = []
        found_local: dict | None = None
        jpeg_local = b""
        q_local = q_cur
        for id7 in bearings:
            if abs(id7 - float(q_local[5])) > 0.4:
                print(f"   ID7→{id7:.1f}°", flush=True)
                q_local = _move_id7_deg(arm, id7, settle_s=settle_s)
            jpeg, det = _detect(left_device, target, width, height)
            step_meta = {
                "pass": pass_tag,
                "id7_deg": float(q_local[5]),
                "id4_deg": float(q_local[3]),
                "id3_deg": float(q_local[2]),
                "found": bool(det.get("found")),
                "confidence": float(det.get("confidence") or 0.0),
                "bbox_px": det.get("bbox_px"),
                "reason": det.get("reason"),
            }
            steps_local.append(step_meta)
            print(
                f"   腕扫{pass_tag} ID7={q_local[5]:.1f}° ID3={q_local[2]:.1f}° "
                f"found={det.get('found')} conf={det.get('confidence')}",
                flush=True,
            )
            if det.get("found") and float(det.get("confidence") or 0) >= min_conf:
                found_local = det
                jpeg_local = jpeg
                break
        return q_local, found_local, jpeg_local, steps_local, [sweep_lo, sweep_hi]

    steps: list[dict] = []
    id3_retries: list[dict] = []
    id4_raised = False
    id7_band = [float(q_now[5]), float(q_now[5])]

    print("   当前姿态已到位，看一眼", flush=True)
    _watch()
    id7_home = float(q_now[5])
    if found_det is not None:
        print("   已看见目标，不再扫 ID7", flush=True)
    else:
        print(f"   当前姿态没看到 {target!r}，开始扫 ID7", flush=True)
        q_now, found_det, found_jpeg, steps0, id7_band = _run_id7_sweep(
            q_now, pass_tag="#1"
        )
        steps.extend(steps0)

    id3_hi = float(limits[2][1]) - 2.0
    lift_i = 0
    while found_det is None:
        if float(q_now[2]) >= id3_hi - 0.4:
            print("   ID3 已到上限，停止微抬", flush=True)
            break
        if lift_i >= 12:
            print("   ID3 已微抬 12 次仍未看到，停止", flush=True)
            break
        lift_i += 1
        before_id3 = float(q_now[2])
        print(
            f"   仍未看到，微抬 ID3 第{lift_i}次：期望实测 +2°，阻力补偿后写 Goal",
            flush=True,
        )
        q_now = _move_id3_delta(arm, 2.0, settle_s=settle_s)
        actual = float(q_now[2] - before_id3)
        id3_goal = float(q_now[2])
        id3_retries.append(
            {
                "lift": lift_i,
                "desired_actual_deg": 2.0,
                "actual_deg": actual,
                "id3_deg": id3_goal,
            }
        )
        print(
            f"   ID3 微抬实测 {actual:+.2f}°，现 ID3={q_now[2]:.1f}°",
            flush=True,
        )
        if actual < 0.25:
            print("   ID3 微抬几乎没动，停止循环", flush=True)
            break
        if abs(float(q_now[5]) - id7_home) > 0.4:
            q_now = _move_id7_deg(arm, id7_home, settle_s=settle_s)
        q_now, found_det, found_jpeg, steps_i, id7_band = _run_id7_sweep(
            q_now, pass_tag=f"#{lift_i + 1}"
        )
        steps.extend(steps_i)

    meta: dict = {
        "mode": "current_pose_then_id7",
        "seed_q_deg": (
            np.asarray(seed_q_deg, dtype=float)[:4].tolist()
            if seed_q_deg is not None
            else None
        ),
        "id1_seed_deg": float(id1_seed_deg) if id1_seed_deg is not None else None,
        "id1_sweep": False,
        "clear_arm": False,
        "id4_raised": id4_raised,
        "id4_raise_deg": id4_raise_deg if id4_raised else 0.0,
        "id3_vertical_deg": id3_vertical,
        "id3_tip_up_deg": 0.0,
        "id3_goal_deg": id3_goal,
        "id3_tip_note": "先摆到固定观察位；到位后才按升降画面微调 ID2/ID3；没看到先扫 ID7，仍没有则 ID3 期望实测 +2° 再扫，循环",
        "id3_retries": id3_retries,
        "lift_bbox_px": list(lift_bbox_px) if lift_bbox_px is not None else None,
        "id7_band_deg": id7_band,
        "yaw_steps": steps,
    }
    if found_det is None:
        jpeg, det = _detect(left_device, target, width, height)
        _save_detection_image(jpeg, det, debug_dir / "left_after_observe.jpg")
        meta["note"] = "当前姿态看过、ID7 扫视并微抬 ID3 后仍未检出目标"
        return q_now, det, meta

    if found_jpeg:
        _save_detection_image(found_jpeg, found_det, debug_dir / "left_after_observe.jpg")
    print("   腕相机已看到目标（不做让开手臂）", flush=True)
    meta["clear_view"] = {"skipped": True, "note": "已取消让开手臂"}
    if center_after and found_det is not None:
        pre_center = found_det
        q_now, centered_det, center_meta = center_target_wrist_id7(
            arm,
            target=target,
            left_device=left_device,
            width=width,
            height=height,
            debug_dir=debug_dir,
            min_conf=min_conf,
        )
        meta["center"] = center_meta
        if centered_det.get("found"):
            found_det = centered_det
        else:
            found_det = pre_center
            meta["center"]["kept_pre_center"] = True
    meta["id7_used_deg"] = float(q_now[5])
    return q_now, found_det, meta


def observe_by_id3_sweep(
    arm: LeftArmInterface,
    *,
    target: str,
    bearing_deg: float,
    left_device: str,
    width: int,
    height: int,
    debug_dir: Path,
    step_deg: float = 8.0,
    settle_s: float = 0.45,
    min_conf: float = MIN_CONFIDENCE,
    bearing_lo_deg: float | None = None,
    bearing_hi_deg: float | None = None,
    id1_step_deg: float = 6.0,
) -> tuple[np.ndarray, dict, dict]:
    """[已弃用] 转调 ID4 抬尖 + ID7 招手遍历。"""
    return observe_by_id4_raise_id7_sweep(
        arm,
        target=target,
        left_device=left_device,
        width=width,
        height=height,
        debug_dir=debug_dir,
        settle_s=settle_s,
        min_conf=min_conf,
        id7_step_deg=id1_step_deg,
    )


def observation_pose(current, target_id1, args, limits, width, height):
    """按升降锁定射线估观察位。

    ID2 增大是大臂向下。腕相机要看着目标，不能靠大幅减小 ID2 把相机抬到目标上方。
    ID3 只在当前附近后缩，ID4 只在当前附近抬一点或低头对准，不锁死 -90°。
    """
    current = np.asarray(current, dtype=float)
    target = np.asarray(target_id1, dtype=float).reshape(3)
    from target_range import lift_camera_pose

    _rotation, origin, calib_tag = lift_camera_pose()
    bearing = float(
        np.clip(
            bearing_from_lift_ray(target - np.asarray(origin, dtype=float)),
            limits[0][0] + 2.0,
            limits[0][1] - 2.0,
        )
    )
    lift_cap = min(8.0, abs(float(getattr(args, "observe_id2_lift_deg", 8.0))))
    q2_lo = max(float(limits[1][0] + 2.0), float(current[1]) - lift_cap)
    q2_hi = min(float(limits[1][1] - 2.0), float(current[1]) + 8.0)
    if q2_hi < q2_lo:
        q2_lo, q2_hi = q2_hi, q2_lo
    retract = min(20.0, abs(float(getattr(args, "observe_id3_retract_deg", 20.0))))
    q3_lo = max(float(limits[2][0] + 2.0), float(current[2]) - 4.0)
    q3_hi = min(float(limits[2][1] - 2.0), float(current[2]) + retract)
    if q3_hi < q3_lo:
        q3_lo, q3_hi = q3_hi, q3_lo
    q4_lo = max(float(limits[3][0] + 2.0), float(current[3]) - 18.0)
    q4_hi = min(float(limits[3][1] - 2.0), float(current[3]) + 20.0)
    if q4_hi < q4_lo:
        q4_lo, q4_hi = q4_hi, q4_lo
    q2_vals = np.unique(np.append(np.linspace(q2_lo, q2_hi, 5), float(current[1])))
    q3_vals = np.unique(
        np.append(np.linspace(q3_lo, q3_hi, 5), [float(current[2]), float(q3_hi)])
    )
    q4_vals = np.unique(np.append(np.linspace(q4_lo, q4_hi, 11), float(current[3])))
    print(
        f"   估姿锁定目标 z={target[2]:.3f}m 标定={calib_tag}；"
        f"ID2 只允许上抬 ≤{lift_cap:.0f}°（[{q2_lo:.1f},{q2_hi:.1f}]，减小=抬高），"
        f"ID3 后缩窗 [{q3_lo:.1f},{q3_hi:.1f}]，ID4 窗 [{q4_lo:.1f},{q4_hi:.1f}]",
        flush=True,
    )
    center = np.array([width / 2.0, height / 2.0])
    best = None
    for q2 in q2_vals:
        for q3 in q3_vals:
            for q4 in q4_vals:
                q = current.copy()
                q[:4] = [bearing, float(q2), float(q3), float(q4)]
                u, v, depth, distance = _left_camera_projection(q, target)
                if not np.isfinite(u) or depth <= 0:
                    continue
                margin = min(u, width - u, v, height - v)
                if margin < 24.0:
                    continue
                cam_pos, optical = _wrist_camera_pose(q)
                above = float(cam_pos[2] - target[2])
                err = float(np.hypot(u - center[0], v - center[1]))
                aim = target - cam_pos
                aim_n = float(np.linalg.norm(aim))
                align = float(np.dot(optical, aim / aim_n)) if aim_n > 1e-6 else -1.0
                id2_lift = max(0.0, float(current[1]) - float(q2))
                score = (
                    2.5 * align
                    + 0.002 * margin
                    - 0.003 * err
                    - 12.0 * max(0.0, above - 0.015) ** 2
                    - 0.08 * id2_lift**2
                    - 0.0015 * (float(q3) - float(q3_hi)) ** 2
                )
                meta = {
                    "predicted_pixel": [u, v],
                    "predicted_margin_px": margin,
                    "predicted_depth_m": depth,
                    "predicted_distance_m": distance,
                    "selection_score": score,
                    "plan_target_id1_m": target.tolist(),
                    "camera_position_id1_m": cam_pos.tolist(),
                    "camera_above_target_m": above,
                    "optical_align": align,
                    "id2_lift_deg": id2_lift,
                    "lift_calib": calib_tag,
                    "id2_window_deg": [q2_lo, q2_hi],
                    "id4_window_deg": [q4_lo, q4_hi],
                }
                if best is None or score > best[0]:
                    best = (score, q, meta)
    if best is None:
        q = current.copy()
        q[0] = bearing
        q[2] = float(np.clip(float(current[2]) + min(12.0, retract), q3_lo, q3_hi))
        q[3] = float(np.clip(float(current[3]) - 10.0, q4_lo, q4_hi))
        print(
            "   紧窗内投影看不到目标：只转 ID1，ID3 小幅后缩，ID4 小幅上抬，ID2 保持当前",
            flush=True,
        )
        return q, bearing, {
            "plan_target_id1_m": target.tolist(),
            "lift_calib": calib_tag,
            "note": "未在限制窗内看到目标，拒绝用大幅抬 ID2 去凑平视",
            "id2_lift_deg": 0.0,
        }
    best[2]["visible_candidates"] = 1
    return best[1], bearing, best[2]


def approach_pose(current, target_id1, args, limits, width, height):
    """保留给 dry-run 打印；实机靠近改走 visual_approach，不再用这组离线角。"""
    return select_preferred_pose(current, target_id1, limits, "approach", width, height, args)


def _is_bus_timeout(exc: BaseException) -> bool:
    text = str(exc)
    return any(
        token in text
        for token in (
            "no status packet",
            "Failed to read",
            "TxRxResult",
            "There is no status packet",
            "Input/output error",
            "[Errno 5]",
            "os error 5",
        )
    )


def _bus_retry(action, what: str, tries: int = 5):
    """Retry servo read/write；漏包或短暂 I/O 错误不立刻放弃。"""
    last: BaseException | None = None
    for attempt in range(1, tries + 1):
        try:
            return action()
        except Exception as exc:
            last = exc
            if not _is_bus_timeout(exc):
                raise
            print(f"   总线暂时异常（{what}），重试 {attempt}/{tries}: {exc}")
            time.sleep(0.15 * attempt)
    raise RuntimeError(f"舵机总线连续失败（{what}），请扶住左臂后重试：{last}") from last


def move_oneshot(
    arm: LeftArmInterface,
    start: np.ndarray,
    goal: np.ndarray,
    label: str,
    *,
    blank_s: float = 0.05,
    blank_frames: int = 80,
    arrive_deg: float = 5.0,
) -> None:
    """一次写入 ID1--ID4 目标角，用空白帧等待到位，不再按 2° 切多段。

    大行程由舵机内部插值完成。空白帧只轮询、不改 Goal；帧多=等得久，帧少=更快进入下一步。
    ID2 大行程直接写几何目标角：逐步 2° 补偿是给小增量回差用的，一步到位时反而拖慢。
    """
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    current_goal = _bus_retry(lambda: arm.get_joint_goals().astype(float), "读Goal")
    command = current_goal.copy()
    command[POSE_JOINTS] = goal[POSE_JOINTS]
    id3_desired = float(goal[2] - start[2])
    if abs(id3_desired) >= 0.15:
        lo3, hi3 = arm.joint_limits[2]
        command[2] = float(
            np.clip(float(start[2]) + id3_goal_delta(start, id3_desired), lo3, hi3)
        )
    for index in POSE_JOINTS:
        lo, hi = arm.joint_limits[int(index)]
        command[int(index)] = float(np.clip(command[int(index)], lo, hi))
    arrive = command.copy()
    arrive[2] = float(goal[2])
    delta = np.abs(goal[POSE_JOINTS] - start[POSE_JOINTS])
    print(
        f"{label}: 一步到位，ΔID1–ID4 = {delta[0]:.1f}/{delta[1]:.1f}/{delta[2]:.1f}/{delta[3]:.1f}°，"
        f"目标 {command[0]:.1f}/{command[1]:.1f}/{command[2]:.1f}/{command[3]:.1f}°，"
        f"空白帧 {blank_s:.3f}s × 最多 {blank_frames}"
    )
    arm.set_joint_positions(command)
    last_err = None
    for frame in range(1, max(1, blank_frames) + 1):
        time.sleep(max(0.0, blank_s))
        measured = _bus_retry(lambda: arm.get_joint_positions().astype(float), "读当前位置")
        err = float(np.max(np.abs(measured[POSE_JOINTS] - arrive[POSE_JOINTS])))
        last_err = err
        if frame == 1 or frame % 10 == 0 or err <= arrive_deg:
            temperature = _bus_retry(
                lambda: arm.read_raw_register("Present_Temperature", JOINT_NAMES[1]),
                "读ID2温度",
            )
            print(
                f"{label} 空白帧 {frame}/{blank_frames}: "
                f"ID1–4={measured[0]:.1f}/{measured[1]:.1f}/{measured[2]:.1f}/{measured[3]:.1f}° "
                f"误差={err:.2f}° ID2温度={temperature}°C"
            )
            if temperature >= 60:
                raise RuntimeError(f"ID2 温度 {temperature}°C 达到上限")
        if err <= arrive_deg:
            print(f"{label}: 一步到位完成，用了 {frame} 个空白帧")
            return
    raise RuntimeError(
        f"{label} 一步到位超时：{blank_frames} 个空白帧后最大误差 {last_err:.2f}°（阈值 {arrive_deg}°）"
    )


def waypoint_from_estimate(
    current: np.ndarray,
    goal: np.ndarray,
    step: int,
    n_steps: int,
    min_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """把当前估计目标收成这一跳的 waypoint。返回 (waypoint, a, b)。"""
    current = np.asarray(current, dtype=float).copy()
    goal = np.asarray(goal, dtype=float).copy()
    delta = np.zeros_like(current)
    delta[POSE_JOINTS] = goal[POSE_JOINTS] - current[POSE_JOINTS]
    scheduled = schedule_joint_delta(delta[POSE_JOINTS], step, n_steps, min_deg)
    waypoint = current.copy()
    waypoint[POSE_JOINTS] = current[POSE_JOINTS] + scheduled
    return waypoint, delta[POSE_JOINTS], scheduled


def reestimate_observe_target(args, width: int, height: int) -> tuple[np.ndarray | None, dict]:
    jpeg, detection = _detect(args.lift_device, args.target, width, height)
    _save_detection_image(jpeg, detection, args.debug_dir / "lift_detection.jpg")
    if not detection.get("found") or not detection.get("pixel_center"):
        return None, detection
    u, v = detection["pixel_center"]
    target_id1, ray_id1, _tag = locked_target_from_lift(u, v, args.nominal_range_m)
    return target_id1, detection


def move_coordinated(
    arm: LeftArmInterface,
    start: np.ndarray,
    goal: np.ndarray,
    label: str,
    *,
    watch=None,
    watch_every_deg: float | None = None,
    follow_rest: bool = False,
    fast_half: bool = False,
) -> bool:
    """Synchronize ID1--ID4; compensate ID2 at each shared interpolation step.

    follow_rest 时同一条轨迹也把 ID5 / ID7 / 夹爪收到 goal。
    watch() 为真时立刻停掉剩余步。返回 True 表示途中被看目标打断。
    """
    if not GRAVITY_MODEL_PATH.exists():
        raise RuntimeError(f"缺少 ID2 重力模型：{GRAVITY_MODEL_PATH}")
    compensator = ShoulderLiftCompensator(GRAVITY_MODEL_PATH)
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    current_goal = _bus_retry(lambda: arm.get_joint_goals().astype(float), "读Goal")
    tracked = np.array([0, 1, 2, 3, 4, 5, 6], dtype=int) if follow_rest else POSE_JOINTS
    peak_deg = float(np.max(np.abs(goal[tracked] - start[tracked])))
    steps = 5 if fast_half else max(1, int(np.ceil(peak_deg / 2.0)))
    stalled_id2 = wrong_id2 = 0
    temperature = _bus_retry(
        lambda: arm.read_raw_register("Present_Temperature", JOINT_NAMES[1]),
        "读ID2温度",
    )
    every_deg = float(
        watch_every_deg
        if watch_every_deg is not None
        else os.environ.get("OBSERVE_WATCH_EVERY_DEG", "4")
    )
    last_watch_q = start.astype(float).copy()
    print(
        f"{label}: {steps} 个同步步"
        + ("，每步走剩余的 50%，第 5 步走完" if fast_half else "")
        + f"，目标 ID1–ID4 = "
        f"{goal[0]:.1f}/{goal[1]:.1f}/{goal[2]:.1f}/{goal[3]:.1f}°"
        + (f"，约每 {every_deg:.0f}° 看一次目标" if watch is not None else "")
    )
    if watch is not None:
        try:
            if watch():
                print(f"{label} 起步前已看见目标，不再往估计角走", flush=True)
                return True
        except Exception as exc:
            print(f"{label} 起步检测失败，继续动：{exc}", flush=True)
    for number in range(1, steps + 1):
        before = _bus_retry(lambda: arm.get_joint_positions().astype(float), "读当前位置")
        if fast_half:
            remain = goal - before
            frac = 1.0 if number == steps else 0.5
            waypoint = before.copy()
            waypoint[tracked] = before[tracked] + remain[tracked] * frac
            id2_remaining = float(waypoint[1] - before[1])
            desired_id2_delta = id2_remaining
        else:
            waypoint = start + (goal - start) * (number / steps)
            id2_remaining = float(waypoint[1] - before[1])
            desired_id2_delta = float(np.clip(id2_remaining, -2.0, 2.0))
        command = current_goal.copy()
        command[[0, 2, 3]] = waypoint[[0, 2, 3]]
        id3_desired = float(waypoint[2] - before[2])
        if abs(id3_desired) >= 0.15:
            lo3, hi3 = arm.joint_limits[2]
            command[2] = float(
                np.clip(float(before[2]) + id3_goal_delta(before, id3_desired), lo3, hi3)
            )
        if follow_rest:
            command[[4, 5, 6]] = waypoint[[4, 5, 6]]
        lo2, hi2 = arm.joint_limits[1]
        if abs(id2_remaining) <= 0.40:
            # Already near the ID2 waypoint: do not require gravity inverse-map action,
            # and do not count "stall" on a near-zero residual.
            command[1] = float(np.clip(current_goal[1], lo2, hi2))
            stalled_id2 = 0
            wrong_id2 = 0
        else:
            correction = compensator.inverse_goal_delta(before, desired_id2_delta)
            if not correction["action"]:
                raise RuntimeError(f"ID2 重力补偿拒绝同步步：{correction['reason']}")
            command[1] = float(np.clip(current_goal[1] + correction["goal_delta_deg"], lo2, hi2))
        arm.set_joint_positions(command)
        time.sleep(0.35 if fast_half else 0.22)
        step_peak = float(np.max(np.abs(waypoint[tracked] - before[tracked])))
        wait_s = max(2.5, step_peak * 0.12) if fast_half else 2.5
        measured, _ = _bus_retry(
            lambda: arm.wait_for_command_response(before, command, timeout=wait_s),
            "等待到位",
        )
        nonlift_error = float(np.max(np.abs(measured[[0, 2, 3]] - waypoint[[0, 2, 3]])))
        actual_id2_delta = float(measured[1] - before[1])
        remaining_after = float(waypoint[1] - measured[1])
        if number == 1 or number % 3 == 0 or number == steps:
            temperature = _bus_retry(
                lambda: arm.read_raw_register("Present_Temperature", JOINT_NAMES[1]),
                "读ID2温度",
            )
        print(
            f"{label} {number}/{steps}: ID1={measured[0]:.1f}°, ID2={measured[1]:.1f}°/"
            f"{waypoint[1]:.1f}°, ID3={measured[2]:.1f}°, ID4={measured[3]:.1f}°/"
            f"{waypoint[3]:.1f}°, 误差={nonlift_error:.2f}°, ID2温度={temperature}°C"
        )
        if temperature >= 60:
            raise RuntimeError(f"ID2 温度 {temperature}°C 达到上限")
        if abs(id2_remaining) > 0.40:
            if abs(actual_id2_delta) >= 0.12 and np.sign(actual_id2_delta) != np.sign(id2_remaining):
                wrong_id2 += 1
            else:
                wrong_id2 = 0
            if abs(remaining_after) >= abs(id2_remaining) - 0.08:
                stalled_id2 += 1
            else:
                stalled_id2 = 0
            if wrong_id2 >= 2 or stalled_id2 >= 5:
                raise RuntimeError("ID2 在同步轨迹中未按预期跟随")
        if nonlift_error > 8.0:
            raise RuntimeError("ID1/ID3/ID4 未按同步轨迹跟随")
        current_goal = command
        if watch is not None:
            progressed = float(np.max(np.abs(measured[:4] - last_watch_q[:4])))
            if progressed >= every_deg - 1e-6 or number == steps:
                last_watch_q = measured.astype(float).copy()
                try:
                    if watch():
                        print(
                            f"{label} 途中已看见目标，停止剩余 {steps - number} 步",
                            flush=True,
                        )
                        return True
                except Exception as exc:
                    print(f"{label} 途中检测失败，继续动：{exc}", flush=True)
    return False


def _save_detection_image(jpeg: bytes, detection: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return
    if detection.get("found") and detection.get("bbox_px"):
        x0, y0, x1, y1 = [int(v) for v in detection["bbox_px"]]
        cv2.rectangle(image, (x0, y0), (x1, y1), (0, 255, 0), 2)
        label = f"{detection.get('label', '')} {detection.get('confidence', 0):.2f}"
        cv2.putText(image, label, (x0, max(20, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.imwrite(str(path), image)


def _prompt_next_or_release(next_label: str) -> str:
    """Keep torque on until the operator chooses the next action."""
    print("机械臂保持锁定，ID2 不会因失电下落。离开前请先选 RELEASE 并扶住。")
    print(f"  NEXT    — {next_label}")
    print("  RELEASE — 关闭扭矩并松开（请先扶住左臂，尤其是 ID2）")
    release_flag = Path("/tmp/aloha_release")
    next_flag = Path("/tmp/aloha_next")
    while True:
        if release_flag.exists():
            release_flag.unlink(missing_ok=True)
            return "RELEASE"
        if next_flag.exists():
            next_flag.unlink(missing_ok=True)
            return "NEXT"
        try:
            choice = input("选择 NEXT / RELEASE： ").strip().upper()
        except EOFError:
            print("没有交互终端，扭矩继续保持。松开：touch /tmp/aloha_release；继续：touch /tmp/aloha_next")
            while True:
                if release_flag.exists():
                    release_flag.unlink(missing_ok=True)
                    return "RELEASE"
                if next_flag.exists():
                    next_flag.unlink(missing_ok=True)
                    return "NEXT"
                time.sleep(0.4)
        if choice in {"NEXT", "RELEASE"}:
            return choice
        print("请输入 NEXT 或 RELEASE。")


def _safe_disconnect(arm: LeftArmInterface | None, reason: str) -> None:
    if arm is None:
        return
    print(f"{reason}即将关闭扭矩，请扶住左臂。")
    try:
        arm.disconnect()
    except Exception as exc:
        print(f"断开时出现异常：{exc}", file=sys.stderr)


def _detect(device: str, target: str, width: int, height: int) -> tuple[bytes, dict]:
    jpeg = capture_jpeg(device, width, height)
    detection = _normalize_detection(_vision_request(jpeg, target), width, height)
    return jpeg, detection


def _parse_pixel_bbox(value: str, width: int, height: int, option_name: str) -> list[int]:
    """Parse a caller supplied pixel box and reject coordinates outside the image."""
    try:
        parts = [float(part.strip()) for part in value.split(",")]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{option_name} must contain four numeric coordinates") from exc
    if len(parts) != 4 or not np.isfinite(parts).all():
        raise ValueError(f"{option_name} must contain four finite coordinates")
    x0, y0, x1, y1 = [int(round(part)) for part in parts]
    if not (0 <= x0 < x1 < width and 0 <= y0 < y1 < height):
        raise ValueError(
            f"{option_name} must satisfy 0 <= x0 < x1 < {width} and 0 <= y0 < y1 < {height}"
        )
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise ValueError(f"{option_name} is too small")
    return [x0, y0, x1, y1]


def _quick_stereo_lock_from_centers(
    arm: LeftArmInterface,
    *,
    lift_device: str,
    lift_fallback_det: dict,
    wrist_det: dict,
    landmark: str,
    width: int,
    height: int,
    debug_dir: Path,
) -> dict | None:
    """锁目标=画面里已有红框：两侧取 pixel_center 交会，写入 target_range。

    优先在升降上再检同一 landmark（红按钮）；找不到才回退整机框心。
    不强制软门禁/双图 VL 核对——目标已在画面中即可测距。
    """
    from target_range import save_latest

    wrist_uv = wrist_det.get("pixel_center")
    if not wrist_uv or len(wrist_uv) < 2:
        print("   双目框心：腕框无中心，跳过测距", flush=True)
        return None

    lift_uv = None
    lift_src = "fallback_parent"
    try:
        lift_jpeg, lift_prec = _detect(lift_device, landmark, width, height)
        if lift_prec.get("found") and lift_prec.get("pixel_center"):
            lift_uv = lift_prec["pixel_center"]
            lift_src = "landmark_redetect"
            _save_detection_image(
                lift_jpeg, lift_prec, debug_dir / "lift_stereo_center.jpg"
            )
    except Exception as exc:
        print(f"   双目框心：升降复检 {landmark!r} 失败：{exc}", flush=True)
    if lift_uv is None:
        lift_uv = lift_fallback_det.get("pixel_center")
        lift_src = "parent_bbox"
    if not lift_uv or len(lift_uv) < 2:
        print("   双目框心：升降无中心，跳过测距", flush=True)
        return None

    q_now = arm.get_joint_positions().astype(float)
    print(
        f"   双目框心锁目标 landmark={landmark!r} src={lift_src} "
        f"lift_uv={lift_uv} wrist_uv={wrist_uv}",
        flush=True,
    )
    est = TargetRangeEstimator()
    try:
        report = est.update_from_views(q_now, lift_uv, wrist_uv)
    except Exception as exc:
        print(f"   双目交会失败：{exc}", flush=True)
        return None
    report = dict(report)
    report["stereo_landmark"] = landmark
    report["stereo_pair_method"] = f"bbox_center:{lift_src}"
    report["lift_uv"] = [float(lift_uv[0]), float(lift_uv[1])]
    report["wrist_uv"] = [float(wrist_uv[0]), float(wrist_uv[1])]
    save_latest(report)
    dist = report.get("wrist_distance_m") or report.get("distance_m")
    print(
        f"   双目框心已写入 target_range "
        f"dist={dist} residual={report.get('ray_residual_m')}",
        flush=True,
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="升降台视觉引导：让左腕相机也能看到目标")
    parser.add_argument("target", help="目标文字描述，例如：白色导线 / 环氧树脂胶水")
    # 默认必须用 by-id：/dev/video2 在本机常是腕相机，会把「升降检测」跑到看地+爪子的画面上
    parser.add_argument(
        "--lift-device",
        default=os.environ.get(
            "LIFT_CAMERA_DEVICE",
            "/dev/v4l/by-id/usb-170428-_Integrated_Webcam_HD-video-index0",
        ),
    )
    parser.add_argument(
        "--left-device",
        default=os.environ.get("ALOHA_WRIST_CAMERA", CAMERA_DEVICE),
    )
    parser.add_argument(
        "--lift-bbox",
        default="",
        help="升降台已确认框 x0,y0,x1,y1；有则跳过升降台重检（避免子进程误用错误相机/抖动）",
    )
    parser.add_argument(
        "--wrist-target",
        default="",
        help="腕相机搜索名（精确开关/按钮）；默认同 positional target。"
        "升降射线仍用 positional target / --lift-bbox",
    )
    parser.add_argument("--width", type=int, default=CAMERA_WIDTH)
    parser.add_argument("--height", type=int, default=CAMERA_HEIGHT)
    parser.add_argument("--nominal-range-m", type=float, default=0.40)
    parser.add_argument("--observe-id2-lift-deg", type=float, default=8.0)
    parser.add_argument(
        "--observe-id3-retract-deg",
        type=float,
        default=35.0,
        help="观察估姿相对当前 ID3 后缩的度数（ID3+，给后续 ID3− 前推留行程）",
    )
    parser.add_argument(
        "--observe-id4-level-deg",
        type=float,
        default=-90.0,
        help="观察位偏好的 ID4 平视参考角（绝对值，不是相对当前）",
    )
    parser.add_argument(
        "--observe-max-id4-down-deg",
        type=float,
        default=5.0,
        help="相对平视参考角，允许 ID4 最多再向下偏多少度",
    )
    parser.add_argument(
        "--observe-mode",
        choices=("level", "wrist7", "project", "sweep"),
        default="wrist7",
        help="wrist7/level/sweep=抬ID4+扫ID7招手轴+轻饲进（默认）；project=旧投影",
    )
    parser.add_argument(
        "--observe-sweep-step-deg",
        type=float,
        default=10.0,
        help="wrist7 模式下 ID7 招手遍历步长（度）",
    )
    parser.add_argument(
        "--observe-id4-raise-deg",
        type=float,
        default=18.0,
        help="找目标前 ID4 负向抬尖幅度（度）",
    )
    parser.add_argument(
        "--observe-id7-span-deg",
        type=float,
        default=50.0,
        help="ID7 相对当前左右各扫的半宽（度）",
    )
    parser.add_argument(
        "--observe-clear-id1-out-deg",
        type=float,
        default=0.0,
        help="已废弃：不再让开手臂（忽略）",
    )
    parser.add_argument(
        "--observe-clear-id7-in-deg",
        type=float,
        default=0.0,
        help="已废弃：不再让开手臂（忽略）",
    )
    parser.add_argument(
        "--skip-lift-detect",
        action="store_true",
        help="跳过升降台检测，直接做腕相机 ID4抬尖+ID7招手遍历（升降已对准时用）",
    )
    parser.add_argument(
        "--observe-pitch-down-deg",
        type=float,
        default=15.0,
        help="观察起点目标光轴下倾角（度），仅起点约束",
    )
    parser.add_argument(
        "--observe-pitch-tol-deg",
        type=float,
        default=10.0,
        help="起点俯仰容差（度），默认 15±10",
    )
    parser.add_argument(
        "--observe-max-pitch-deg",
        type=float,
        default=None,
        help="兼容旧参数：若设则当作 --observe-pitch-tol-deg",
    )
    parser.add_argument(
        "--observe-retract-extra-deg",
        type=float,
        default=70.0,
        help="观察起点 ID3 从前侧往回退多少度（越大越靠后、越少前伸）",
    )
    parser.add_argument(
        "--observe-target-z-m",
        type=float,
        default=0.0,
        help="观察规划用的目标高度（ID1 坐标）。避免用射线低点把相机压向地板",
    )
    parser.add_argument("--approach-id2-down-deg", type=float, default=18.0)
    parser.add_argument("--approach-id3-forward-deg", type=float, default=18.0)
    parser.add_argument("--approach-id4-down-deg", type=float, default=20.0)
    parser.add_argument(
        "--approach-target-depth-m",
        type=float,
        default=0.22,
        help="仅作记录；靠近停止条件改为爪尖安全距",
    )
    parser.add_argument(
        "--claw-clearance-m",
        type=float,
        default=0.25 * float(AlohaMiniRobotModel.J5_TO_CLAW_TIP),
        help="靠近时爪尖到目标的最小空隙（米），默认 0.25×爪尖长度",
    )
    parser.add_argument("--approach-max-steps", type=int, default=40)
    parser.add_argument(
        "--move-steps",
        type=int,
        default=5,
        help="观察位最多几跳；非末步走当前估计的 60%% 或下限中较大者，最后一步走完",
    )
    parser.add_argument(
        "--min-step-deg",
        type=float,
        default=6.0,
        help="单跳关节峰值下限（度）；残差小于该值时一次走完",
    )
    parser.add_argument(
        "--stage",
        choices=("observe", "approach", "both"),
        default="observe",
        help="observe=只做到腕相机看见；approach=假定已在观察位再靠近；both=两段都做",
    )
    parser.add_argument(
        "--seed-pose",
        default="home",
        help="dry-run 种子：home / zero / JSON 路径",
    )
    parser.add_argument("--output", type=Path, default=Path("/tmp/lift_to_left_view_plan.json"))
    parser.add_argument("--debug-dir", type=Path, default=Path("/tmp/lift_to_left_view_debug"))
    parser.add_argument("--execute", action="store_true", help="实际运动；默认只规划")
    parser.add_argument("--auto-confirm", action="store_true")
    parser.add_argument(
        "--return-holding",
        action="store_true",
        help="观察位结束后保持扭矩并返回，不等待 NEXT/RELEASE",
    )
    parser.add_argument(
        "--stagger",
        action="store_true",
        help="观察位改回旧的 2° 多段插值；默认一步写入目标角，用空白帧等待",
    )
    parser.add_argument(
        "--blank-s",
        type=float,
        default=0.05,
        help="一步到位的空白帧间隔（秒），只轮询不到位，不插入中间目标角",
    )
    parser.add_argument(
        "--blank-frames",
        type=int,
        default=80,
        help="一步到位最多等待的空白帧数；帧少则更快进入下一步",
    )
    parser.add_argument(
        "--arrive-deg",
        type=float,
        default=5.0,
        help="一步到位判定：ID1–ID4 最大误差小于该值则结束等待",
    )
    parser.add_argument(
        "--ibvs-blank-frames",
        type=int,
        default=1,
        help="饲服每步发角后额外读几帧腕相机再进入下一步；帧多则更慢更稳",
    )
    parser.add_argument(
        "--initial-bbox",
        default="",
        help="靠近阶段直接使用的腕部框 x0,y0,x1,y1；有则跳过腕部重检",
    )
    args = parser.parse_args()

    try:
        if not 0.20 <= args.nominal_range_m <= 0.80:
            raise RuntimeError("名义距离须在 0.20 至 0.80 m")

        args.debug_dir.mkdir(parents=True, exist_ok=True)
        lift_bbox_s = str(getattr(args, "lift_bbox", "") or "").strip()
        if getattr(args, "skip_lift_detect", False):
            print("1) 跳过升降台检测，直接腕相机寻找（ID4抬尖 + ID7招手遍历）")
            cx, cy = 0.5 * args.width, 0.5 * args.height
            detection = {
                "found": True,
                "label": str(args.target),
                "confidence": 1.0,
                "pixel_center": [cx, cy],
                "bbox_px": [
                    int(cx - 40),
                    int(cy - 40),
                    int(cx + 40),
                    int(cy + 40),
                ],
                "reason": "skip_lift_detect",
            }
        elif lift_bbox_s:
            try:
                x0, y0, x1, y1 = _parse_pixel_bbox(
                    lift_bbox_s, args.width, args.height, "--lift-bbox"
                )
            except Exception as exc:
                raise RuntimeError(f"--lift-bbox 无效：{exc}") from exc
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            detection = {
                "found": True,
                "label": str(args.target),
                "confidence": 1.0,
                "pixel_center": [cx, cy],
                "bbox_px": [x0, y0, x1, y1],
                "reason": "parent_lift_bbox",
            }
            try:
                lift_jpeg = capture_jpeg(args.lift_device, args.width, args.height)
                _save_detection_image(
                    lift_jpeg, detection, args.debug_dir / "lift_detection.jpg"
                )
            except Exception as exc:
                print(f"   警告：保存升降种子框画面失败：{exc}", flush=True)
            print(
                f"1) 使用父进程升降框 {parts} center=[{cx:.1f}, {cy:.1f}] "
                f"device={args.lift_device}",
                flush=True,
            )
        else:
            print(
                f"1) 升降台相机寻找目标：{args.target!r} device={args.lift_device}",
                flush=True,
            )
            lift_jpeg, detection = _detect(
                args.lift_device, args.target, args.width, args.height
            )
            _save_detection_image(lift_jpeg, detection, args.debug_dir / "lift_detection.jpg")
            if not detection["found"] or detection["confidence"] < MIN_CONFIDENCE:
                raise RuntimeError(f"升降台相机未可靠识别目标：{detection.get('reason')}")
            print(
                f"   找到 {detection['label']} conf={detection['confidence']:.2f} "
                f"center={detection['pixel_center']}"
            )

        u_lock, v_lock = detection["pixel_center"]
        target_id1, ray_id1, lift_calib_tag = locked_target_from_lift(
            u_lock, v_lock, args.nominal_range_m
        )
        print(
            f"   升降锁定点 uv=({float(u_lock):.0f},{float(v_lock):.0f}) "
            f"目标=[{target_id1[0]:.3f},{target_id1[1]:.3f},{target_id1[2]:.3f}]m "
            f"外参={lift_calib_tag}",
            flush=True,
        )

        if not args.execute:
            seed = load_seed_pose(args.seed_pose)
            model_limits = np.degrees(AlohaMiniRobotModel.JOINT_LIMITS)
            observe, bearing, observe_meta = observation_pose(
                seed, target_id1, args, model_limits, args.width, args.height
            )
            payload = {
                "mode": "dry-run",
                "stage": args.stage,
                "strategy": "deadline5_reestimate_observe",
                "seed_pose": args.seed_pose,
                "seed_joint_deg": seed.tolist(),
                "lift_detection": detection,
                "camera_origin_id1_m": P_ID1_CAM_M.tolist(),
                "target_ray_id1": ray_id1.tolist(),
                "nominal_target_id1_m": target_id1.tolist(),
                "id1_bearing_goal_deg": bearing,
                "observation_joint_deg": observe.tolist(),
                "observation_projection": observe_meta,
                "fixed_joints_for_ibvs": ["ID5", "ID7", "gripper"],
                "debug_images": {"lift": str(args.debug_dir / "lift_detection.jpg")},
            }
            if args.stage in {"approach", "both"}:
                approach, _, approach_meta = approach_pose(
                    observe, target_id1, args, model_limits, args.width, args.height
                )
                payload["approach_joint_deg"] = approach.tolist()
                payload["approach_projection"] = approach_meta
            args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            print("dry-run 完成：未连接舵机、未发送动作。", file=sys.stderr)
            return 0

        if not args.auto_confirm:
            prompt = "输入 LIFT_TO_LEFT_VIEW 继续实机运动： "
            if input(prompt).strip() != "LIFT_TO_LEFT_VIEW":
                print("已取消。")
                return 0

        result: dict = {
            "mode": "execute",
            "stage": args.stage,
                "strategy": "deadline5_reestimate_observe",
            "lift_detection": detection,
            "target_ray_id1": ray_id1.tolist(),
            "nominal_target_id1_m": target_id1.tolist(),
            "fixed_joints_for_ibvs": ["ID5", "ID7", "gripper"],
        }
        arm: LeftArmInterface | None = None
        release_on_exit = False
        left_jpeg = b""
        left_detection: dict = {}
        try:
            arm = LeftArmInterface(LEFT_ARM_PORT)
            arm.connect()
            release_on_exit = True

            if args.stage in {"observe", "both"}:
                print("2) 规划并运动到观察位，让腕相机看见目标")
                measured = arm.get_joint_positions().astype(float)
                current, limit_notes = prepare_hold_pose(measured, arm.joint_limits)
                if limit_notes:
                    print("   当前姿态略超限位，先收回行程内再锁定: " + "; ".join(limit_notes))
                bearing = float(FIXED_OBSERVE_Q_DEG[0])
                if getattr(args, "observe_mode", "wrist7") in {"level", "sweep", "wrist7"}:
                    wrist_search = (
                        str(getattr(args, "wrist_target", "") or "").strip() or args.target
                    )
                    observe_seed = FIXED_OBSERVE_Q_DEG.copy()
                    seed_meta = {
                        "mode": "fixed_observe_pose",
                        "fixed_observe_q_deg": observe_seed.tolist(),
                        "note": "观察位=2026-10-14 摆定的左臂全角，每次先摆回这里",
                    }
                    print(
                        "   固定观察位 ID1–7 "
                        f"{observe_seed[0]:.2f}/{observe_seed[1]:.2f}/{observe_seed[2]:.2f}/"
                        f"{observe_seed[3]:.2f}/{observe_seed[4]:.2f}/{observe_seed[5]:.2f}/"
                        f"{observe_seed[6]:.2f}°；先摆到这里，再按升降画面微调，"
                        f"没看到先扫 ID7，仍没有则 ID3 每次期望实测 +2° 再扫",
                        flush=True,
                    )
                    observe, left_detection, observe_meta = observe_by_id4_raise_id7_sweep(
                        arm,
                        target=wrist_search,
                        left_device=args.left_device,
                        width=args.width,
                        height=args.height,
                        debug_dir=args.debug_dir,
                        id4_raise_deg=float(getattr(args, "observe_id4_raise_deg", 18.0)),
                        id7_step_deg=float(getattr(args, "observe_sweep_step_deg", 10.0)),
                        id7_span_deg=float(getattr(args, "observe_id7_span_deg", 50.0)),
                        seed_q_deg=observe_seed,
                        lift_bbox_px=detection.get("bbox_px"),
                        center_after=True,
                    )
                    observe_meta = {**seed_meta, **observe_meta}
                    result["wrist_search_target"] = wrist_search
                    result.update(
                        {
                            "id1_bearing_goal_deg": bearing,
                            "measured_joint_deg": measured.tolist(),
                            "start_joint_deg": current.tolist(),
                            "observation_joint_deg": observe.tolist(),
                            "observation_seed_joint_deg": observe_seed.tolist(),
                            "observation_projection": observe_meta,
                            "limit_recovery": limit_notes,
                            "observe_mode": "seed_then_id7",
                            "final_pitch_down_deg": _optical_pitch_down_deg(observe),
                            "left_camera_detection_after_observation": left_detection,
                            "debug_images": {
                                "lift": str(args.debug_dir / "lift_detection.jpg"),
                                "left_after_observe": str(
                                    args.debug_dir / "left_after_observe.jpg"
                                ),
                            },
                        }
                    )
                    try:
                        left_jpeg = (args.debug_dir / "left_after_observe.jpg").read_bytes()
                    except OSError:
                        left_jpeg = b""
                    if (
                        not left_detection.get("found")
                        or float(left_detection.get("confidence") or 0) < MIN_CONFIDENCE
                    ):
                        result["success"] = False
                        result["next_step"] = "扫视观察未可靠看到目标；机械臂仍锁定。"
                        args.output.write_text(
                            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8",
                        )
                        _background_log(json.dumps(result, ensure_ascii=False, indent=2))
                        if args.return_holding:
                            print("问答指向未复核成功，扭矩保持，进程返回。")
                            release_on_exit = False
                            return 1
                        choice = _prompt_next_or_release("保持当前锁定，不进入靠近位")
                        if choice == "RELEASE":
                            _safe_disconnect(arm, "你选择松开。")
                            release_on_exit = False
                        return 1
                    print(
                        f"   扫视观察已看到 {left_detection.get('label')} "
                        f"conf={left_detection.get('confidence')}"
                    )
                    # 锁目标=两边画面已有框：直接取红框中心做双目交会写缓存
                    range_report = _quick_stereo_lock_from_centers(
                        arm,
                        lift_device=args.lift_device,
                        lift_fallback_det=detection,
                        wrist_det=left_detection,
                        landmark=wrist_search,
                        width=args.width,
                        height=args.height,
                        debug_dir=args.debug_dir,
                    )
                    if range_report:
                        result["target_range"] = range_report
                        result["stereo_lock"] = {
                            "method": "bbox_center",
                            "landmark": wrist_search,
                            "lift_uv": range_report.get("lift_uv"),
                            "wrist_uv": range_report.get("wrist_uv"),
                        }
                    args.output.write_text(
                        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    if args.stage == "observe":
                        result["success"] = True
                        result["next_step"] = (
                            "观察+框心双目完成且扭矩保持；可 act 靠近。"
                            if range_report
                            else "观察完成但双目未写入；act 前需再测距。"
                        )
                        args.output.write_text(
                            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8",
                        )
                        _background_log(json.dumps(result, ensure_ascii=False, indent=2))
                        if args.return_holding:
                            print("观察位完成，扭矩保持，进程返回。")
                            release_on_exit = False
                            return 0
                        choice = _prompt_next_or_release("观察位完成")
                        if choice == "RELEASE":
                            _safe_disconnect(arm, "你选择松开。")
                            release_on_exit = False
                        return 0
                    # both：已有 left_detection，跳过旧投影观察，落到靠近段
                else:
                    observe, bearing, observe_meta = observation_pose(
                        current, target_id1, args, arm.joint_limits, args.width, args.height
                    )
                    observe = clamp_plan(observe, arm.joint_limits, "观察位")
                    print(
                        f"   当前 ID1-4: {measured[0]:.1f}/{measured[1]:.1f}/{measured[2]:.1f}/{measured[3]:.1f}°"
                    )
                    print(
                        f"   锁定 ID1-4: {current[0]:.1f}/{current[1]:.1f}/{current[2]:.1f}/{current[3]:.1f}°"
                    )
                    print(
                        f"   规划 ID1-4: {observe[0]:.1f}/{observe[1]:.1f}/{observe[2]:.1f}/{observe[3]:.1f}° "
                        f"(俯仰下视 {observe_meta['camera_pitch_down_deg']:.1f}°, "
                        f"ID4搜索 {observe_meta['id4_search_deg'][0]:.1f}~{observe_meta['id4_search_deg'][1]:.1f})"
                    )
                    result.update(
                        {
                            "id1_bearing_goal_deg": bearing,
                            "measured_joint_deg": measured.tolist(),
                            "start_joint_deg": current.tolist(),
                            "observation_joint_deg": observe.tolist(),
                            "observation_projection": observe_meta,
                            "limit_recovery": limit_notes,
                            "observe_mode": "project",
                        }
                    )
                    args.output.write_text(
                        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                    )
                    arm.lock_current_pose(current)
                    n_steps = 2
                    min_deg = 6.0
                    live_target = np.asarray(target_id1, dtype=float)
                    hop_log = []
                    if args.stagger:
                        move_coordinated(arm, current, observe, "阶段A：观察位")
                    else:
                        print(
                            "   估计姿态最多 2 步：残差不超过 6° 则一步走完，否则先走一半再走完",
                            flush=True,
                        )
                        for hop in range(1, n_steps + 1):
                            here = _bus_retry(lambda: arm.get_joint_positions().astype(float), "读当前位置")
                            observe, bearing, observe_meta = observation_pose(
                                here, live_target, args, arm.joint_limits, args.width, args.height
                            )
                            observe = clamp_plan(observe, arm.joint_limits, "观察位")
                            peak = float(np.max(np.abs(observe[POSE_JOINTS] - here[POSE_JOINTS])))
                            print(
                                f"   估计{hop}/{n_steps}: 当前 {here[0]:.1f}/{here[1]:.1f}/{here[2]:.1f}/{here[3]:.1f}° → "
                                f"目标 {observe[0]:.1f}/{observe[1]:.1f}/{observe[2]:.1f}/{observe[3]:.1f}° "
                                f"(峰值 {peak:.1f}°)"
                            )
                            if peak <= args.arrive_deg:
                                print(f"   已在观察位误差内，第 {hop} 步前结束")
                                hop_log.append({"step": hop, "skipped": True, "peak_deg": peak})
                                break
                            waypoint, a_vec, b_vec = waypoint_from_estimate(
                                here, observe, hop, n_steps, min_deg
                            )
                            waypoint = clamp_plan(waypoint, arm.joint_limits, "观察位")
                            print(
                                f"   执行{hop}/{n_steps}: a={np.round(a_vec, 1).tolist()} "
                                f"b={np.round(b_vec, 1).tolist()}"
                            )
                            move_oneshot(
                                arm,
                                here,
                                waypoint,
                                f"观察位 {hop}/{n_steps}",
                                blank_s=args.blank_s,
                                blank_frames=args.blank_frames,
                                arrive_deg=args.arrive_deg,
                            )
                            hop_log.append(
                                {
                                    "step": hop,
                                    "a_deg": a_vec.tolist(),
                                    "b_deg": b_vec.tolist(),
                                    "waypoint_deg": waypoint[POSE_JOINTS].tolist(),
                                    "estimate_deg": observe[POSE_JOINTS].tolist(),
                                }
                            )
                            if hop < n_steps:
                                refreshed, new_det = reestimate_observe_target(
                                    args, args.width, args.height
                                )
                                if refreshed is not None:
                                    live_target = refreshed
                                    detection = new_det
                                    result["lift_detection"] = new_det
                                    print(
                                        f"   更新估计: {new_det.get('label')} "
                                        f"center={new_det.get('pixel_center')} conf={new_det.get('confidence')}"
                                    )
                                else:
                                    print("   本步未能更新视觉估计，沿用上一目标点")
                    result["observe_hops"] = hop_log
                    result["observation_joint_deg"] = observe.tolist()
                    result["observation_projection"] = observe_meta

                    print("3) 腕相机复核目标是否入画（扭矩保持开启）")
                    left_jpeg, left_detection = _detect(
                        args.left_device, args.target, args.width, args.height
                    )
                    _save_detection_image(
                        left_jpeg, left_detection, args.debug_dir / "left_after_observe.jpg"
                    )
                    result["left_camera_detection_after_observation"] = left_detection
                    result["debug_images"] = {
                        "lift": str(args.debug_dir / "lift_detection.jpg"),
                        "left_after_observe": str(args.debug_dir / "left_after_observe.jpg"),
                    }
                    if not left_detection["found"] or left_detection["confidence"] < MIN_CONFIDENCE:
                        result["success"] = False
                        result["next_step"] = "目标未可靠进入左腕画面；机械臂仍锁定，由你选择是否松开。"
                        args.output.write_text(
                            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                        )
                        _background_log(json.dumps(result, ensure_ascii=False, indent=2))
                        if args.return_holding:
                            print("问答指向未复核成功，扭矩保持，进程返回。")
                            release_on_exit = False
                            return 1
                        choice = _prompt_next_or_release("保持当前锁定，不进入靠近位")
                        if choice == "RELEASE":
                            _safe_disconnect(arm, "你选择松开。")
                            release_on_exit = False
                        else:
                            print("继续保持锁定。结束进程前请再运行一次并选 RELEASE，或 Ctrl+C 后扶住。")
                        return 1
                print(
                    f"   腕相机已看到 {left_detection['label']} "
                    f"conf={left_detection['confidence']:.2f}"
                )
                try:
                    q_now = arm.get_joint_positions().astype(float)
                    range_est = TargetRangeEstimator()
                    # A 地标双图 + B 小模型核对 + D 软门禁
                    lift_stereo_jpeg = capture_jpeg(
                        args.lift_device, args.width, args.height
                    )
                    wrist_stereo_jpeg = left_jpeg
                    loc = localize_stereo_correspondence(
                        lift_stereo_jpeg,
                        wrist_stereo_jpeg,
                        args.target,
                        lift_wh=(args.width, args.height),
                        wrist_wh=(args.width, args.height),
                    )
                    pair = loc.get("pair") or {}
                    result["stereo_pair_detection"] = {
                        "found": loc.get("found"),
                        "accept": loc.get("accept"),
                        "landmark": loc.get("landmark"),
                        "label": pair.get("label"),
                        "confidence": pair.get("confidence"),
                        "reason": pair.get("reason"),
                        "on_feature": pair.get("on_feature"),
                        "lift": pair.get("lift"),
                        "wrist": pair.get("wrist"),
                        "method": loc.get("method"),
                        "verify": loc.get("verify"),
                        "gates": loc.get("gates"),
                    }
                    _save_detection_image(
                        lift_stereo_jpeg,
                        pair.get("lift") or {},
                        args.debug_dir / "lift_stereo_pair.jpg",
                    )
                    _save_detection_image(
                        wrist_stereo_jpeg,
                        pair.get("wrist") or {},
                        args.debug_dir / "wrist_stereo_pair.jpg",
                    )
                    verify = loc.get("verify") or {}
                    if not verify.get("skipped"):
                        print(
                            f"   核对[{verify.get('model')}] ok={verify.get('ok')} "
                            f"{verify.get('reason','')} ({float(verify.get('elapsed_s') or 0):.1f}s)",
                            flush=True,
                        )
                    if loc.get("accept") and loc.get("lift_uv") and loc.get("wrist_uv"):
                        lift_uv = loc["lift_uv"]
                        wrist_uv = loc["wrist_uv"]
                        print(
                            f"   双图对应地标={loc.get('landmark')!r} "
                            f"lift_uv={lift_uv} wrist_uv={wrist_uv}",
                            flush=True,
                        )
                        range_report = range_est.update_from_views(
                            q_now, lift_uv, wrist_uv
                        )
                        # 交会后再跑含残差的软门禁
                        residual = range_report.get("ray_residual_m")
                        gates2 = stereo_soft_gates(
                            pair, residual_m=residual, verify=verify
                        )
                        result["stereo_pair_detection"]["gates_after_tri"] = gates2
                        if range_est.has_measurement and not gates2.get("ok"):
                            print(
                                f"   ⚠ 软门禁未过 {gates2.get('failed')}，"
                                f"丢弃本次双目测量，靠近时再交会",
                                flush=True,
                            )
                            range_est.target_id1 = None
                            range_est.latest = {
                                **range_report,
                                "quality": "soft_gate_reject",
                                "wrist_depth_m": None,
                                "pending_reason": f"soft_gate:{gates2.get('failed')}",
                            }
                            from target_range import save_latest

                            save_latest(range_est.latest)
                            range_report = range_est.latest
                        else:
                            range_report = dict(range_report)
                            range_report["stereo_landmark"] = loc.get("landmark")
                            range_report["stereo_pair_method"] = loc.get("method")
                            range_report["stereo_verify"] = {
                                "ok": verify.get("ok"),
                                "model": verify.get("model"),
                                "skipped": verify.get("skipped"),
                            }
                    else:
                        lift_uv = detection["pixel_center"]
                        wrist_uv = left_detection["pixel_center"]
                        print(
                            f"   ⚠ 双图/核对未接受，回退分次框心："
                            f"gates={loc.get('gates',{}).get('failed')} "
                            f"verify={verify.get('reason') or pair.get('reason')}",
                            flush=True,
                        )
                        range_report = range_est.update_from_views(
                            q_now, lift_uv, wrist_uv
                        )
                    result["target_range"] = range_report
                    if range_est.has_measurement:
                        result["nominal_target_id1_m"] = range_report["target_id1_m"]
                        if isinstance(result.get("observation_projection"), dict):
                            result["observation_projection"]["predicted_depth_m"] = range_report[
                                "wrist_depth_m"
                            ]
                            result["observation_projection"]["predicted_distance_m"] = range_report[
                                "wrist_distance_m"
                            ]
                            result["observation_projection"]["depth_source"] = range_report["method"]
                        lm = loc.get("landmark") or ""
                        lm_txt = f"，地标={lm}" if lm else ""
                        print(
                            f"   距离 {range_report['method']}：深度Z {range_report['wrist_depth_m']*1000:.0f}mm，"
                            f"直线距离 {range_report['wrist_distance_m']*1000:.0f}mm{lm_txt}"
                        )
                    else:
                        print(
                            f"   距离未测到，不写假定深度。"
                            f"{range_report.get('pending_reason') or ''}"
                        )
                except Exception as exc:
                    print(f"   距离初始化未成功，靠近时再试：{exc}")
                result["success"] = True
                result["next_step"] = "观察位完成且扭矩保持；等待选择靠近或松开。"
                args.output.write_text(
                    json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
                _background_log(json.dumps(result, ensure_ascii=False, indent=2))
                if args.return_holding:
                    print("问答指向完成，扭矩保持，不进入靠近。")
                    release_on_exit = False
                    return 0
                choice = _prompt_next_or_release("进入靠近+饲服（画面跟踪，不再离线算关节）")
                if choice == "RELEASE":
                    result["operator_choice"] = "RELEASE"
                    args.output.write_text(
                        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                    )
                    _safe_disconnect(arm, "你选择松开。")
                    release_on_exit = False
                    return 0
                result["operator_choice"] = "NEXT"
                args.stage = "both"

            do_approach = args.stage in {"approach", "both"}
            if do_approach:
                print("4) 画面跟踪靠近：居中饲服与沿光轴靠近同时进行（扭矩保持，循环内不用 AI）")
                seed_bbox = None
                if str(getattr(args, "initial_bbox", "") or "").strip():
                    try:
                        seed_bbox = _parse_pixel_bbox(
                            str(args.initial_bbox), args.width, args.height, "--initial-bbox"
                        )
                    except (TypeError, ValueError, OverflowError) as exc:
                        raise RuntimeError(f"--initial-bbox 无效：{exc}") from exc
                if seed_bbox is not None:
                    left_jpeg = capture_jpeg(args.left_device, args.width, args.height)
                    left_detection = {
                        "found": True,
                        "label": args.target,
                        "confidence": 1.0,
                        "reason": "使用调用方给定的腕部框",
                        "bbox_px": seed_bbox,
                        "pixel_center": [
                            round((seed_bbox[0] + seed_bbox[2]) / 2, 1),
                            round((seed_bbox[1] + seed_bbox[3]) / 2, 1),
                        ],
                    }
                    _save_detection_image(
                        left_jpeg, left_detection, args.debug_dir / "left_before_approach.jpg"
                    )
                    print(
                        f"   使用给定腕部框 {seed_bbox} center={left_detection['pixel_center']}"
                    )
                elif args.stage == "approach" or not left_detection.get("bbox_px"):
                    left_jpeg, left_detection = _detect(
                        args.left_device, args.target, args.width, args.height
                    )
                    _save_detection_image(
                        left_jpeg, left_detection, args.debug_dir / "left_before_approach.jpg"
                    )
                    if not left_detection["found"] or left_detection["confidence"] < MIN_CONFIDENCE:
                        raise RuntimeError(f"腕相机未看到目标，无法开始靠近：{left_detection.get('reason')}")
                if not left_detection.get("bbox_px"):
                    raise RuntimeError("没有观察位检出框，无法初始化跟踪")
                initial_frame = cv2.imdecode(
                    np.frombuffer(left_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR
                )
                if initial_frame is None:
                    raise RuntimeError("无法解码观察位腕相机图像，拒绝靠近")
                approach_report = run_visual_approach(
                    arm,
                    initial_frame=initial_frame,
                    initial_bbox=left_detection["bbox_px"],
                    initial_center=left_detection.get("pixel_center"),
                    left_device=args.left_device,
                    width=args.width,
                    height=args.height,
                    target_depth_m=args.approach_target_depth_m,
                    claw_clearance_m=args.claw_clearance_m,
                    max_steps=args.approach_max_steps,
                    min_step_deg=1.5,
                    debug_dir=args.debug_dir,
                    lift_uv=detection.get("pixel_center"),
                    blank_frames=args.ibvs_blank_frames,
                    max_joint_vel=4.0,
                    servo_gain=0.35,
                )
                result["visual_approach"] = {
                    key: value
                    for key, value in approach_report.items()
                    if key != "steps"
                }
                result["visual_approach_steps"] = approach_report.get("steps", [])
                if isinstance(approach_report.get("target_range"), dict):
                    result["target_range"] = approach_report["target_range"]
                result["success"] = bool(approach_report.get("success"))
                result["next_step"] = "靠近+饲服完成，机械臂仍锁定。"
                # 靠近后刷新一张腕部图，供问答第二段复核。
                try:
                    after_jpeg = capture_jpeg(args.left_device, args.width, args.height)
                    (args.debug_dir / "left_after_observe.jpg").write_bytes(after_jpeg)
                    result.setdefault("debug_images", {})["left_after_observe"] = str(
                        args.debug_dir / "left_after_observe.jpg"
                    )
                except Exception as exc:
                    print(f"   靠近后抓腕部图失败：{exc}", file=sys.stderr)
                args.output.write_text(
                    json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
                _background_log(json.dumps(result, ensure_ascii=False, indent=2))
                if args.return_holding:
                    print("问答对准完成，扭矩保持，进程返回。")
                    release_on_exit = False
                    return 0 if result["success"] else 1
                while True:
                    choice = _prompt_next_or_release("继续保持锁定")
                    if choice == "RELEASE":
                        _safe_disconnect(arm, "你选择松开。")
                        release_on_exit = False
                        break
                    print("仍保持锁定。要松开时输入 RELEASE，并先扶住左臂。")
                return 0 if result["success"] else 1

            raise RuntimeError(f"未知 stage: {args.stage}")
        except KeyboardInterrupt:
            print("\n收到 Ctrl+C。")
            if args.return_holding:
                release_on_exit = False
                print("return_holding：中断后仍保持扭矩（请确认已扶住）。", flush=True)
                try:
                    if arm is not None and getattr(arm, "bus", None) is not None:
                        arm.bus.disconnect(disable_torque=False)
                        arm.bus = None
                except Exception as exc2:
                    print(f"保持扭矩断开失败：{exc2}", file=sys.stderr)
            return 1
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            if args.return_holding:
                release_on_exit = False
                print("return_holding：异常后仍保持扭矩，不松开。", flush=True)
                try:
                    if arm is not None and getattr(arm, "bus", None) is not None:
                        arm.bus.disconnect(disable_torque=False)
                        arm.bus = None
                except Exception as exc2:
                    print(f"保持扭矩断开失败：{exc2}", file=sys.stderr)
            return 1
        finally:
            if release_on_exit:
                _safe_disconnect(arm, "程序结束，")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
