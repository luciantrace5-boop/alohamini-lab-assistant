#!/usr/bin/env python3
"""目标距离：只发布交会出来的结果，不写假定深度。

主路径只有升降台/腕相机双目交会（两射线在前方且残差小）。
测到三维点后：
- 每步优先再用双目更新；新点与可信旧点加权融合，禁止新结果完全覆盖旧锚点
- 双目失败时保留上一帧双目三维点，用当前关节角 FK 刷新腕深/ahead（不臆造新深度）

腕相机自身运动交会默认关闭（光轴前进时横移过小、可信度低）。
需要诊断时可设 ACT_WRIST_MOTION_STEREO=1。

其他程序读：
    ~/.cache/lerobot/target_range.json
    或 /tmp/alohamini_target_range.json
没有测量时不要把 null 当成 20/40/60cm。
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np

from lerobot.cerebellum.robot_model import AlohaMiniRobotModel

LIFT_K_PATH = Path.home() / ".cache/lerobot/lift_camera_intrinsics.npz"
LEFT_K_PATH = Path.home() / ".cache/lerobot/camera_intrinsics.npz"
HANDEYE_PATH = Path.home() / ".cache/lerobot/hand_eye_calibration.npz"
MEASURED_LIFT_PATH = Path.home() / ".config/alohamini/lift_camera_base_calibration.json"
CACHE_PATH = Path.home() / ".cache/lerobot/target_range.json"
TMP_PATH = Path("/tmp/alohamini_target_range.json")

MAX_CACHE_AGE_S = 30 * 60
# 任务级隔离：新任务换 task_id 并清空文件；load 时必须同 id
_TASK_ID_ENV = "LAB_QA_TASK_ID"


def current_task_id() -> str:
    return str(os.environ.get(_TASK_ID_ENV) or "").strip()


def begin_range_task(task_id: str | None = None) -> str:
    """开始新任务：分配 task_id、清空旧测距缓存。同任务内后续测距才可复用。"""
    import uuid

    tid = str(task_id or "").strip() or uuid.uuid4().hex[:12]
    os.environ[_TASK_ID_ENV] = tid
    clear_range_cache()
    return tid


def clear_range_cache() -> None:
    for path in (CACHE_PATH, TMP_PATH):
        try:
            if path.exists():
                path.unlink()
        except OSError:
            pass
MIN_DEPTH_M = 0.10
MAX_DEPTH_M = 1.20
MAX_STEREO_RESIDUAL_M = float(os.environ.get("ACT_STEREO_MAX_RESIDUAL_M", "0.08"))
MIN_MOTION_BASELINE_M = 0.015
MAX_MOTION_RESIDUAL_M = 0.035
# 运动交会关键帧（仅 ACT_WRIST_MOTION_STEREO=1 时用）
MAX_MOTION_KEYFRAMES = 10
KEYFRAME_MIN_ORIGIN_DELTA_M = 0.010
# 双目更新：跳变过大则拒收；新点权重有上限，不能完全盖掉可信旧点
MAX_STEREO_JUMP_M = float(os.environ.get("ACT_STEREO_JUMP_M", "0.12"))
STEREO_BLEND_W_MIN = float(os.environ.get("ACT_STEREO_BLEND_W_MIN", "0.15"))
STEREO_BLEND_W_MAX = float(os.environ.get("ACT_STEREO_BLEND_W_MAX", "0.40"))
ENABLE_WRIST_MOTION_STEREO = os.environ.get("ACT_WRIST_MOTION_STEREO", "0").strip() == "1"
FAKE_METHODS = {"wrist_ray_seed", "pending_motion"}


def _stereo_trust(residual_m: float | None) -> float:
    """残差越小越可信；无残差时给中等先验。"""
    if residual_m is None:
        return 0.55
    return float(np.clip(1.0 - float(residual_m) / MAX_STEREO_RESIDUAL_M, 0.05, 1.0))


def _blend_stereo_target(
    old: np.ndarray,
    new: np.ndarray,
    old_residual_m: float | None,
    new_residual_m: float | None,
) -> tuple[np.ndarray, float]:
    """旧锚点与新双目点加权；新点权重夹在 [W_MIN, W_MAX]，避免一次覆盖。"""
    t_old = _stereo_trust(old_residual_m)
    t_new = _stereo_trust(new_residual_m)
    w_new = float(t_new / (t_old + t_new + 1e-9))
    w_new = float(np.clip(w_new, STEREO_BLEND_W_MIN, STEREO_BLEND_W_MAX))
    blended = (1.0 - w_new) * np.asarray(old, dtype=float) + w_new * np.asarray(
        new, dtype=float
    )
    return blended, w_new


def _anchor_residual_m(report: dict | None) -> float | None:
    if not report:
        return None
    for key in ("stereo_anchor_residual_m", "ray_residual_m"):
        val = report.get(key)
        if val is not None:
            return float(val)
    return None


def _load_camera(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        raise RuntimeError(f"缺少相机内参：{path}")
    data = np.load(path)
    K = np.asarray(data["K"], dtype=float)
    if "dist" in data.files:
        dist = np.asarray(data["dist"], dtype=float).reshape(-1)
    elif "distortion" in data.files:
        dist = np.asarray(data["distortion"], dtype=float).reshape(-1)
    else:
        dist = np.zeros(5)
    return K, dist


def _load_handeye() -> np.ndarray:
    if not HANDEYE_PATH.exists():
        raise RuntimeError(f"缺少手眼外参：{HANDEYE_PATH}")
    data = np.load(HANDEYE_PATH)
    if "T_cam2ee" in data.files:
        return np.asarray(data["T_cam2ee"], dtype=float)
    return np.linalg.inv(np.asarray(data["T_ee2cam"], dtype=float))


def lift_camera_pose() -> tuple[np.ndarray, np.ndarray, str]:
    """升降相机相对左臂 ID1/base 的外参。

    标定文件可能是：
    - 旧格式：顶层直接有 T_base_lift_camera
    - calibrate_lift_dual_camera.py 写出的：{calibrations:[{T_base_lift_camera, lift_raw_tick, ...}]}

    不合格实测（spread 过大）一律忽略，回退到口述/模型外参；口述只有厘米级误差，
    不能也不该被一份坏标定换成半米级乱解。
    """
    # stereoCalibrate 主结果：信 stereo_rms；旧文件无 rms 时才看逐帧 PnP spread。
    max_stereo_rms_px = 5.0
    max_spread_mm_legacy = 20.0
    if MEASURED_LIFT_PATH.exists():
        payload = json.loads(MEASURED_LIFT_PATH.read_text(encoding="utf-8"))
        entry = None
        if isinstance(payload.get("T_base_lift_camera"), list):
            entry = payload
        else:
            cals = payload.get("calibrations") or []
            if cals:
                entry = cals[-1]
        if entry and isinstance(entry.get("T_base_lift_camera"), list):
            stereo_rms = entry.get("stereo_rms_px")
            if stereo_rms is None:
                stereo_rms = payload.get("stereo_rms_px")
            spread = entry.get("translation_spread_max_mm")
            if spread is None:
                spread = payload.get("translation_spread_max_mm")
            accept = False
            if stereo_rms is not None:
                accept = float(stereo_rms) <= max_stereo_rms_px
            elif spread is None or float(spread) <= max_spread_mm_legacy:
                accept = True
            if accept:
                T = np.asarray(entry["T_base_lift_camera"], dtype=float)
                tick = entry.get("lift_raw_tick")
                tag = "measured_base_calibration"
                if tick is not None:
                    tag = f"measured_base_calibration(tick={tick})"
                if stereo_rms is not None:
                    tag = f"{tag},stereo_rms={float(stereo_rms):.2f}px"
                return T[:3, :3].copy(), T[:3, 3].copy(), tag
    return (
        np.asarray(AlohaMiniRobotModel.LIFT_CAMERA_ROTATION_FROM_LEFT_ID1, dtype=float),
        np.asarray(AlohaMiniRobotModel.LIFT_CAMERA_POSITION_FROM_LEFT_ID1_M, dtype=float),
        "model_extrinsics",
    )


def pixel_to_ray(K: np.ndarray, dist: np.ndarray, uv) -> np.ndarray:
    u, v = float(uv[0]), float(uv[1])
    point = cv2.undistortPoints(np.array([[[u, v]]], np.float32), K, dist)[0, 0]
    ray = np.array([point[0], point[1], 1.0], dtype=float)
    return ray / np.linalg.norm(ray)


def wrist_camera_pose(q_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    robot = AlohaMiniRobotModel()
    T = robot.forward_kinematics(np.radians(np.asarray(q_deg, dtype=float))) @ _load_handeye()
    return T, T[:3, 3].copy(), T[:3, 2].copy()


def closest_points_on_rays(
    origin_a: np.ndarray, dir_a: np.ndarray, origin_b: np.ndarray, dir_b: np.ndarray
) -> tuple[np.ndarray, float, float, float]:
    da = dir_a / np.linalg.norm(dir_a)
    db = dir_b / np.linalg.norm(dir_b)
    w0 = origin_a - origin_b
    a = float(np.dot(da, da))
    b = float(np.dot(da, db))
    c = float(np.dot(db, db))
    d = float(np.dot(da, w0))
    e = float(np.dot(db, w0))
    denom = a * c - b * b
    if abs(denom) < 1e-10:
        raise RuntimeError("两射线近乎平行，无法交会测距")
    t_a = (b * e - c * d) / denom
    t_b = (a * e - b * d) / denom
    p_a = origin_a + t_a * da
    p_b = origin_b + t_b * db
    residual = float(np.linalg.norm(p_a - p_b))
    return 0.5 * (p_a + p_b), residual, float(t_a), float(t_b)


def _camera_depth(T_id1_cam: np.ndarray, target_id1: np.ndarray) -> tuple[float, float, np.ndarray]:
    p_cam = np.linalg.inv(T_id1_cam) @ np.append(target_id1, 1.0)
    xyz = p_cam[:3]
    return float(xyz[2]), float(np.linalg.norm(xyz)), xyz


def _is_measurement(report: dict | None) -> bool:
    if not report:
        return False
    if report.get("method") in FAKE_METHODS:
        return False
    if report.get("target_id1_m") is None or report.get("wrist_depth_m") is None:
        return False
    return True


def _report(
    method: str,
    q_deg,
    T_wrist: np.ndarray,
    origin_wrist: np.ndarray,
    axis_wrist: np.ndarray,
    target: np.ndarray,
    *,
    quality: str = "ok",
    residual: float | None = None,
    lift_uv=None,
    wrist_uv=None,
    extra: dict | None = None,
) -> dict:
    depth, distance, xyz_cam = _camera_depth(T_wrist, target)
    payload = {
        "method": method,
        "quality": quality,
        "target_id1_m": np.asarray(target, dtype=float).reshape(3).tolist(),
        "wrist_camera_position_id1_m": origin_wrist.tolist(),
        "wrist_optical_axis_id1": axis_wrist.tolist(),
        "wrist_depth_m": depth,
        "wrist_distance_m": distance,
        "target_in_wrist_camera_m": xyz_cam.tolist(),
        "ray_residual_m": residual,
        "q_deg": np.asarray(q_deg, dtype=float).reshape(-1).tolist(),
        "lift_uv": None if lift_uv is None else [float(lift_uv[0]), float(lift_uv[1])],
        "wrist_uv": None if wrist_uv is None else [float(wrist_uv[0]), float(wrist_uv[1])],
        "updated_at": time.time(),
    }
    if extra:
        payload.update(extra)
    return payload


def pending_report(q_deg, wrist_uv=None, lift_uv=None, reason: str | None = None) -> dict:
    T_wrist, origin_wrist, axis_wrist = wrist_camera_pose(q_deg)
    return {
        "method": "pending_motion",
        "quality": "unknown",
        "target_id1_m": None,
        "wrist_camera_position_id1_m": origin_wrist.tolist(),
        "wrist_optical_axis_id1": axis_wrist.tolist(),
        "wrist_depth_m": None,
        "wrist_distance_m": None,
        "target_in_wrist_camera_m": None,
        "ray_residual_m": None,
        "q_deg": np.asarray(q_deg, dtype=float).reshape(-1).tolist(),
        "lift_uv": None if lift_uv is None else [float(lift_uv[0]), float(lift_uv[1])],
        "wrist_uv": None if wrist_uv is None else [float(wrist_uv[0]), float(wrist_uv[1])],
        "pending_reason": reason,
        "updated_at": time.time(),
    }


def triangulate_lift_wrist(q_deg: np.ndarray, lift_uv, wrist_uv) -> dict:
    lift_k, lift_dist = _load_camera(LIFT_K_PATH)
    left_k, left_dist = _load_camera(LEFT_K_PATH)
    R_lift, origin_lift, lift_source = lift_camera_pose()
    ray_lift = R_lift @ pixel_to_ray(lift_k, lift_dist, lift_uv)
    T_wrist, origin_wrist, axis_wrist = wrist_camera_pose(q_deg)
    ray_wrist = T_wrist[:3, :3] @ pixel_to_ray(left_k, left_dist, wrist_uv)
    point, residual, t_lift, t_wrist = closest_points_on_rays(
        origin_lift, ray_lift, origin_wrist, ray_wrist
    )
    extra = {
        "lift_extrinsic_source": lift_source,
        "t_lift_m": t_lift,
        "t_wrist_m": t_wrist,
    }
    if t_lift < 0.08 or t_wrist < 0.08:
        raise RuntimeError(
            f"双目交会不在两相机前方：t_lift={t_lift:.3f}m t_wrist={t_wrist:.3f}m "
            f"residual={residual*1000:.0f}mm lift_ext={lift_source}"
        )
    if residual > MAX_STEREO_RESIDUAL_M:
        raise RuntimeError(
            f"双目交会残差 {residual*1000:.0f}mm（上限 {MAX_STEREO_RESIDUAL_M*1000:.0f}mm），"
            f"升降台外参来源={lift_source}，还不够准"
        )
    depth, _, _ = _camera_depth(T_wrist, point)
    if not MIN_DEPTH_M <= depth <= MAX_DEPTH_M:
        raise RuntimeError(f"双目交会深度 {depth*1000:.0f}mm 超出可信范围")
    return _report(
        "stereo_triangulation",
        q_deg,
        T_wrist,
        origin_wrist,
        axis_wrist,
        point,
        residual=residual,
        lift_uv=lift_uv,
        wrist_uv=wrist_uv,
        extra=extra,
    )


def triangulate_wrist_motion(q1, uv1, q2, uv2) -> dict:
    left_k, left_dist = _load_camera(LEFT_K_PATH)
    T1, o1, _ = wrist_camera_pose(q1)
    T2, o2, axis2 = wrist_camera_pose(q2)
    r1 = T1[:3, :3] @ pixel_to_ray(left_k, left_dist, uv1)
    r2 = T2[:3, :3] @ pixel_to_ray(left_k, left_dist, uv2)
    baseline = float(np.linalg.norm(o2 - o1))
    if baseline < MIN_MOTION_BASELINE_M:
        raise RuntimeError(f"腕相机基线只有 {baseline*1000:.0f}mm，运动交会还不稳定")
    point, residual, t1, t2 = closest_points_on_rays(o1, r1, o2, r2)
    if t1 < 0.08 or t2 < 0.08:
        raise RuntimeError(f"运动交会不在相机前方：t1={t1:.3f}m t2={t2:.3f}m")
    if residual > MAX_MOTION_RESIDUAL_M:
        raise RuntimeError(f"运动交会残差 {residual*1000:.0f}mm")
    depth, _, _ = _camera_depth(T2, point)
    if not MIN_DEPTH_M <= depth <= MAX_DEPTH_M:
        raise RuntimeError(f"运动交会深度 {depth*1000:.0f}mm 超出范围")
    return _report(
        "wrist_motion_stereo",
        q2,
        T2,
        o2,
        axis2,
        point,
        residual=residual,
        wrist_uv=uv2,
        extra={"t1_m": t1, "t2_m": t2, "baseline_m": baseline},
    )


class TargetRangeEstimator:
    def __init__(self) -> None:
        self.latest: dict = {}
        self.target_id1: np.ndarray | None = None
        self.lift_uv = None
        self.prev_q: np.ndarray | None = None
        self.prev_wrist_uv = None
        self.anchor_q: np.ndarray | None = None
        self.anchor_wrist_uv = None
        # [(q, uv, origin_xyz), ...] 按相机光心位移挑关键帧，供运动交会
        self.keyframes: list[tuple[np.ndarray, list[float], np.ndarray]] = []

    @property
    def has_measurement(self) -> bool:
        return self.target_id1 is not None and _is_measurement(self.latest)

    def measured_depth_m(self) -> float | None:
        if not self.has_measurement:
            return None
        return float(self.latest["wrist_depth_m"])

    def _remember_view(self, q_deg, wrist_uv) -> None:
        if wrist_uv is None:
            return
        q = np.asarray(q_deg, dtype=float).reshape(-1).copy()
        uv = [float(wrist_uv[0]), float(wrist_uv[1])]
        if self.anchor_q is None:
            self.anchor_q = q
            self.anchor_wrist_uv = uv
        self.prev_q = q
        self.prev_wrist_uv = uv
        try:
            _, origin, _ = wrist_camera_pose(q)
        except Exception:
            return
        if not self.keyframes:
            self.keyframes.append((q, uv, origin.copy()))
            return
        last_o = self.keyframes[-1][2]
        if float(np.linalg.norm(origin - last_o)) >= KEYFRAME_MIN_ORIGIN_DELTA_M:
            self.keyframes.append((q, uv, origin.copy()))
            if len(self.keyframes) > MAX_MOTION_KEYFRAMES:
                self.keyframes = self.keyframes[-MAX_MOTION_KEYFRAMES:]

    def _commit_measurement(self, report: dict, q_deg, wrist_uv=None) -> dict:
        self.target_id1 = np.asarray(report["target_id1_m"], dtype=float)
        self.latest = report
        self._remember_view(q_deg, wrist_uv)
        save_latest(report)
        return report

    def _commit_pending(self, q_deg, wrist_uv=None, reason: str | None = None) -> dict:
        self.target_id1 = None
        report = pending_report(q_deg, wrist_uv=wrist_uv, lift_uv=self.lift_uv, reason=reason)
        self.latest = report
        self._remember_view(q_deg, wrist_uv)
        save_latest(report)
        return report

    def update_from_views(self, q_deg, lift_uv, wrist_uv) -> dict:
        self.lift_uv = None if lift_uv is None else [float(lift_uv[0]), float(lift_uv[1])]
        if lift_uv is None:
            if self.has_measurement:
                return self.update_after_motion(q_deg, wrist_uv=wrist_uv)
            return self._commit_pending(
                q_deg, wrist_uv, reason="只有腕相机像素，需要升降台像素做双目交会"
            )
        try:
            stereo = triangulate_lift_wrist(q_deg, lift_uv, wrist_uv)
        except RuntimeError as exc:
            if self.has_measurement:
                # 已有锚点：失败则 FK 刷新距离，不丢三维点
                return self.update_after_motion(q_deg, wrist_uv=wrist_uv)
            return self._commit_pending(q_deg, wrist_uv, reason=str(exc))

        new_point = np.asarray(stereo["target_id1_m"], dtype=float)
        new_res = stereo.get("ray_residual_m")
        if self.has_measurement and self.target_id1 is not None:
            old = np.asarray(self.target_id1, dtype=float).reshape(3)
            old_res = _anchor_residual_m(self.latest)
            jump = float(np.linalg.norm(new_point - old))
            if jump > MAX_STEREO_JUMP_M:
                report = self.update_after_motion(q_deg, wrist_uv=wrist_uv)
                report = dict(report)
                report["stereo_reason"] = (
                    f"初始双目跳变 {jump*1000:.0f}mm＞{MAX_STEREO_JUMP_M*1000:.0f}mm，保留旧锚点"
                )
                report["rejected_stereo_target_id1_m"] = new_point.tolist()
                self.latest = report
                save_latest(report)
                return report
            blended, w_new = _blend_stereo_target(old, new_point, old_res, new_res)
            T_wrist, origin_wrist, axis_wrist = wrist_camera_pose(q_deg)
            report = _report(
                "stereo_update",
                q_deg,
                T_wrist,
                origin_wrist,
                axis_wrist,
                blended,
                residual=float(new_res) if new_res is not None else None,
                lift_uv=self.lift_uv,
                wrist_uv=wrist_uv,
                extra={
                    "stereo_blend_w_new": w_new,
                    "stereo_jump_m": jump,
                    "stereo_anchor_residual_m": float(new_res)
                    if new_res is not None
                    else old_res,
                    "t_lift_m": stereo.get("t_lift_m"),
                    "t_wrist_m": stereo.get("t_wrist_m"),
                    "lift_extrinsic_source": stereo.get("lift_extrinsic_source"),
                },
            )
            return self._commit_measurement(report, q_deg, wrist_uv)

        stereo["lift_uv"] = self.lift_uv
        stereo["stereo_anchor_residual_m"] = new_res
        return self._commit_measurement(stereo, q_deg, wrist_uv)

    def update_stereo(self, q_deg, lift_uv, wrist_uv) -> dict:
        return self.update_from_views(q_deg, lift_uv, wrist_uv)

    def _try_motion_stereo(self, q_deg, wrist_uv) -> dict | None:
        """腕相机运动交会（默认禁用）。横移过小时基线弱，勿作主路径。"""
        if not ENABLE_WRIST_MOTION_STEREO:
            return None
        if wrist_uv is None:
            return None
        last_error = None
        pairs: list[tuple[np.ndarray, list[float]]] = []
        for q_ref, uv_ref, _origin in self.keyframes:
            pairs.append((q_ref, uv_ref))
        if self.anchor_q is not None and self.anchor_wrist_uv is not None:
            pairs.append((self.anchor_q, self.anchor_wrist_uv))
        if self.prev_q is not None and self.prev_wrist_uv is not None:
            pairs.append((self.prev_q, self.prev_wrist_uv))
        uniq: list[tuple[np.ndarray, list[float]]] = []
        for q_ref, uv_ref in pairs:
            if any(float(np.linalg.norm(q_ref - q0)) < 0.05 for q0, _ in uniq):
                continue
            uniq.append((q_ref, uv_ref))
        best = None
        best_baseline = -1.0
        for q_ref, uv_ref in uniq:
            try:
                report = triangulate_wrist_motion(q_ref, uv_ref, q_deg, wrist_uv)
                bl = float((report.get("baseline_m") or 0.0))
                if bl > best_baseline:
                    best = report
                    best_baseline = bl
            except RuntimeError as exc:
                last_error = str(exc)
        if best is not None:
            return best
        if last_error and self.latest is not None:
            self.latest = dict(self.latest)
            self.latest["motion_stereo_reason"] = last_error
        return None

    def update_after_motion(self, q_deg, wrist_uv=None) -> dict:
        """关节角变化后刷新距离：优先双目加权更新；失败则 FK 沿用旧三维锚点。"""
        if not self.has_measurement:
            if self.lift_uv is not None and wrist_uv is not None:
                try:
                    stereo = triangulate_lift_wrist(q_deg, self.lift_uv, wrist_uv)
                    stereo["lift_uv"] = self.lift_uv
                    stereo["stereo_anchor_residual_m"] = stereo.get("ray_residual_m")
                    return self._commit_measurement(stereo, q_deg, wrist_uv)
                except RuntimeError as exc:
                    return self._commit_pending(q_deg, wrist_uv, reason=str(exc))
            # 可选诊断路径：腕运动交会（默认关）
            motion = self._try_motion_stereo(q_deg, wrist_uv)
            if motion is not None:
                if self.lift_uv is not None:
                    motion["lift_uv"] = self.lift_uv
                return self._commit_measurement(motion, q_deg, wrist_uv)
            if wrist_uv is None and self.latest:
                T_wrist, origin_wrist, axis_wrist = wrist_camera_pose(q_deg)
                report = dict(self.latest)
                report["q_deg"] = np.asarray(q_deg, dtype=float).reshape(-1).tolist()
                report["wrist_camera_position_id1_m"] = origin_wrist.tolist()
                report["wrist_optical_axis_id1"] = axis_wrist.tolist()
                report["updated_at"] = time.time()
                self.latest = report
                save_latest(report)
                return report
            return self._commit_pending(
                q_deg,
                wrist_uv,
                reason=(self.latest or {}).get("pending_reason")
                or "等待升降台+腕相机双目交会",
            )

        T_wrist, origin_wrist, axis_wrist = wrist_camera_pose(q_deg)
        target = np.asarray(self.target_id1, dtype=float).reshape(3)
        old_res = _anchor_residual_m(self.latest)
        method = "fk_from_stored_point"
        residual = old_res
        extra: dict = {
            "lift_uv": self.lift_uv,
            "stereo_anchor_residual_m": old_res,
        }

        # 全程双目：有 lift_uv + 当前腕像素就尝试；失败则保持锚点用 FK 刷深度
        if self.lift_uv is not None and wrist_uv is not None:
            try:
                stereo = triangulate_lift_wrist(q_deg, self.lift_uv, wrist_uv)
                new_point = np.asarray(stereo["target_id1_m"], dtype=float)
                new_res = stereo.get("ray_residual_m")
                jump = float(np.linalg.norm(new_point - target))
                if jump > MAX_STEREO_JUMP_M:
                    method = "fk_from_stored_point_rejected_stereo_jump"
                    extra["rejected_stereo_target_id1_m"] = new_point.tolist()
                    extra["stereo_jump_m"] = jump
                    extra["stereo_reason"] = (
                        f"双目跳变 {jump*1000:.0f}mm＞{MAX_STEREO_JUMP_M*1000:.0f}mm"
                    )
                else:
                    blended, w_new = _blend_stereo_target(
                        target, new_point, old_res, new_res
                    )
                    target = blended
                    method = "stereo_update"
                    residual = float(new_res) if new_res is not None else old_res
                    extra["stereo_blend_w_new"] = w_new
                    extra["stereo_jump_m"] = jump
                    extra["stereo_anchor_residual_m"] = residual
                    for k in ("t_lift_m", "t_wrist_m", "lift_extrinsic_source"):
                        if k in stereo:
                            extra[k] = stereo[k]
            except RuntimeError as exc:
                extra["stereo_reason"] = str(exc)
                method = "fk_from_stored_point"
        else:
            extra["stereo_reason"] = "缺少 lift_uv 或 wrist_uv，仅 FK 刷新锚点距离"

        # 诊断：默认不启用；启用时仅在双目未更新时作补充，且仍加权/拒跳
        if method == "fk_from_stored_point" and ENABLE_WRIST_MOTION_STEREO:
            motion = self._try_motion_stereo(q_deg, wrist_uv)
            if motion is not None:
                new_point = np.asarray(motion["target_id1_m"], dtype=float)
                jump = float(np.linalg.norm(new_point - target))
                if jump < MAX_STEREO_JUMP_M:
                    blended, w_new = _blend_stereo_target(
                        target, new_point, old_res, motion.get("ray_residual_m")
                    )
                    target = blended
                    method = "wrist_motion_stereo"
                    residual = motion.get("ray_residual_m")
                    extra["stereo_blend_w_new"] = w_new
                    extra.update(
                        {
                            k: motion[k]
                            for k in ("t1_m", "t2_m", "baseline_m")
                            if k in motion
                        }
                    )
                else:
                    extra["rejected_motion_target_id1_m"] = new_point.tolist()

        report = _report(
            method,
            q_deg,
            T_wrist,
            origin_wrist,
            axis_wrist,
            target,
            residual=residual,
            lift_uv=self.lift_uv,
            wrist_uv=wrist_uv,
            extra=extra,
        )
        return self._commit_measurement(report, q_deg, wrist_uv)

    @classmethod
    def load(cls, max_age_s: float | None = MAX_CACHE_AGE_S) -> "TargetRangeEstimator":
        estimator = cls()
        data = load_latest(max_age_s=max_age_s)
        if not data:
            return estimator
        estimator.latest = data
        estimator.lift_uv = data.get("lift_uv")
        if data.get("q_deg") and data.get("wrist_uv"):
            estimator.prev_q = np.asarray(data["q_deg"], dtype=float)
            estimator.prev_wrist_uv = data["wrist_uv"]
            if not _is_measurement(data):
                estimator.anchor_q = estimator.prev_q.copy()
                estimator.anchor_wrist_uv = list(estimator.prev_wrist_uv)
            try:
                _, origin, _ = wrist_camera_pose(estimator.prev_q)
                estimator.keyframes = [
                    (estimator.prev_q.copy(), list(estimator.prev_wrist_uv), origin.copy())
                ]
            except Exception:
                pass
        if _is_measurement(data):
            estimator.target_id1 = np.asarray(data["target_id1_m"], dtype=float)
        else:
            estimator.target_id1 = None
        return estimator


def save_latest(report: dict) -> None:
    payload = dict(report)
    tid = current_task_id()
    if tid:
        payload["task_id"] = tid
    if "updated_at" not in payload:
        payload["updated_at"] = time.time()
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(text, encoding="utf-8")
    TMP_PATH.write_text(text, encoding="utf-8")


def load_latest(max_age_s: float | None = MAX_CACHE_AGE_S) -> dict | None:
    """只读本任务缓存；任务不符、坏时间戳、未来时间戳或过期均视为无缓存。"""
    max_age: float | None = None
    if max_age_s is not None:
        try:
            max_age = float(max_age_s)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(max_age) or max_age < 0:
            return None
    tid = current_task_id()
    for path in (CACHE_PATH, TMP_PATH):
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        cached_tid = str(data.get("task_id") or "").strip()
        # 强制任务隔离：未开任务或 id 不一致 → 不用
        if not tid or not cached_tid or cached_tid != tid:
            continue
        updated_at = data.get("updated_at")
        if isinstance(updated_at, bool):
            continue
        try:
            updated_at_s = float(updated_at)
        except (TypeError, ValueError, OverflowError):
            continue
        age = time.time() - updated_at_s
        if not math.isfinite(updated_at_s) or not math.isfinite(age) or age < 0:
            continue
        if max_age is not None and age > max_age:
            continue
        return data
    return None


def main() -> int:
    latest = load_latest(max_age_s=None)
    if not latest:
        print("还没有距离结果。先让腕相机看到目标并完成一次有效交会。")
        return 1
    print(json.dumps(latest, ensure_ascii=False, indent=2))
    if latest.get("wrist_depth_m") is None:
        print(f"尚无测量：{latest.get('method')} {latest.get('pending_reason')}")
        return 0
    print(
        f"腕相机深度 {latest['wrist_depth_m']*1000:.0f}mm，"
        f"直线距离 {latest['wrist_distance_m']*1000:.0f}mm，方法 {latest['method']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
