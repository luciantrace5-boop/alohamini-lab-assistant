#!/usr/bin/env python3
"""腕相机画面引导的靠近：居中饲服与沿光轴靠近同时进行。

不离线搜索关节角。观察位 AI 只用来给第一帧框；之后锁定该物体外观（模板/直方图/ORB），
用已有手臂模型、图像雅可比和 target_range 交会距离
一边把目标留在画面内，一边沿光轴靠近。没有交会结果时不报假定厘米数。
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

from lerobot.cerebellum.robot_model import AlohaMiniRobotModel
from raise_and_wave_left_arm import GRAVITY_MODEL_PATH
from gravity_compensation import JointCompensator, ShoulderLiftCompensator
from test_analytic_ibvs import (
    CAMERA_DEVICE,
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    CONTROLLED_JOINT_INDICES,
    JOINT_NAMES,
    MAX_ID2_DESIRED_RESIDUAL_DEG,
    MAX_ID2_TEMPERATURE_C,
    V4L2Camera,
    AnalyticIBVS,
)
from target_range import TargetRangeEstimator, wrist_camera_pose
from vision_scene_analyzer import capture_jpeg

HANDEYE = Path.home() / ".cache/lerobot/hand_eye_calibration.npz"
ID3_EXT_MODEL = (
    Path(__file__).resolve().parent
    / "gravity_identification"
    / "elbow_flex_id2limit_compensation_model.npz"
)
# 这张 ID3 阻力表是在 ID2 极限附近采的。两轴都绕 +Y，增大都是向下摆，
# 小臂竖直角 ≈ ID2 + ID3。ID2 相对标定角动多少，查表横轴就平移多少。
ID3_EXT_ID2_REF_DEG = 106.6
LEFT_K = Path.home() / ".cache/lerobot/camera_intrinsics.npz"

SAFE_MARGIN_PX = 72.0
HARD_MARGIN_PX = 40.0
DEFAULT_TARGET_DEPTH_M = 0.22
# 只给图像雅可比当尺度，不是距离测量，也不写入 target_range。
JACOBIAN_ONLY_DEPTH_M = 0.30
EXPLORATORY_APPROACH_VZ_M = 0.012
# 爪尖空隙（模型爪长 1/4 ≈ 25mm）；前方约 50mm 起切「爪尖贴合相」（勿等贴上才切）
CLAW_TIP_CLEARANCE_M = 0.25 * float(AlohaMiniRobotModel.J5_TO_CLAW_TIP)
TIP_PHASE_AHEAD_M = float(os.environ.get("ACT_TIP_PHASE_M", "0.05"))
# 停止看锁定三维点的前方距离，或 ID3/ID4 命令到位而实测几乎不动（贴合）。
# 饲进每步照加，不参与停。前方收到 10mm，或舵机顶住，即可开始短按。
# 剩余空隙小于这一档时不再把前探抬到最小角度，避免贴住后还被往前顶。
# 靠近目标停在爪尖前方 5mm 空隙 + 5mm = 10mm。
# 测到前方距离 < 15mm 就认定贴合，停下准备预按压。
ARRIVE_AHEAD_M = float(os.environ.get("ACT_ARRIVE_AHEAD_M", "0.005"))
ACCEPT_STOP_AHEAD_M = float(os.environ.get("ACT_ACCEPT_STOP_AHEAD_M", "0.015"))
CONTACT_FLOOR_MIN_GAP_M = float(os.environ.get("ACT_CONTACT_FLOOR_MIN_GAP_M", "0.015"))
# 命令 ID3/ID4 相对实测要动到这一档，实测却几乎不动，视为已经顶住。
STALL_CMD_DEG = float(os.environ.get("ACT_STALL_CMD_DEG", "1.0"))
STALL_ACTUAL_DEG = float(os.environ.get("ACT_STALL_ACTUAL_DEG", "0.35"))
# 饲进远距以腕相机光轴（cx,cy）为准；爪尖相改伺 tip_uv（水平 tip_u，竖直 tip_v−above）。
# 爪尖坐标也用于距离/按压（见 robot_model：先闭合再按）。
TIP_AIM_FROM_MODEL = os.environ.get("ACT_TIP_AIM_FROM_MODEL", "0").strip() == "1"
TIP_UV_BIAS_PX = float(os.environ.get("ACT_TIP_UV_BIAS_PX", "50"))
TIP_UV_U_BIAS_PX = 0.0
# 爪尖相饲进目标 = 标定爪尖上方 N 像素（图像 v 减小）；贴爪尖像素易自遮挡跟丢。
# 80px 在 Z≈0.11m 约合 20–25mm，会把 tip_dz 吃掉后仍判「画面到位」；默认降到 35。
TIP_UV_ABOVE_PX = float(os.environ.get("ACT_TIP_UV_ABOVE_PX", "35"))
TIP_ID2_BIAS_DEG = float(os.environ.get("ACT_TIP_ID2_BIAS_DEG", "0"))
TIP_ALIGN_TOL_M = float(os.environ.get("ACT_TIP_ALIGN_TOL_M", "0.008"))
TIP_AIM_AHEAD_M = float(os.environ.get("ACT_TIP_AIM_AHEAD_M", "0.03"))
# 爪尖相默认与光轴相同一 IBVS，只换目标像素（水平 tip_u + 竖直 tip_v−above）
TIP_GEOM_ID2 = os.environ.get("ACT_TIP_GEOM_ID2", "0").strip() == "1"
# 爪尖 tip_u≠cx 时必须允许 ID1，才能把开关伺到爪尖像素；锁 ID1 会停在光心偏右
TIP_LOCK_ID1 = os.environ.get("ACT_TIP_LOCK_ID1", "0").strip() == "1"
TIP_UV_CACHE = Path(os.environ.get("ACT_TIP_UV_CACHE", "/tmp/alohamini_tip_uv.json"))
TIP_UV_CACHE_HOME = Path.home() / ".cache/lerobot/tip_uv.json"
TIP_CONTACT_CALIB = Path(
    os.environ.get(
        "ACT_TIP_CONTACT_CALIB",
        str(Path.home() / ".cache/lerobot/tip_contact_calib.json"),
    )
)
TIP_CONTACT_CALIB_TMP = Path("/tmp/alohamini_tip_contact_calib.json")
_TIP_CONTACT_BIAS_CACHE: float | None = None
# 无可靠测距时：第 N 步起切爪尖相，避免光轴相一路顶进开关
TIP_PHASE_NO_RANGE_STEP = int(os.environ.get("ACT_TIP_PHASE_NO_RANGE_STEP", "4"))
# 测距一直 pending 时，用小幅 ID1 侧移制造视差，供腕相机运动交会
# 原为腕运动交会凑基线的 ID1 侧移；运动交会默认关闭后默认不再横探
RANGE_PROBE_ID1_DEG = float(os.environ.get("ACT_RANGE_PROBE_ID1_DEG", "0"))
RANGE_PROBE_EVERY = int(os.environ.get("ACT_RANGE_PROBE_EVERY", "4"))
# 切到爪尖相时立刻停住等人工确认（分阶段调试）
PAUSE_ON_TIP_PHASE = os.environ.get("ACT_PAUSE_ON_TIP_PHASE", "0").strip() == "1"
# 从爪尖相续跑（不再暂停在切入点）
FORCE_TIP_PHASE = os.environ.get("ACT_FORCE_TIP_PHASE", "0").strip() == "1"
MIN_TRACK_SCORE = 0.38
MIN_HIST_SCORE = 0.45
MAX_LOST_FRAMES = 4
TEMPLATE_SCALES = (0.70, 0.85, 1.00, 1.20, 1.45, 1.75)
DEFAULT_MOVE_STEPS = 5
DEFAULT_MIN_STEP_DEG = 1.5


def schedule_joint_delta(
    delta: np.ndarray,
    step: int = 1,
    n_steps: int = DEFAULT_MOVE_STEPS,
    min_deg: float = DEFAULT_MIN_STEP_DEG,
) -> np.ndarray:
    """靠近等精细动作：按剩余步数切，不把小步抬到 6°。

    第 k 步走剩余的 1/(n-k+1)。残差不超过下限或最后一步则一次走完。
    """
    delta = np.asarray(delta, dtype=float).reshape(-1)
    remaining = max(1, int(n_steps) - int(step) + 1)
    peak = float(np.max(np.abs(delta))) if delta.size else 0.0
    if peak < 1e-9:
        return np.zeros_like(delta)
    if remaining <= 1 or peak <= float(min_deg):
        return delta.copy()
    mag = max(peak / remaining, float(min_deg))
    if mag >= peak:
        return delta.copy()
    return delta * (mag / peak)


def _merge_steps(
    delta: np.ndarray,
    step: int,
    n_steps: int,
    min_deg: float,
    n_merge: int,
) -> np.ndarray:
    """一次走出 n_merge 个原来的步。整段同比例，ID3 与 ID4 一起放大。"""
    delta = np.asarray(delta, dtype=float).reshape(-1)
    one = schedule_joint_delta(delta, step, n_steps, min_deg)
    remaining = max(1, int(n_steps) - int(step) + 1)
    n_merge = max(1, int(n_merge))
    if remaining <= 1 or n_merge <= 1:
        return one
    return one * float(min(n_merge, remaining))


_ID3_EXT_COMP = None


def id3_goal_delta(q_deg, desired_actual_deg: float) -> float:
    """期望 ID3 实测增量 → 要写的 Goal 增量。限幅应加在期望实测上，再来这里放大命令。"""
    global _ID3_EXT_COMP
    desired = float(desired_actual_deg)
    if abs(desired) < 1e-6 or not ID3_EXT_MODEL.exists():
        return desired
    if _ID3_EXT_COMP is None:
        _ID3_EXT_COMP = JointCompensator(ID3_EXT_MODEL)
    q_lookup = np.asarray(q_deg, dtype=float).copy()
    id2_shift = float(q_lookup[1] - ID3_EXT_ID2_REF_DEG)
    q_lookup[2] = float(q_lookup[2] + id2_shift)
    q_lookup[1] = ID3_EXT_ID2_REF_DEG
    # 表只覆盖约 3° 实测。更大的位移先逆映射这 3°，多出来的实测按 1:1 加在命令上。
    sign = 1.0 if desired > 0 else -1.0
    capped = sign * min(abs(desired), 3.0)
    corr = _ID3_EXT_COMP.inverse_goal_delta(q_lookup, capped)
    if not corr.get("action"):
        return desired
    goal = float(corr["goal_delta_deg"]) + (desired - capped)
    print(
        f"   ID3阻力逆映射 期望实测 {desired:+.2f}° → Goal {goal:+.2f}° "
        f"（ID2 {float(q_deg[1]):.1f}° 相对标定 {id2_shift:+.1f}°，"
        f"查表 ID3={q_lookup[2]:.1f}°）",
        flush=True,
    )
    return goal


def _command_on_measured(q_measured, q_goal, increment, arm) -> np.ndarray:
    """新关节角 = 本步读到的角度 + 增量。ID2 仍加在 Goal 上，保留持重偏置。"""
    command = np.asarray(q_measured, dtype=float).copy() + np.asarray(increment, dtype=float)
    command[1] = float(q_goal[1]) + float(increment[1])
    for index, (lo_i, hi_i) in enumerate(arm.joint_limits):
        command[index] = float(np.clip(command[index], lo_i, hi_i))
    return command


def claw_tip_state(robot: AlohaMiniRobotModel, q_deg) -> tuple[np.ndarray, np.ndarray]:
    """按压爪尖：闭合约定下的左半爪/重叠尖（FK 末端）+ 前向。

    饲进画面伺服仍走光轴；此函数给距离/按压等爪尖动作用。
    """
    return robot.press_tip_pose(np.radians(np.asarray(q_deg, dtype=float)))


def claw_to_target(robot: AlohaMiniRobotModel, q_deg, target_id1) -> tuple[float, float]:
    """返回 (爪尖到目标距离, 目标在爪尖前方的有符号距离)。"""
    tip, forward = claw_tip_state(robot, q_deg)
    delta = np.asarray(target_id1, dtype=float).reshape(3) - tip
    return float(np.linalg.norm(delta)), float(np.dot(delta, forward))


def load_tip_contact_bias_m() -> float:
    """贴合标定：true_ahead - model_ahead。无文件则 0（不臆造固定毫米）。"""
    global _TIP_CONTACT_BIAS_CACHE
    if _TIP_CONTACT_BIAS_CACHE is not None:
        return _TIP_CONTACT_BIAS_CACHE
    env = os.environ.get("ACT_TIP_CONTACT_BIAS_M")
    if env is not None and str(env).strip() != "":
        _TIP_CONTACT_BIAS_CACHE = float(env)
        return _TIP_CONTACT_BIAS_CACHE
    for path in (TIP_CONTACT_CALIB, TIP_CONTACT_CALIB_TMP):
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if "bias_ahead_m" in data:
                _TIP_CONTACT_BIAS_CACHE = float(data["bias_ahead_m"])
                return _TIP_CONTACT_BIAS_CACHE
        except Exception:
            continue
    _TIP_CONTACT_BIAS_CACHE = 0.0
    return 0.0


def contact_ahead_m(claw_ahead: float | None) -> float | None:
    """模型 ahead + 贴合标定偏置 → 估计真前方空隙。"""
    if claw_ahead is None:
        return None
    return float(claw_ahead) + load_tip_contact_bias_m()


def tip_height_error_m(robot: AlohaMiniRobotModel, q_deg, target_id1) -> float:
    """目标相对爪尖的竖直误差（世界 +Z）；正=目标在爪尖上方，需抬爪。"""
    tip, _ = claw_tip_state(robot, q_deg)
    return float(np.asarray(target_id1, dtype=float).reshape(3)[2] - tip[2])


def tip_lateral_error_m(robot: AlohaMiniRobotModel, q_deg, target_id1) -> float:
    """目标相对爪尖的横向误差（世界 +Y 向左）；正=目标在爪尖左侧。

    爪尖偏左（tip_y > target_y）时本值为负；ID1 增大向右，对应 −tip_dy 方向。
    """
    tip, _ = claw_tip_state(robot, q_deg)
    return float(np.asarray(target_id1, dtype=float).reshape(3)[1] - tip[1])


def optical_center_uv(K: np.ndarray, width: int, height: int) -> np.ndarray:
    """真正光轴落点=内参主点 (cx,cy)，不是画面几何中心 (W/2,H/2)。"""
    K = np.asarray(K, dtype=float).reshape(3, 3)
    cx = float(K[0, 2]) if np.isfinite(K[0, 2]) else width / 2.0
    cy = float(K[1, 2]) if np.isfinite(K[1, 2]) else height / 2.0
    return np.array(
        [
            float(np.clip(cx, 8.0, width - 9.0)),
            float(np.clip(cy, 8.0, height - 9.0)),
        ],
        dtype=float,
    )


def load_tip_uv_cache() -> tuple[np.ndarray | None, dict]:
    """读取标定好的爪尖像素；没有则返回 None。"""
    for path in (TIP_UV_CACHE, TIP_UV_CACHE_HOME):
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            uv = data.get("tip_uv")
            if uv is None or len(uv) < 2:
                continue
            return np.array([float(uv[0]), float(uv[1])], dtype=float), data
        except Exception:
            continue
    return None, {}


def tip_servo_above_px(ahead_m: float | None, near_m: float) -> float:
    """爪尖相饲进点在爪尖像素上方的偏移。

    远距保持满偏移，避免爪子挡住目标。前方距离靠近到位面时，偏移收到 0，
    饲进中心与爪尖像素重合。只改图像目标，不另加抬爪。
    """
    full = max(0.0, float(TIP_UV_ABOVE_PX))
    if ahead_m is None or not np.isfinite(float(ahead_m)):
        return full
    far = float(os.environ.get("ACT_TIP_SERVO_BLEND_FAR_M", str(TIP_PHASE_AHEAD_M)))
    near = float(near_m)
    if far <= near + 1e-4:
        return 0.0 if float(ahead_m) <= near else full
    frac = (float(ahead_m) - near) / (far - near)
    return full * float(np.clip(frac, 0.0, 1.0))


def tip_phase_target_uv(
    width: int,
    height: int,
    K: np.ndarray | None = None,
    bias_v_px: float = TIP_UV_BIAS_PX,
    above_px: float = TIP_UV_ABOVE_PX,
) -> np.ndarray:
    """爪尖相饲进目标：标定爪尖像素上方 above_px（默认 80）。

    水平用 tip_u（爪尖就在光心左侧，应对准 tip_u 而非 cx）；竖直 tip_v−above
    避免目标贴进爪子跟丢。无标定时退回主点 + bias_v。
    """
    cached, _meta = load_tip_uv_cache()
    if cached is not None:
        return np.array(
            [
                float(np.clip(cached[0], 8.0, width - 9.0)),
                float(np.clip(cached[1] - float(above_px), 8.0, height - 9.0)),
            ],
            dtype=float,
        )
    if K is None:
        optical = np.array([width / 2.0, height / 2.0], dtype=float)
    else:
        optical = optical_center_uv(K, width, height)
    return np.array(
        [
            float(optical[0]),
            float(np.clip(optical[1] + bias_v_px, 8.0, height - 9.0)),
        ],
        dtype=float,
    )


def decide_enter_tip_phase(
    *,
    claw_ahead: float | None,
    has_measurement: bool,
    first_measurement: bool,
    step: int,
    bbox,
    width: int,
    height: int,
) -> tuple[bool, str]:
    """是否切爪尖相。首次得到目标 3D 时必须立刻按 ahead 判定。

    返回 (enter, reason)。reason 仅在 enter=True 时有意义。
    """
    if claw_ahead is not None and claw_ahead <= TIP_PHASE_AHEAD_M:
        tag = "first_range" if first_measurement else "ahead"
        return True, f"{tag} ahead={claw_ahead*1000:.0f}mm≤{TIP_PHASE_AHEAD_M*1000:.0f}mm"
    if first_measurement and claw_ahead is not None:
        # 首次测距已做过判定：仍远则继续光轴相
        return False, f"first_range keep_optical ahead={claw_ahead*1000:.0f}mm"
    if (not has_measurement) and step >= TIP_PHASE_NO_RANGE_STEP:
        return True, f"no_range_step≥{TIP_PHASE_NO_RANGE_STEP}"
    if _bbox_near_contact(bbox, width, height) and step >= 2:
        return True, "bbox_near"
    return False, ""



def tip_aim_uv_from_model(
    K: np.ndarray,
    T_ee2cam: np.ndarray,
    width: int,
    height: int,
    ahead_m: float = TIP_AIM_AHEAD_M,
    bias_u_px: float = 0.0,
    bias_v_px: float = TIP_UV_BIAS_PX,
) -> tuple[np.ndarray, dict]:
    """诊断用：投影舵机0°几何下的右半爪末端。饲进默认不走此目标（走光轴主点）。"""
    del bias_u_px
    K = np.asarray(K, dtype=float).reshape(3, 3)
    T = np.asarray(T_ee2cam, dtype=float).reshape(4, 4)
    y_off = float(AlohaMiniRobotModel.CLAW_RIGHT_TIP_Y_EE_M)
    meta: dict = {"method": "model_right_tip_at_zero", "ahead_m": None, "p_cam_m": None}
    chosen = None
    for s in (float(ahead_m), 0.0, 0.02, 0.05, 0.08, 0.12):
        p_ee = np.array([s, y_off, 0.0, 1.0], dtype=float)
        p_cam = T @ p_ee
        if float(p_cam[2]) > 0.02:
            chosen = (s, p_cam)
            break
    if chosen is None:
        meta["method"] = "fallback_principal_v_bias"
        return tip_phase_target_uv(width, height, K, bias_v_px), meta
    s, p_cam = chosen
    u = float(K[0, 0] * p_cam[0] / p_cam[2] + K[0, 2])
    v = float(K[1, 1] * p_cam[1] / p_cam[2] + K[1, 2])
    # 水平：模型右尖投影；竖直：主点 cy + 手调 bias（全量模型 v 曾抬过头）
    optical = optical_center_uv(K, width, height)
    uv = np.array(
        [
            float(np.clip(u, 8.0, width - 9.0)),
            float(np.clip(optical[1] + bias_v_px, 8.0, height - 9.0)),
        ],
        dtype=float,
    )
    meta["ahead_m"] = s
    meta["p_cam_m"] = [float(p_cam[0]), float(p_cam[1]), float(p_cam[2])]
    meta["model_uv"] = [u, v]
    meta["raw_uv"] = [u, v]
    meta["y_off_ee_m"] = y_off
    return uv, meta


def project_locked_target_uv(q_deg, target_id1, K: np.ndarray) -> np.ndarray | None:
    """把已锁定的三维点投回当前腕相机。跟丢时用它更新饲进，不重新标目标。"""
    T, _, _ = wrist_camera_pose(np.asarray(q_deg, dtype=float))
    p_cam = np.linalg.inv(T) @ np.append(np.asarray(target_id1, dtype=float).reshape(3), 1.0)
    z = float(p_cam[2])
    if z <= 0.02:
        return None
    K = np.asarray(K, dtype=float).reshape(3, 3)
    return np.array(
        [
            float(K[0, 0] * p_cam[0] / z + K[0, 2]),
            float(K[1, 1] * p_cam[1] / z + K[1, 2]),
        ],
        dtype=float,
    )


def id3_id4_reach_dq_deg(J_cam: np.ndarray, approach_vz_m: float, max_deg: float) -> np.ndarray:
    """只用 ID3/ID4 产生相机 +Z，并尽量少改视线。观察位上对应 ID3 更负、ID4 更正。"""
    J34 = J_cam[:, [2, 3]]
    task = np.zeros(J_cam.shape[0], dtype=float)
    task[2] = float(approach_vz_m)
    dq34 = np.linalg.solve(J34.T @ J34 + 0.12**2 * np.eye(2), J34.T @ task)
    if float((J34 @ dq34)[2]) < 0:
        dq34 = -dq34
    dq_deg = np.degrees(dq34)
    peak = float(np.max(np.abs(dq_deg)))
    if peak > max_deg:
        dq_deg *= max_deg / peak
    return dq_deg


def _solve_active(J: np.ndarray, task: np.ndarray, damping: float = 0.35) -> np.ndarray:
    """Damped least squares on ID1/2/3/4/7; ID5/ID6 stay zero."""
    active = CONTROLLED_JOINT_INDICES
    J_control = J[:, active]
    rows = J_control.shape[0]
    dq = np.zeros(J.shape[1], dtype=float)
    dq[active] = J_control.T @ np.linalg.solve(
        J_control @ J_control.T + damping**2 * np.eye(rows), task
    )
    return dq


def load_wrist_calibration() -> tuple[np.ndarray, np.ndarray]:
    if not LEFT_K.exists():
        raise RuntimeError(f"缺少左腕内参：{LEFT_K}")
    if not HANDEYE.exists():
        raise RuntimeError(f"缺少手眼外参：{HANDEYE}")
    K = np.asarray(np.load(LEFT_K)["K"], dtype=float)
    data = np.load(HANDEYE)
    if "T_ee2cam" in data.files:
        T_ee2cam = np.asarray(data["T_ee2cam"], dtype=float)
    else:
        T_ee2cam = np.linalg.inv(np.asarray(data["T_cam2ee"], dtype=float))
    return K, T_ee2cam


def decode_jpeg(jpeg: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("无法解码腕相机 JPEG")
    return image


def _clip_box(x0, y0, x1, y1, width: int, height: int) -> tuple[int, int, int, int]:
    x0, x1 = int(np.clip(min(x0, x1), 0, width - 1)), int(np.clip(max(x0, x1), 0, width - 1))
    y0, y1 = int(np.clip(min(y0, y1), 0, height - 1)), int(np.clip(max(y0, y1), 0, height - 1))
    return x0, y0, x1, y1


def _hsv_histogram(patch: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist


class ObjectLock:
    """锁定观察位指出的那一个物体，而不是再按颜色类别全图搜索。

    AI 只给第一帧框。之后用「这个框里的外观」跟踪：
    多尺度模板 + 该物体自己的 HSV 直方图校验 + ORB 特征（靠近时尺度会变）。
    不用全局找红色，避免锁到别的红东西。
    """

    def __init__(self, frame: np.ndarray, bbox_px: list[float], center=None):
        height, width = frame.shape[:2]
        x0, y0, x1, y1 = _clip_box(*[int(round(v)) for v in bbox_px], width, height)
        if x1 - x0 < 8 or y1 - y0 < 8:
            raise RuntimeError(f"初始框太小，无法锁定物体：{[x0, y0, x1, y1]}")
        self.template = frame[y0:y1, x0:x1].copy()
        self.tw, self.th = x1 - x0, y1 - y0
        self.hist = _hsv_histogram(self.template)
        self.orb = cv2.ORB_create(nfeatures=240)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.kp0, self.des0 = self.orb.detectAndCompute(self.template, None)
        if center is None:
            self.center = np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0], dtype=float)
        else:
            self.center = np.asarray(center, dtype=float)
        self.bbox = [x0, y0, x1, y1]
        self.score = 1.0
        self.method = "init"
        self.search_pad = 110
        self.prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ys, xs = np.mgrid[y0:y1:max(1, (y1 - y0) // 8), x0:x1:max(1, (x1 - x0) // 8)]
        self.flow_pts = np.column_stack((xs.ravel(), ys.ravel())).astype(np.float32).reshape(-1, 1, 2)

    def _accept(self, frame: np.ndarray, x0: int, y0: int, x1: int, y1: int, score: float) -> bool:
        if x1 - x0 < 8 or y1 - y0 < 8 or score < MIN_TRACK_SCORE:
            return False
        patch = frame[y0:y1, x0:x1]
        if patch.size == 0:
            return False
        hist_score = float(cv2.compareHist(self.hist, _hsv_histogram(patch), cv2.HISTCMP_CORREL))
        self.score = 0.65 * float(score) + 0.35 * max(0.0, hist_score)
        return hist_score >= MIN_HIST_SCORE and self.score >= MIN_TRACK_SCORE

    def _commit(self, x0: int, y0: int, x1: int, y1: int, method: str) -> None:
        self.bbox = [x0, y0, x1, y1]
        self.center = np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0], dtype=float)
        self.tw, self.th = x1 - x0, y1 - y0
        self.method = method

    def _match_template(self, frame: np.ndarray) -> tuple[float, tuple[int, int, int, int] | None]:
        height, width = frame.shape[:2]
        cx, cy = self.center
        sx0 = int(max(0, cx - self.tw / 2 - self.search_pad))
        sy0 = int(max(0, cy - self.th / 2 - self.search_pad))
        sx1 = int(min(width, cx + self.tw / 2 + self.search_pad))
        sy1 = int(min(height, cy + self.th / 2 + self.search_pad))
        roi = frame[sy0:sy1, sx0:sx1]
        best = (-1.0, None)
        for scale in TEMPLATE_SCALES:
            tw, th = int(self.template.shape[1] * scale), int(self.template.shape[0] * scale)
            if tw < 8 or th < 8 or roi.shape[1] < tw or roi.shape[0] < th:
                continue
            tmpl = cv2.resize(self.template, (tw, th), interpolation=cv2.INTER_AREA)
            result = cv2.matchTemplate(roi, tmpl, cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(result)
            x0 = sx0 + loc[0]
            y0 = sy0 + loc[1]
            candidate = (float(score), (x0, y0, x0 + tw, y0 + th))
            if candidate[0] > best[0]:
                best = candidate
        return best

    def _match_orb(self, frame: np.ndarray) -> tuple[float, tuple[int, int, int, int] | None]:
        if self.des0 is None or len(self.kp0) < 8:
            return -1.0, None
        height, width = frame.shape[:2]
        cx, cy = self.center
        x0 = int(max(0, cx - 1.8 * self.tw))
        y0 = int(max(0, cy - 1.8 * self.th))
        x1 = int(min(width, cx + 1.8 * self.tw))
        y1 = int(min(height, cy + 1.8 * self.th))
        roi = frame[y0:y1, x0:x1]
        kp, des = self.orb.detectAndCompute(roi, None)
        if des is None or len(kp) < 8:
            return -1.0, None
        matches = self.matcher.match(self.des0, des)
        if len(matches) < 8:
            return -1.0, None
        matches = sorted(matches, key=lambda item: item.distance)[:40]
        src = np.float32([self.kp0[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst = np.float32([kp[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        transform, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4.0)
        if transform is None or inliers is None:
            return -1.0, None
        corners = np.float32([[0, 0], [self.template.shape[1], 0], [self.template.shape[1], self.template.shape[0]], [0, self.template.shape[0]]]).reshape(-1, 1, 2)
        mapped = cv2.transform(corners, transform) + np.array([[[x0, y0]]], dtype=np.float32)
        xs, ys = mapped[:, 0, 0], mapped[:, 0, 1]
        box = _clip_box(int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()), width, height)
        inlier_ratio = float(inliers.sum() / max(len(inliers), 1))
        return inlier_ratio, box

    def _match_flow(self, frame: np.ndarray) -> tuple[float, tuple[int, int, int, int] | None]:
        if self.flow_pts is None or len(self.flow_pts) < 6:
            return -1.0, None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        nxt, status, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, self.flow_pts, None, winSize=(21, 21), maxLevel=3)
        if nxt is None:
            return -1.0, None
        good_old = self.flow_pts[status.ravel() == 1]
        good_new = nxt[status.ravel() == 1]
        if len(good_new) < 6:
            return -1.0, None
        shift = np.median(good_new.reshape(-1, 2) - good_old.reshape(-1, 2), axis=0)
        x0, y0, x1, y1 = self.bbox
        box = _clip_box(x0 + shift[0], y0 + shift[1], x1 + shift[0], y1 + shift[1], frame.shape[1], frame.shape[0])
        self.flow_pts = good_new.reshape(-1, 1, 2)
        return 0.70, box

    def update(self, frame: np.ndarray) -> tuple[bool, np.ndarray, list[int]]:
        height, width = frame.shape[:2]
        candidates: list[tuple[float, str, tuple[int, int, int, int]]] = []
        flow_score, flow_box = self._match_flow(frame)
        if flow_box is not None:
            candidates.append((flow_score, "flow", flow_box))
        tmpl_score, tmpl_box = self._match_template(frame)
        if tmpl_box is not None:
            candidates.append((tmpl_score, "template", tmpl_box))
        if tmpl_score < 0.62:
            orb_score, orb_box = self._match_orb(frame)
            if orb_box is not None:
                candidates.append((orb_score, "orb", orb_box))

        accepted = None
        for score, method, box in sorted(candidates, key=lambda item: item[0], reverse=True):
            x0, y0, x1, y1 = _clip_box(*box, width, height)
            if self._accept(frame, x0, y0, x1, y1, score):
                accepted = (method, x0, y0, x1, y1)
                break
        self.prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if accepted is None:
            return False, self.center, self.bbox
        method, x0, y0, x1, y1 = accepted
        new_center = np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0], dtype=float)
        jump = float(np.linalg.norm(new_center - self.center))
        max_jump = float(os.environ.get("ACT_TRACK_MAX_JUMP_PX", "48"))
        if jump > max_jump:
            self.method = "jump_reject"
            return False, self.center.copy(), list(self.bbox)
        self._commit(x0, y0, x1, y1, method)
        ys, xs = np.mgrid[y0:y1:max(1, (y1 - y0) // 8), x0:x1:max(1, (x1 - x0) // 8)]
        self.flow_pts = np.column_stack((xs.ravel(), ys.ravel())).astype(np.float32).reshape(-1, 1, 2)
        # 靠近时物体变大：高置信时缓慢刷新模板，避免锁死初始尺度。
        if self.score >= 0.72 and method in {"template", "orb"}:
            patch = frame[y0:y1, x0:x1]
            if patch.shape[0] >= 12 and patch.shape[1] >= 12:
                self.template = cv2.addWeighted(cv2.resize(patch, (self.template.shape[1], self.template.shape[0])), 0.25, self.template, 0.75, 0)
                self.hist = 0.80 * self.hist + 0.20 * _hsv_histogram(patch)
        return True, self.center, self.bbox


def _margin(uv: np.ndarray, width: int, height: int) -> float:
    u, v = float(uv[0]), float(uv[1])
    return float(min(u, width - u, v, height - v))


def _bbox_already_large(bbox, width: int, height: int) -> bool:
    if not bbox:
        return False
    x0, y0, x1, y1 = [float(v) for v in bbox]
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    return (bw * bh) > 0.12 * width * height or max(bw, bh) > 0.45 * min(width, height)


def _bbox_near_contact(bbox, width: int, height: int) -> bool:
    """比 already_large 更早：目标已占画面相当比例，应切爪尖相并停盲目前探。"""
    if not bbox:
        return False
    x0, y0, x1, y1 = [float(v) for v in bbox]
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    return (bw * bh) > 0.06 * width * height or max(bw, bh) > 0.32 * min(width, height)


def _range_text(range_est: TargetRangeEstimator, jacobian_depth_m: float) -> str:
    depth = range_est.measured_depth_m()
    if depth is None:
        return "Z=未测"
    distance = (range_est.latest or {}).get("wrist_distance_m")
    if distance is None:
        return f"Z={depth*1000:.0f}mm"
    return f"Z={depth*1000:.0f}mm D={float(distance)*1000:.0f}mm"


def _annotate(frame: np.ndarray, uv, bbox, depth_m: float, step: int, method: str = "") -> np.ndarray:
    out = frame.copy()
    if bbox:
        x0, y0, x1, y1 = [int(v) for v in bbox]
        cv2.rectangle(out, (x0, y0), (x1, y1), (0, 255, 0), 2)
    cv2.circle(out, (int(uv[0]), int(uv[1])), 6, (0, 255, 0), 2)
    cv2.drawMarker(
        out, (frame.shape[1] // 2, frame.shape[0] // 2), (255, 255, 0),
        cv2.MARKER_CROSS, 16, 1,
    )
    cv2.putText(
        out,
        f"step={step} Z={depth_m*1000:.0f}mm lock={method}",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        1,
    )
    return out


def run_visual_approach(
    arm,
    *,
    initial_frame: np.ndarray,
    initial_bbox: list[float],
    initial_center=None,
    left_device: str = CAMERA_DEVICE,
    width: int = CAMERA_WIDTH,
    height: int = CAMERA_HEIGHT,
    target_depth_m: float = DEFAULT_TARGET_DEPTH_M,
    claw_clearance_m: float = CLAW_TIP_CLEARANCE_M,
    max_steps: int = DEFAULT_MOVE_STEPS,
    min_step_deg: float = DEFAULT_MIN_STEP_DEG,
    debug_dir: Path | None = None,
    lift_uv=None,
    blank_frames: int = 1,
    max_joint_vel: float = 4.0,
    servo_gain: float = 0.35,
) -> dict:
    """在已锁定的左臂上，用画面跟踪做居中+靠近。不关扭矩。"""
    tracker = ObjectLock(initial_frame, initial_bbox, initial_center)
    K, T_ee2cam = load_wrist_calibration()
    robot = AlohaMiniRobotModel()
    range_est = TargetRangeEstimator.load()
    q0 = arm.get_joint_positions().astype(float)
    require_range = os.environ.get("ACT_REQUIRE_RANGE", "1").strip() not in {
        "0",
        "off",
        "false",
        "no",
    }
    frozen_target = None
    if range_est.has_measurement and range_est.target_id1 is not None:
        frozen_target = np.asarray(range_est.target_id1, dtype=float).reshape(3).copy()
        print("靠近距离用开始前的测距，中途只按实际舵机角重算", flush=True)
    range_report = range_est.latest or {}
    if require_range and frozen_target is None:
        raise RuntimeError(
            "拒绝靠近：没有可用距离测量（ACT_REQUIRE_RANGE=1）。"
            f" method={range_report.get('method')} "
            f"reason={range_report.get('pending_reason') or range_report.get('error') or ''}"
        )

    def _distance_from_joints(q_now):
        if frozen_target is None:
            return None, None, None
        dist, ahead = claw_to_target(robot, q_now, frozen_target)
        _rotation, origin, _axis = wrist_camera_pose(q_now)
        depth = float(np.linalg.norm(frozen_target - np.asarray(origin, dtype=float)))
        return dist, ahead, depth

    _, _, measured0 = _distance_from_joints(q0)
    jacobian_depth = float(measured0 if measured0 is not None else JACOBIAN_ONLY_DEPTH_M)
    if frozen_target is not None:
        print(
            f"距离源 {range_report.get('method') or '开始前测距'}："
            f"按当前舵机角，腕距离 {None if measured0 is None else f'{measured0*1000:.0f}'}mm。"
            "靠近中途不再测距。"
        )
    else:
        print(
            f"距离尚未测到（{range_report.get('method')}），"
            f"{range_report.get('pending_reason') or '靠近时用运动交会'}；"
            f"雅可比暂用 {jacobian_depth*1000:.0f}mm，不当作测量"
        )
    cap = V4L2Camera(left_device, width=width, height=height)
    cap.connect()
    try:
        for _ in range(3):
            cap.read()
        ibvs = AnalyticIBVS(
            arm,
            cap,
            robot,
            K,
            T_ee2cam,
            servo_gain=servo_gain,
            max_joint_vel=max_joint_vel,
            depth_estimate=jacobian_depth,
        )
        if GRAVITY_MODEL_PATH.exists():
            ibvs.shoulder_lift_compensator = ShoulderLiftCompensator(GRAVITY_MODEL_PATH)
        id3_ext = JointCompensator(ID3_EXT_MODEL) if ID3_EXT_MODEL.exists() else None
        if id3_ext is not None:
            print(f"ID3 伸出阻力模型：{ID3_EXT_MODEL.name}", flush=True)

        def _id3_goal_increment(q_now, inc):
            """期望 ID3 实测增量 → Goal 增量。任何幅度都走阻力逆映射。"""
            inc = np.asarray(inc, dtype=float).copy()
            if abs(float(inc[2])) < 1e-6:
                return inc
            inc[2] = id3_goal_delta(q_now, float(inc[2]))
            return inc

        optical_uv = optical_center_uv(K, width, height)
        target_uv = optical_uv.copy()
        # 每步增量加在读到的角度上。ID2 仍用 Goal，避免整臂写成 Present 抹掉持重偏置。
        q0 = arm.get_joint_positions().astype(float)
        q_goal = arm.get_joint_goals().astype(float)
        print(
            f"饲进起点按实测：ID1-4="
            f"{q0[0]:.1f}/{q0[1]:.1f}/{q0[2]:.1f}/{q0[3]:.1f}°；"
            f"ID2 Goal={q_goal[1]:.1f}°；"
            f"光轴主点(cx,cy)={np.round(optical_uv, 1).tolist()} "
            f"(非画面中心 {[width/2, height/2]})",
            flush=True,
        )
        lost = 0
        id2_residual = 0.0
        id2_pending = 0.0
        history: list[dict] = []
        if debug_dir is not None:
            debug_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(
                str(debug_dir / "approach_start.jpg"),
                _annotate(initial_frame, tracker.center, tracker.bbox, ibvs.depth, 0, tracker.method),
            )

        print(
            f"靠近+饲服同时进行：锁定物体 {tracker.tw}x{tracker.th}，"
            f"初始像素 {np.round(tracker.center, 1).tolist()}，"
            f"{_range_text(range_est, ibvs.depth)}；"
            f"爪尖安全距 {claw_clearance_m*1000:.0f}mm；"
            f"前方≤{TIP_PHASE_AHEAD_M*1000:.0f}mm 切爪尖相"
            f"（无测距≥{TIP_PHASE_NO_RANGE_STEP}步或画面近距亦切；"
            f"爪尖目标像素饲进，geom_id2={'on' if TIP_GEOM_ID2 else 'off'}，"
            f"ID1={'锁' if TIP_LOCK_ID1 else '开'}）；"
            f"最多 {max_steps} 步，单步下限 {min_step_deg:.0f}°",
            flush=True,
        )

        tip_above_px = None
        last_frame = initial_frame
        last_bbox = tracker.bbox
        last_uv = tracker.center.copy()
        claw_ahead = None
        claw_dist = None
        tip_phase = False
        tip_phase_step0 = None
        had_measurement = bool(range_est.has_measurement)
        tip_uv_meta: dict = {}
        paused_at_tip_phase = False
        tip_pause_reason = ""

        def _activate_tip_phase(reason: str, q_now, at_step: int) -> None:
            nonlocal tip_phase, tip_phase_step0, target_uv, tip_uv_meta
            if tip_phase:
                return
            tip_phase = True
            tip_phase_step0 = at_step
            if TIP_AIM_FROM_MODEL:
                target_uv, tip_uv_meta = tip_aim_uv_from_model(K, T_ee2cam, width, height)
                ahead = tip_uv_meta.get("ahead_m")
                p_cam = tip_uv_meta.get("p_cam_m")
                ahead_txt = "n/a" if ahead is None else f"{ahead*1000:.0f}mm"
                p_cam_txt = (
                    "n/a"
                    if p_cam is None
                    else f"[{round(p_cam[0]*1000)},{round(p_cam[1]*1000)},{round(p_cam[2]*1000)}]mm"
                )
                src = f"model={tip_uv_meta.get('method')} ahead={ahead_txt} p_cam={p_cam_txt}"
            else:
                target_uv = tip_phase_target_uv(width, height, K)
                cached_uv, cache_meta = load_tip_uv_cache()
                tip_uv_meta = {
                    "method": (
                        f"tip_above_{int(TIP_UV_ABOVE_PX)}px"
                        if cached_uv is not None
                        else "manual_uv_bias"
                    ),
                    "cache_source": (cache_meta or {}).get("source"),
                    "raw_tip_uv": None if cached_uv is None else cached_uv.tolist(),
                }
                src = (
                    f"servo_uv={np.round(target_uv, 1).tolist()} "
                    f"src={tip_uv_meta['method']}"
                    + (
                        f" tip={np.round(cached_uv, 1).tolist()}"
                        if cached_uv is not None
                        else ""
                    )
                )
            ahead_now = None
            if range_est.has_measurement:
                _, ahead_now = claw_to_target(robot, q_now, range_est.target_id1)
            claw_txt = "n/a" if ahead_now is None else f"{ahead_now*1000:.0f}mm"
            print(
                f"  → 进入爪尖贴合相（{reason}）：目标uv={np.round(target_uv, 1).tolist()} "
                f"(光心={np.round(optical_uv, 1).tolist()}) "
                f"{src} claw_ahead={claw_txt}",
                flush=True,
            )

        # 开局先饲进到画面中心。爪尖相留到居中之后，由主循环按距离再切。

        stall_contact = False
        prev_reach_q = None
        prev_reach_cmd = None
        merge_n = 2
        center_first = True
        tip_aim = tip_phase_target_uv(width, height, K, above_px=0.0)
        print(
            f"靠近前先把目标饲进到爪尖 {np.round(tip_aim, 1).tolist()}",
            flush=True,
        )
        for step in range(1, max_steps + 1):
            if paused_at_tip_phase:
                break
            ret, frame = cap.read()
            if not ret or frame is None:
                raise RuntimeError("腕相机读帧失败")
            last_frame = frame
            ok, uv, bbox = tracker.update(frame)
            last_bbox = bbox
            jumped = (not ok) and tracker.method == "jump_reject"
            if not ok and not jumped:
                lost += 1
                uv = np.asarray(tracker.center, dtype=float).copy()
                print(
                    f"  步{step}: 跟踪未更新 method={tracker.method} score={tracker.score:.2f} "
                    f"({lost})，继续用上一框",
                    flush=True,
                )
                if lost >= MAX_LOST_FRAMES and not range_est.has_measurement:
                    raise RuntimeError("靠近过程中目标离开可跟踪范围，且没有已锁定的三维点，已停止")
            else:
                lost = 0
            q = arm.get_joint_positions().astype(float)
            if jumped and frozen_target is not None:
                projected = project_locked_target_uv(q, frozen_target, K)
                if projected is not None:
                    uv = projected.copy()
                    print(
                        f"  步{step}: 跟踪框跳变，改用三维点投影 "
                        f"({projected[0]:.0f},{projected[1]:.0f})",
                        flush=True,
                    )
            last_uv = uv
            if center_first and step > 1:
                du = abs(float(uv[0]) - tip_aim[0])
                dv = abs(float(uv[1]) - tip_aim[1])
                if du <= 20.0 and dv <= 20.0:
                    center_first = False
                    print(
                        f"目标已在爪尖上（偏差 {du:.0f}/{dv:.0f}px），开始靠近",
                        flush=True,
                    )
                elif step > 8:
                    center_first = False
                    print(
                        f"爪尖饲进未到 20px（偏差 {du:.0f}/{dv:.0f}px），仍开始靠近",
                        flush=True,
                    )
            if prev_reach_cmd is not None:
                expected = prev_reach_cmd[2:4] - prev_reach_q[2:4]
                actual = q[2:4] - prev_reach_q[2:4]
                expected_deg = float(np.linalg.norm(expected))
                actual_deg = float(np.linalg.norm(actual))
                # 重力会让本步实测小于命令。命令已改按实测角重算，这里只记录，不当作贴合。
                if expected_deg >= STALL_CMD_DEG and actual_deg < STALL_ACTUAL_DEG:
                    merge_n = min(merge_n + 1, 6)
                    print(
                        "本步舵机落后于命令："
                        f"ID3/ID4 命令 {expected_deg:.2f}°，实测 {actual_deg:.2f}°。"
                        f"下一步合成 {merge_n} 步。"
                        f" ID3 命令 {expected[0]:+.2f}°/实测 {actual[0]:+.2f}°，"
                        f"ID4 命令 {expected[1]:+.2f}°/实测 {actual[1]:+.2f}°。",
                        flush=True,
                    )
                else:
                    merge_n = 2
            claw_dist, claw_ahead, measured = _distance_from_joints(q)
            ibvs.depth = float(
                np.clip(measured if measured is not None else JACOBIAN_ONLY_DEPTH_M, 0.10, 1.20)
            )

            margin = _margin(uv, width, height)
            if margin < HARD_MARGIN_PX:
                raise RuntimeError(f"目标距画面边缘仅 {margin:.0f}px，停止以免出画")

            first_measurement = (not had_measurement) and bool(range_est.has_measurement)
            if first_measurement:
                had_measurement = True
                dist_m = (range_est.latest or {}).get("wrist_distance_m")
                print(
                    f"  → 首次获得目标 3D（{(range_est.latest or {}).get('method')}）："
                    f"Z={None if measured is None else f'{measured*1000:.0f}mm'} "
                    f"D={None if dist_m is None else f'{float(dist_m)*1000:.0f}mm'}",
                    flush=True,
                )

            claw_dist = None
            claw_ahead = None
            tip_dz = None
            tip_dy = None
            if range_est.has_measurement:
                claw_dist, claw_ahead = claw_to_target(robot, q, range_est.target_id1)
                tip_dz = tip_height_error_m(robot, q, range_est.target_id1)
                tip_dy = tip_lateral_error_m(robot, q, range_est.target_id1)

            enter_tip, tip_why = decide_enter_tip_phase(
                claw_ahead=claw_ahead,
                has_measurement=bool(range_est.has_measurement),
                first_measurement=first_measurement,
                step=step,
                bbox=bbox,
                width=width,
                height=height,
            )
            if center_first:
                enter_tip = False
            elif FORCE_TIP_PHASE and not tip_phase:
                enter_tip = True
                tip_why = tip_why or "force_tip_resume"
            if first_measurement and not enter_tip and not center_first:
                print(
                    f"  → 首次测距判定：保持光轴相"
                    f"（ahead={None if claw_ahead is None else f'{claw_ahead*1000:.0f}mm'}，"
                    f"阈值 {TIP_PHASE_AHEAD_M*1000:.0f}mm）",
                    flush=True,
                )
            just_entered_tip = False
            if enter_tip and not tip_phase:
                _activate_tip_phase(tip_why or "enter", q, step)
                just_entered_tip = True
            if tip_phase:
                if TIP_AIM_FROM_MODEL:
                    tip_above_px = None
                    target_uv, _ = tip_aim_uv_from_model(K, T_ee2cam, width, height)
                else:
                    ahead_for_aim = (
                        contact_ahead_m(claw_ahead) if claw_ahead is not None else None
                    )
                    tip_above_px = tip_servo_above_px(
                        ahead_for_aim, claw_clearance_m + ARRIVE_AHEAD_M
                    )
                    target_uv = tip_phase_target_uv(
                        width, height, K, above_px=tip_above_px
                    )
            else:
                tip_above_px = None
                target_uv = optical_uv.copy()
            if center_first:
                tip_above_px = None
                target_uv = tip_aim.copy()

            # 刚切入爪尖相且要求暂停：先完成本步（用 tip 目标纠一次水平），再停。
            # 旧逻辑在 activate 后立刻 break，等于从未做过爪尖相饲服，肉眼只见光轴相左顶。
            if just_entered_tip and PAUSE_ON_TIP_PHASE:
                paused_at_tip_phase = True
                tip_pause_reason = tip_why or "enter"
                print(
                    "【爪尖相首步】目标已切换为 tip_uv，本步纠偏后暂停；"
                    f"err_uv={(target_uv - uv).round(1).tolist()} "
                    f"tgt={np.round(target_uv, 1).tolist()} cur={np.round(uv, 1).tolist()}",
                    flush=True,
                )

            servo_uv = np.asarray(uv, dtype=float).copy()
            servo_from = "proj" if jumped else "track"
            # 跟丢也不把饲进清零：误差和雅可比（含 1/Z）每步按当前姿态重算
            center_error = target_uv - servo_uv
            J_image = ibvs.compute_image_jacobian(q, servo_uv)
            J_cam = ibvs.camera_twist_jacobian(q)
            # 停止：前方 < 15mm 且爪尖相横向已对齐，就认定贴合，准备预按压。
            # 目标面是 10mm（5mm 空隙 + 5mm）；不到 15mm 但还偏在爪尖侧面时，只平移不再前探。
            approach_vz = 0.0
            ahead_eff = contact_ahead_m(claw_ahead)
            arrive_m = claw_clearance_m + ARRIVE_AHEAD_M
            err_u_tip = float(uv[0] - target_uv[0]) if tip_phase else 0.0
            lateral_ok = (not tip_phase) or abs(err_u_tip) <= 20.0
            forward_ok = ahead_eff is not None and ahead_eff < ACCEPT_STOP_AHEAD_M
            at_target = forward_ok and lateral_ok and not center_first
            if center_first:
                approach_vz = 0.0
            if at_target:
                print(
                    f"前方 {ahead_eff*1000:.0f}mm < {ACCEPT_STOP_AHEAD_M*1000:.0f}mm，"
                    f"横向误差 {err_u_tip:+.0f}px，认定贴合，准备预按压。",
                    flush=True,
                )
                break
            if forward_ok and tip_phase and not lateral_ok:
                print(
                    f"前方 {ahead_eff*1000:.0f}mm 已小于 {ACCEPT_STOP_AHEAD_M*1000:.0f}mm，"
                    f"目标仍偏在爪尖侧面 {err_u_tip:+.0f}px，只平移 ID1。",
                    flush=True,
                )
            elif margin >= SAFE_MARGIN_PX:
                if ahead_eff is not None:
                    approach_vz = float(
                        np.clip(0.40 * (ahead_eff - arrive_m), 0.0, 0.025)
                    )
                elif not _bbox_already_large(bbox, width, height):
                    approach_vz = EXPLORATORY_APPROACH_VZ_M

            # 靠近和饲进合成同一步，再把原来的两步一次走完。ID3/ID4 同比例放大。
            servo_a = np.degrees(_solve_active(J_image, center_error, damping=0.35))
            servo_a[4] = 0.0
            servo_a[6] = 0.0
            combined = np.zeros(4, dtype=float)
            combined += servo_a[:4]
            reach_dq = np.zeros(2, dtype=float)
            if approach_vz > 0:
                reach_dq = id3_id4_reach_dq_deg(J_cam, approach_vz, 18.0)
                combined[2] += reach_dq[0]
                combined[3] += reach_dq[1]
            one_step = schedule_joint_delta(combined, step, max_steps, min_step_deg)
            servo_delta = _merge_steps(combined, step, max_steps, min_step_deg, merge_n)
            if merge_n > 1 and float(np.max(np.abs(servo_delta - one_step))) > 0.05:
                print(
                    f"   靠近+饲进合成 {merge_n} 步 "
                    f"ID3 {one_step[2]:+.2f}→{servo_delta[2]:+.2f}° "
                    f"ID4 {one_step[3]:+.2f}→{servo_delta[3]:+.2f}°",
                    flush=True,
                )
            dq_deg = np.zeros_like(servo_a)
            dq_deg[0:4] = servo_delta
            # 编号最靠后的位姿舵机是 ID7。画面横向解在它上面，不能丢掉，也不锁死别的关节。
            dq_deg[5] = float(
                _merge_steps(np.array([servo_a[5]]), step, max_steps, min_step_deg, merge_n)[0]
            )

            predicted = J_image @ np.radians(dq_deg)
            predicted_uv = uv + predicted
            predicted_margin = _margin(predicted_uv, width, height)
            if predicted_margin < HARD_MARGIN_PX and float(np.max(np.abs(dq_deg[:4]))) > 1e-6:
                # 叠加后会出画：两路同比例缩小，不单删前探
                scale = 0.5
                for _ in range(4):
                    trial = dq_deg * scale
                    pred_uv = uv + J_image @ np.radians(trial)
                    if _margin(pred_uv, width, height) >= HARD_MARGIN_PX:
                        dq_deg = trial
                        predicted_uv = pred_uv
                        break
                    scale *= 0.5

            increment = dq_deg.copy()
            # 爪尖相只允许竖直纠偏（ID2）；不做 tip_dy→ID1（水平与光轴重合）
            tip_id1_corr = 0.0
            tip_id2_corr = 0.0
            # 爪尖相竖直：优先画面 IBVS；若 tip_dz 很大且画面 v 误差也大，补一点 ID2。
            # 画面误差大时只让 IBVS 把已跟踪像素拉回瞄准点，不加 ID2（否则整臂上抬，像素还停在原处）
            if (
                TIP_GEOM_ID2
                and tip_phase
                and tip_dz is not None
                and abs(tip_dz) > 0.012
                and abs(float(center_error[1])) > 20.0
                and ahead_eff is not None
                and ahead_eff > arrive_m
            ):
                lim = 2.5
                # tip_dz>0 目标在上方 → 抬 ID2（符号与历史 geom 一致）
                tip_id2_corr = float(np.clip(-np.degrees(tip_dz / 0.15), -lim, lim))
                if TIP_GEOM_ID2:
                    tip_id2_corr = float(np.clip(-np.degrees(tip_dz / 0.12), -lim, lim))
            elif tip_phase and tip_dz is None and abs(TIP_ID2_BIAS_DEG) > 1e-6:
                tip_id2_corr = float(TIP_ID2_BIAS_DEG)
            increment[1] += tip_id2_corr
            # 刚进爪尖相且横向差得大：ID1 先大幅转到目标那一侧，把画面拉过来。
            # err>0 表示目标在瞄准点右侧；ID1 增大=手臂向右。
            if just_entered_tip and abs(err_u_tip) > 40.0:
                d_id1 = float(np.clip(0.12 * err_u_tip, -18.0, 18.0))
                increment[0] = d_id1
                print(
                    f"   爪尖相起步横向 {err_u_tip:+.0f}px，ID1 先大幅转 {d_id1:+.1f}°",
                    flush=True,
                )
            # 目标在爪尖右侧（画面 u 更大）时，用 ID7 增大把爪子平移过去。不覆盖别的关节。
            if tip_phase and abs(err_u_tip) > 8.0:
                d_id7 = float(np.clip(0.05 * err_u_tip, -6.0, 6.0))
                increment[5] = float(increment[5]) + d_id7
                print(
                    f"   爪尖横向：目标相对爪尖 {err_u_tip:+.0f}px，ID7 {d_id7:+.1f}°",
                    flush=True,
                )
            # 无测距时小幅 ID1 侧移制造视差（纯光轴前进对运动交会近似退化）
            range_probe = 0.0
            if (
                (not range_est.has_measurement)
                and RANGE_PROBE_ID1_DEG > 1e-6
                and RANGE_PROBE_EVERY > 0
                and step % RANGE_PROBE_EVERY == 0
                and step >= 2
            ):
                sign = 1.0 if (step // RANGE_PROBE_EVERY) % 2 == 1 else -1.0
                range_probe = sign * RANGE_PROBE_ID1_DEG
                # 即使爪尖相锁了 ID1，仍允许这一拍侧移取视差
                increment[0] = range_probe
            if ibvs.shoulder_lift_compensator is not None:
                id2_residual = float(
                    np.clip(
                        id2_residual + dq_deg[1] + tip_id2_corr,
                        -MAX_ID2_DESIRED_RESIDUAL_DEG,
                        MAX_ID2_DESIRED_RESIDUAL_DEG,
                    )
                )
                compensation = ibvs.shoulder_lift_compensator.inverse_goal_delta(q, id2_residual)
                if compensation.get("action"):
                    desired = compensation["goal_delta_deg"]
                    increment[1] = desired - id2_pending
                    id2_pending = desired
                else:
                    # 重力逆映射无动作时仍保留爪尖抬爪纠偏，不要整关节清零
                    increment[1] = tip_id2_corr
                    id2_pending = 0.0
                    id2_residual = tip_id2_corr

            # 前探只放大模型求出的 ID3/ID4 组合，不再另加一段 ID4−。
            # 那段固定「5mm≈2°」会抵消模型用来稳住视线的 ID4+，相机抬头，目标沉到爪子后面。
            contact_floor = float(os.environ.get("ACT_CONTACT_MIN_REACH_DEG", "1.5"))
            # 离锁定点还远才允许把过小的前探抬到下限；近了就按模型比例走，交给越界缩短。
            if (
                ahead_eff is not None
                and ahead_eff > arrive_m + CONTACT_FLOOR_MIN_GAP_M
                and float(reach_dq[0]) < -0.05
                and float(increment[2]) > -contact_floor
            ):
                need = contact_floor / max(1e-6, -float(reach_dq[0]))
                extra = max(0.0, need - 1.0)
                increment[2] += float(reach_dq[0]) * extra
                increment[3] += float(reach_dq[1]) * extra

            command = _command_on_measured(q, q_goal, _id3_goal_increment(q, increment), arm)
            # 前探约定 ID3−；单步 ID3 大幅变正 = 小臂后撤 → 立即停并诊断
            id3_step = float(command[2] - q[2])
            id3_from_start = float(command[2] - q0[2])
            abort_back = float(os.environ.get("ACT_ID3_BACK_ABORT_DEG", "3.0"))
            if id3_step > abort_back:
                raise RuntimeError(
                    f"ID3 单步后撤 {id3_step:+.2f}° > {abort_back}°，已急停。"
                    f" reach_id3/4={reach_dq[0]:+.2f}/{reach_dq[1]:+.2f} "
                    f"full_dq={np.round(dq_deg[:4], 2).tolist()} "
                    f"servo={np.round(servo_a[:4], 2).tolist()} "
                    f"uv={np.round(uv, 1).tolist()} min_step={min_step_deg}"
                )
            if id3_from_start > abort_back * 2.5:
                raise RuntimeError(
                    f"ID3 相对起点累计后撤 {id3_from_start:+.2f}°，已急停。"
                    f" q3_start={q0[2]:.1f} → cmd={command[2]:.1f}"
                )
            if range_est.has_measurement:
                pred_dist, pred_ahead = claw_to_target(robot, command, range_est.target_id1)
                pred_eff = contact_ahead_m(pred_ahead)
                # 预测会越过锁定点的停止面：按剩余空隙缩短这一步，不靠画面决定停不停
                if pred_eff is not None and pred_eff < arrive_m:
                    gap = max(ahead_eff - arrive_m, 0.0) if ahead_eff is not None else 0.0
                    over = arrive_m - pred_eff
                    span = gap + over
                    keep = float(np.clip(gap / span, 0.15, 1.0)) if span > 1e-6 else 0.3
                    scaled = increment * keep
                    if tip_phase and abs(float(increment[1])) > 1e-6:
                        scaled = np.asarray(scaled, dtype=float).copy()
                        scaled[1] = float(increment[1])
                    scaled = _id3_goal_increment(q, scaled)
                    command = _command_on_measured(q, q_goal, scaled, arm)
                    id3_step = float(command[2] - q[2])

            prev_reach_q = q.copy()
            prev_reach_cmd = np.asarray(command, dtype=float).copy()
            arm.set_joint_positions(command)
            for _ in range(max(1, blank_frames)):
                extra_ok, extra = cap.read()
                if extra_ok and extra is not None:
                    frame = extra
            q_measured = arm.get_joint_positions().astype(float)
            q_goal[1] = float(command[1])
            claw_dist, claw_ahead, measured = _distance_from_joints(q_measured)
            ibvs.depth = float(
                np.clip(measured if measured is not None else JACOBIAN_ONLY_DEPTH_M, 0.10, 1.20)
            )
            if step % 5 == 0:
                temperature = arm.read_raw_register("Present_Temperature", JOINT_NAMES[1])
                if temperature >= MAX_ID2_TEMPERATURE_C:
                    raise RuntimeError(f"ID2 温度 {temperature}°C 达到上限")
            if frozen_target is not None:
                tip_dz = tip_height_error_m(robot, q_measured, frozen_target)
                tip_dy = tip_lateral_error_m(robot, q_measured, frozen_target)
            if claw_ahead is not None:
                ae = contact_ahead_m(claw_ahead)
                b = load_tip_contact_bias_m()
                claw_text = f"claw={claw_ahead*1000:.0f}mm"
                if abs(b) > 1e-6:
                    claw_text += f"(eff={None if ae is None else f'{ae*1000:.0f}'}mm)"
            else:
                claw_text = "claw=未测"
            tip_text = ""
            if tip_phase:
                above_txt = (
                    "" if tip_above_px is None else f" above={tip_above_px:.0f}px"
                )
                tip_text = (
                    f" tgt=({target_uv[0]:.0f},{target_uv[1]:.0f}){above_txt}"
                    f" err=({center_error[0]:+.0f},{center_error[1]:+.0f})"
                    f" dID1={float(increment[0]):+.2f}°"
                    f" tip_dz={None if tip_dz is None else f'{tip_dz*1000:+.0f}mm'}"
                    f" dID2={tip_id2_corr:+.1f}° id1_lock={'on' if TIP_LOCK_ID1 else 'off'}"
                )
            pending_why = ""
            range_now = {
                "method": "joint_fk" if frozen_target is not None else "none",
                "target_id1_m": None if frozen_target is None else frozen_target.tolist(),
                "wrist_distance_m": measured,
            }
            probe_txt = f" probeID1={range_probe:+.1f}°" if abs(range_probe) > 1e-6 else ""
            print(
                f"  步{step}: uv=({uv[0]:.0f},{uv[1]:.0f}) 边距={margin:.0f}px "
                f"{_range_text(range_est, ibvs.depth)} {claw_text} "
                f"dID3={id3_step:+.2f}° reach3/4={reach_dq[0]:+.1f}/{reach_dq[1]:+.1f}° "
                f"sv={float(np.max(np.abs(servo_delta))):.2f}°/{servo_from} Zj={ibvs.depth*1000:.0f} "
                f"vz={approach_vz*1000:.0f}mm/步 "
                f"{'爪尖相' if tip_phase else '光轴相'}{tip_text}{probe_txt} "
                f"lock={tracker.method}/{tracker.score:.2f} "
                f"range={range_now.get('method', 'none')}{pending_why}"
            )
            history.append(
                {
                    "step": step,
                    "pixel": uv.tolist(),
                    "margin_px": margin,
                    "depth_m": measured,
                    "distance_m": range_now.get("wrist_distance_m"),
                    "range_method": range_now.get("method"),
                    "target_id1_m": range_now.get("target_id1_m"),
                    "claw_distance_m": claw_dist,
                    "claw_ahead_m": claw_ahead,
                    "id3_id4_reach_deg": reach_dq.tolist(),
                    "id3_step_deg": id3_step,
                    "tip_phase": tip_phase,
                    "tip_dz_m": tip_dz,
                    "tip_dy_m": tip_dy,
                    "tip_id1_corr_deg": tip_id1_corr,
                    "tip_id2_corr_deg": tip_id2_corr,
                    "approach_vz_m": approach_vz,
                    "range_probe_id1_deg": range_probe,
                    "track_score": tracker.score,
                }
            )
            if debug_dir is not None and step % 5 == 0:
                cv2.imwrite(
                    str(debug_dir / f"approach_step_{step:02d}.jpg"),
                    _annotate(frame, uv, bbox, ibvs.depth, step, tracker.method),
                )

            # 本步运动已下发；若是爪尖相切入后的暂停点，到此停（已至少纠偏一步）
            if paused_at_tip_phase:
                print(
                    "【暂停】爪尖相首步已执行，扭矩保持。回复「继续」再跑爪尖相靠近。",
                    flush=True,
                )
                break
        else:
            if not paused_at_tip_phase:
                print(
                    "已达最大步数，停止靠近。"
                    f" 爪尖前方 {None if claw_ahead is None else f'{claw_ahead*1000:.0f}mm'}"
                    f"（贴住阈 {claw_clearance_m*1000:.0f}mm）"
                )

        arrived = (
            claw_ahead is not None
            and contact_ahead_m(claw_ahead) is not None
            and contact_ahead_m(claw_ahead) < ACCEPT_STOP_AHEAD_M
        ) or stall_contact

        if debug_dir is not None:
            cv2.imwrite(
                str(debug_dir / "approach_final.jpg"),
                _annotate(last_frame, last_uv, last_bbox, ibvs.depth, len(history), tracker.method),
            )
        return {
            "mode": "visual_approach_ibvs",
            "success": bool(arrived),
            "paused_at_tip_phase": paused_at_tip_phase,
            "tip_pause_reason": tip_pause_reason or None,
            "tip_phase": tip_phase,
            "final_pixel": last_uv.tolist(),
            "final_bbox": last_bbox,
            "final_depth_m": measured,
            "target_depth_m": target_depth_m,
            "claw_clearance_m": claw_clearance_m,
            "final_claw_ahead_m": claw_ahead,
            "target_range": range_est.latest,
            "steps": history,
            "used_ai_in_loop": False,
        }
    finally:
        try:
            cap.release()
        except Exception:
            pass


def capture_and_run_approach(arm, detection: dict, jpeg: bytes | None = None, **kwargs) -> dict:
    if jpeg is None:
        jpeg = capture_jpeg(
            kwargs.get("left_device", CAMERA_DEVICE),
            kwargs.get("width", CAMERA_WIDTH),
            kwargs.get("height", CAMERA_HEIGHT),
        )
    frame = decode_jpeg(jpeg)
    bbox = detection.get("bbox_px")
    if not bbox:
        raise RuntimeError("腕相机检测没有 bbox，无法初始化跟踪")
    return run_visual_approach(
        arm,
        initial_frame=frame,
        initial_bbox=bbox,
        initial_center=detection.get("pixel_center"),
        **{k: v for k, v in kwargs.items() if k != "left_device" or True},
    )
