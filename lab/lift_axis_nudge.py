#!/usr/bin/env python3
"""升降柱相对挪动（右侧总线 ID11），不依赖 lekiwi_host。

按用户现场接线说明，升降台三芯总线线接到右侧 Waveshare 驱动板；右板 DC 供电需另行确认。
高度零点需要 homing 才绝对可信；本模块只做相对 Δmm。
当前 alohamini2lite 配置的机械参数为 lead 84mm/rev、dir_sign=-1；实际方向和行程仍须验证。
"""
from __future__ import annotations

import math
import os
import time
from typing import Any

LIFT_PORT = os.environ.get("LIFT_AXIS_PORT", "/dev/am_arm_follower_right")
LEAD_MM_PER_REV = float(os.environ.get("LIFT_LEAD_MM_PER_REV", "84"))
DIR_SIGN = int(os.environ.get("LIFT_DIR_SIGN", "-1"))
TICKS_PER_REV = 4096.0
V_CMD = int(os.environ.get("LIFT_NUDGE_VEL", "900"))
MAX_CURRENT_MA = int(os.environ.get("LIFT_MAX_CURRENT_MA", "450"))
MAX_NUDGE_MM = 5.0
DEFAULT_DELTA_MM = float(os.environ.get("LIFT_NUDGE_MM", str(MAX_NUDGE_MM)))


def _mm_per_tick() -> float:
    return LEAD_MM_PER_REV / TICKS_PER_REV


def suggest_direction_from_bbox(
    bbox_px: list[float] | tuple[float, ...] | None,
    *,
    image_h: int = 480,
    low_frac: float = 0.78,
    high_frac: float = 0.22,
) -> str | None:
    """根据升降画面里目标竖直位置建议升降方向。

    目标贴画面上方 → 相机偏低 → 升高（up）
    目标贴画面下方 → 相机偏高 → 降低（down）
    中间 → None
    """
    if not bbox_px or len(bbox_px) != 4 or image_h <= 0:
        return None
    try:
        y0, y1 = float(bbox_px[1]), float(bbox_px[3])
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(y0) or not math.isfinite(y1) or y0 < 0 or y1 > image_h or y1 <= y0:
        return None
    cy = 0.5 * (y0 + y1)
    frac = cy / float(image_h)
    if frac <= high_frac:
        return "up"
    if frac >= low_frac:
        return "down"
    return None


def suggest_yaw_from_bbox(
    bbox_px: list[float] | tuple[float, ...] | None,
    *,
    image_w: int = 640,
    left_frac: float = 0.46,
    right_frac: float = 0.54,
    max_step_deg: float = 10.0,
) -> float | None:
    """Compatibility wrapper returning the planned signed yaw in degrees."""
    plan = plan_yaw_from_bbox(
        bbox_px,
        image_w=image_w,
        left_frac=left_frac,
        right_frac=right_frac,
        max_step_deg=max_step_deg,
    )
    return None if plan is None else float(plan["delta_deg"])


def plan_yaw_from_bbox(
    bbox_px: list[float] | tuple[float, ...] | None,
    *,
    image_w: int = 640,
    left_frac: float = 0.46,
    right_frac: float = 0.54,
    max_step_deg: float = 10.0,
) -> dict[str, Any] | None:
    """Create an auditable semantic yaw suggestion without sending a command.

    Image-left maps to semantic ``turn_left`` and image-right to ``turn_right``.
    ``delta_deg`` preserves the current assumed yaw sign convention; the actuator
    must separately have a physically confirmed sign mapping before execution.
    """
    if not bbox_px or len(bbox_px) != 4 or image_w <= 0:
        return None
    try:
        x0, y0, x1, y1 = (float(value) for value in bbox_px)
    except (TypeError, ValueError, OverflowError):
        return None
    values = (x0, y0, x1, y1, float(max_step_deg), float(left_frac), float(right_frac))
    if not all(math.isfinite(value) for value in values):
        return None
    if x0 < 0 or x1 > image_w or x1 <= x0 or y0 < 0 or y1 <= y0:
        return None
    if max_step_deg <= 0 or not 0 <= left_frac < right_frac <= 1:
        return None
    cx = 0.5 * (x0 + x1)
    frac = cx / float(image_w)
    if left_frac <= frac <= right_frac:
        return None
    err = 0.5 - frac  # assumed positive yaw means left
    scale = max(-1.0, min(1.0, err / 0.5))
    step = scale * float(max_step_deg)
    if abs(step) < 1.0:
        return None
    yaw_mapping_confirmed = os.environ.get(
        "CHASSIS_YAW_MAPPING_CONFIRMED", "0"
    ).strip().lower() in {"1", "true", "yes", "on"}
    try:
        yaw_left_sign = int(os.environ.get("CHASSIS_YAW_LEFT_SIGN", ""))
    except ValueError:
        yaw_left_sign = 0
    yaw_mapping_ready = yaw_mapping_confirmed and yaw_left_sign in {-1, 1}
    return {
        "decision": "turn_left" if step > 0 else "turn_right",
        "image_center_x_px": cx,
        "normalized_center_x": frac,
        "delta_deg": float(step),
        "basis": "bbox_center_x",
        "actuator_mapping_confirmed": yaw_mapping_ready,
        "actuator_left_sign": yaw_left_sign if yaw_mapping_ready else None,
    }


def nudge_lift_mm(
    delta_mm: float,
    *,
    dry_run: bool = True,
    port: str | None = None,
) -> dict[str, Any]:
    """相对升降。delta_mm>0 升高，<0 降低。"""
    try:
        if isinstance(delta_mm, bool):
            raise ValueError("delta_mm must be a finite number")
        delta_mm = float(delta_mm)
    except (TypeError, ValueError, OverflowError):
        return {
            "ok": False,
            "skill": "adjust_view",
            "error": "升降步长必须是有限数值",
            "port": port or LIFT_PORT,
            "dry_run": dry_run,
        }
    report: dict[str, Any] = {
        "ok": True,
        "skill": "adjust_view",
        "delta_mm": delta_mm,
        "port": port or LIFT_PORT,
        "dry_run": dry_run,
    }
    if not math.isfinite(delta_mm):
        report["ok"] = False
        report["error"] = "升降步长必须是有限数值"
        return report
    if abs(delta_mm) > MAX_NUDGE_MM:
        report["ok"] = False
        report["error"] = f"单次升降请求步长不能超过 {MAX_NUDGE_MM:g} mm"
        return report
    if abs(delta_mm) < 0.5:
        report["skipped"] = True
        report["reason"] = "delta 太小"
        return report
    if dry_run:
        report["note"] = f"dry-run：未发升降命令；单次请求步长上限 {MAX_NUDGE_MM:g} mm"
        return report
    if os.environ.get("LIFT_MOTION_ENABLE", "").strip().lower() not in {
        "1", "true", "yes", "on"
    }:
        report["ok"] = False
        report["error"] = (
            "实动默认关闭；仅在核实升降机构、供电、机械支撑和急停后，"
            "显式设置 LIFT_MOTION_ENABLE=1 才可启用"
        )
        return report

    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus, OperatingMode

    bus = FeetechMotorsBus(
        port=port or LIFT_PORT,
        motors={"lift_axis": Motor(11, "sts3215", MotorNormMode.DEGREES)},
    )
    try:
        bus.connect()
    except Exception as exc:
        # 缺舵机或总线不可用时不得把整段对话打崩
        report["ok"] = False
        report["error"] = f"升降舵机不可用（{port or LIFT_PORT} ID11）：{exc}"
        return report
    name = "lift_axis"
    try:
        bus.write("Torque_Enable", name, 1)
        bus.write("Operating_Mode", name, OperatingMode.VELOCITY.value)
        tick0 = int(bus.read("Present_Position", name, normalize=False))
        # 速度符号：升高为正 delta → 需要与 dir_sign 组合
        # LiftAxis: Goal_Velocity = dir_sign * v_cmd，其中 v_cmd 与 (target-cur) 同号。
        # 这里用开环：按预计时间跑，靠 tick 差估计行程。
        speed = V_CMD if delta_mm > 0 else -V_CMD
        goal_vel = int(DIR_SIGN * speed)
        expected_tick_sign = 1 if goal_vel > 0 else -1
        mm_per_sec = abs(speed) / 360.0 * LEAD_MM_PER_REV  # 粗估：速度单位≈电机角速度刻度
        # Feetech velocity units are not deg/s exactly; use tick feedback stop instead.
        bus.write("Goal_Velocity", name, goal_vel)
        target_ticks = abs(delta_mm) / _mm_per_tick()
        moved = 0.0
        last = tick0
        peak_ma = 0
        t0 = time.monotonic()
        timed_out = False
        while moved < target_ticks * 0.92:
            time.sleep(0.05)
            now = int(bus.read("Present_Position", name, normalize=False))
            delta = now - last
            half = TICKS_PER_REV * 0.5
            if delta > half:
                delta -= TICKS_PER_REV
            elif delta < -half:
                delta += TICKS_PER_REV
            directed_delta = delta * expected_tick_sign
            if directed_delta < -1:
                report["ok"] = False
                report["error"] = "升降编码器方向与命令预期相反，已请求停止"
                break
            moved += max(0, directed_delta)
            last = now
            try:
                raw = int(bus.read("Present_Current", name, normalize=False))
            except Exception as exc:
                report["ok"] = False
                report["error"] = f"无法读取升降电流反馈，已请求停止：{exc}"
                break
            ma = abs(raw) * 6.5
            peak_ma = max(peak_ma, ma)
            if ma >= MAX_CURRENT_MA:
                report["ok"] = False
                report["error"] = f"升降电流过大 {ma:.0f}mA"
                break
            if time.monotonic() - t0 > max(2.0, abs(delta_mm) / 5.0 + 3.0):
                timed_out = True
                report["ok"] = False
                report["error"] = "升降等待超时，不能确认已完成目标行程"
                break
        bus.write("Goal_Velocity", name, 0)
        time.sleep(0.1)
        tick1 = int(bus.read("Present_Position", name, normalize=False))
        report.update(
            {
                "tick0": tick0,
                "tick1": tick1,
                "moved_ticks": moved,
                "moved_mm_est": moved * _mm_per_tick(),
                "peak_current_ma": peak_ma,
                "mm_per_sec_est": mm_per_sec,
                "timed_out": timed_out,
            }
        )
        if report.get("error"):
            report["ok"] = False
        return report
    finally:
        try:
            bus.write("Goal_Velocity", name, 0)
        except Exception:
            pass
        try:
            bus.disconnect(disable_torque=False)
        except Exception:
            pass


def nudge_direction(
    direction: str,
    *,
    delta_mm: float | None = None,
    dry_run: bool = True,
) -> dict[str, Any]:
    direction = str(direction or "").strip().lower()
    try:
        raw_step = delta_mm if delta_mm is not None else DEFAULT_DELTA_MM
        if isinstance(raw_step, bool):
            raise ValueError("delta_mm must be a finite number")
        step = float(raw_step)
    except (TypeError, ValueError, OverflowError):
        return {"ok": False, "skill": "adjust_view", "error": "升降步长必须是有限数值"}
    if not math.isfinite(step) or abs(step) > MAX_NUDGE_MM:
        return {
            "ok": False,
            "skill": "adjust_view",
            "error": f"升降步长必须有限且单次请求不超过 {MAX_NUDGE_MM:g} mm",
        }
    if direction in {"up", "升", "升高", "抬高", "抬升"}:
        signed = abs(step)
    elif direction in {"down", "降", "降低", "下降"}:
        signed = -abs(step)
    else:
        return {"ok": False, "skill": "adjust_view", "error": f"未知方向 {direction!r}"}
    out = nudge_lift_mm(signed, dry_run=dry_run)
    out["direction"] = direction
    return out
