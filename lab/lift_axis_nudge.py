#!/usr/bin/env python3
"""升降柱相对挪动（右总线 ID11），不依赖 lekiwi_host。

高度零点需要 homing 才绝对可信；本模块只做相对 Δmm，够「画面太高/太低」纠偏。
机械参数与 LiftAxisConfig 默认一致：lead 84mm/rev，dir_sign=-1。
"""
from __future__ import annotations

import os
import time
from typing import Any

LIFT_PORT = os.environ.get("LIFT_AXIS_PORT", "/dev/ttyACM1")
LEAD_MM_PER_REV = float(os.environ.get("LIFT_LEAD_MM_PER_REV", "84"))
DIR_SIGN = int(os.environ.get("LIFT_DIR_SIGN", "-1"))
TICKS_PER_REV = 4096.0
V_CMD = int(os.environ.get("LIFT_NUDGE_VEL", "900"))
MAX_CURRENT_MA = int(os.environ.get("LIFT_MAX_CURRENT_MA", "450"))
DEFAULT_DELTA_MM = float(os.environ.get("LIFT_NUDGE_MM", "25"))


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
    if not bbox_px or len(bbox_px) < 4 or image_h <= 0:
        return None
    cy = 0.5 * (float(bbox_px[1]) + float(bbox_px[3]))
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
    """根据升降画面水平位置建议底盘原地偏航（度）。

    目标偏左 → 正偏航（朝左转过来）；偏右 → 负偏航。
    只有框心落在画面宽度约 46%–54% 才算在中间。
    步长按偏离画面中心比例缩放，单次不超过 max_step_deg。
    """
    if not bbox_px or len(bbox_px) < 4 or image_w <= 0:
        return None
    cx = 0.5 * (float(bbox_px[0]) + float(bbox_px[2]))
    frac = cx / float(image_w)
    if left_frac <= frac <= right_frac:
        return None
    # 偏离中心：|frac-0.5|∈[0,0.5] → 步长比例
    err = 0.5 - frac  # 左为正
    scale = max(-1.0, min(1.0, err / 0.5))
    step = scale * float(max_step_deg)
    if abs(step) < 1.0:
        return None
    return float(step)


def nudge_lift_mm(
    delta_mm: float,
    *,
    dry_run: bool = True,
    port: str | None = None,
) -> dict[str, Any]:
    """相对升降。delta_mm>0 升高，<0 降低。"""
    delta_mm = float(delta_mm)
    report: dict[str, Any] = {
        "ok": True,
        "skill": "adjust_view",
        "delta_mm": delta_mm,
        "port": port or LIFT_PORT,
        "dry_run": dry_run,
    }
    if abs(delta_mm) < 0.5:
        report["skipped"] = True
        report["reason"] = "delta 太小"
        return report
    if dry_run:
        report["note"] = "dry-run：未发升降命令"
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
        # 升降柱是独立总线 ID11，与左臂无关；缺舵机时不得把整段对话打崩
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
        mm_per_sec = abs(speed) / 360.0 * LEAD_MM_PER_REV  # 粗估：速度单位≈电机角速度刻度
        # Feetech velocity units are not deg/s exactly; use tick feedback stop instead.
        bus.write("Goal_Velocity", name, goal_vel)
        target_ticks = abs(delta_mm) / _mm_per_tick()
        moved = 0.0
        last = tick0
        peak_ma = 0
        t0 = time.time()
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
            moved += abs(delta)
            last = now
            try:
                raw = int(bus.read("Present_Current", name, normalize=False))
                ma = abs(raw) * 6.5
                peak_ma = max(peak_ma, ma)
                if ma >= MAX_CURRENT_MA:
                    report["ok"] = False
                    report["error"] = f"升降电流过大 {ma:.0f}mA"
                    break
            except Exception:
                pass
            if time.time() - t0 > max(2.0, abs(delta_mm) / 5.0 + 3.0):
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
    step = float(delta_mm if delta_mm is not None else DEFAULT_DELTA_MM)
    if direction in {"up", "升", "升高", "抬高", "抬升"}:
        signed = abs(step)
    elif direction in {"down", "降", "降低", "下降"}:
        signed = -abs(step)
    else:
        return {"ok": False, "skill": "adjust_view", "error": f"未知方向 {direction!r}"}
    out = nudge_lift_mm(signed, dry_run=dry_run)
    out["direction"] = direction
    return out
