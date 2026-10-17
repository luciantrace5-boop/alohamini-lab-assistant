#!/usr/bin/env python3
"""恢复到最近一次成功观察位（松力前），扭矩保持。

默认角来自 2026-10-13 wrist7 观察成功帧；可用 OBSERVE_Q_DEG 覆盖。
ID2 经 move_coordinated → inverse_goal_delta，禁止 Present 整臂覆盖 Goal。
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from lift_camera_to_left_view import (  # noqa: E402
    LEFT_ARM_PORT,
    clamp_plan,
    move_coordinated,
    prepare_hold_pose,
)
from test_analytic_ibvs import LeftArmInterface  # noqa: E402

# 观察位 Present（松力前）：ID1..gripper
DEFAULT_Q = [
    1.7582417726516724,
    107.07691955566406,
    -51.16483688354492,
    -85.62637329101562,
    -2.2857143878936768,
    10.285714149475098,
    -21.27472496032715,
]


def _parse_q() -> np.ndarray:
    raw = os.environ.get("OBSERVE_Q_DEG", "").strip()
    if raw:
        vals = [float(x) for x in raw.replace(";", ",").split(",") if x.strip()]
        if len(vals) < 7:
            raise SystemExit(f"OBSERVE_Q_DEG 需要 7 个数，得到 {len(vals)}")
        return np.asarray(vals[:7], dtype=float)
    return np.asarray(DEFAULT_Q, dtype=float)


def main() -> int:
    target = _parse_q()
    arm = LeftArmInterface(LEFT_ARM_PORT)
    arm.connect()
    try:
        measured = arm.get_joint_positions().astype(float)
        current, notes = prepare_hold_pose(measured, arm.joint_limits)
        if notes:
            print("限位微调: " + "; ".join(notes), flush=True)
        # 锁住当前（可能已塌）再规划回观察位；命令基底用 Goal
        goals = arm.get_joint_goals().astype(float)
        hold = prepare_hold_pose(goals, arm.joint_limits)[0]
        arm.lock_current_pose(hold)
        goal = clamp_plan(target.copy(), arm.joint_limits, "恢复观察位")
        print(
            f"恢复观察位 Present→Goal目标 ID1–ID4="
            f"{goal[0]:.1f}/{goal[1]:.1f}/{goal[2]:.1f}/{goal[3]:.1f}° "
            f"ID7={goal[5]:.1f}° grip={goal[6]:.1f}°",
            flush=True,
        )
        print(
            f"当前 Present ID1–ID4="
            f"{measured[0]:.1f}/{measured[1]:.1f}/{measured[2]:.1f}/{measured[3]:.1f}°",
            flush=True,
        )
        start = arm.get_joint_positions().astype(float)
        move_coordinated(arm, start, goal, "恢复观察位")
        time.sleep(0.35)
        q = arm.get_joint_positions().astype(float)
        arm.lock_current_pose(q)
        print(
            f"到位 Present ID1–ID4={q[0]:.1f}/{q[1]:.1f}/{q[2]:.1f}/{q[3]:.1f}° "
            f"ID7={q[5]:.1f}° grip={q[6]:.1f}° 扭矩保持",
            flush=True,
        )
    finally:
        try:
            arm.bus.disconnect(disable_torque=False)
            print("总线已断，扭矩保持。", flush=True)
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
