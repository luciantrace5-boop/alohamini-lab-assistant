#!/usr/bin/env python3
"""清升降台视野：只把左臂往左甩开（ID1−），ID2 不动。

robot_model：shoulder_pan(ID1) 角度增大时手臂向右 → 往左 = ID1 减小。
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

# 相对当前再往左甩多少度（ID1−）
LEFT_SWING_DEG = float(os.environ.get("CLEAR_LIFT_LEFT_SWING_DEG", "40"))


def main() -> int:
    arm = LeftArmInterface(LEFT_ARM_PORT)
    arm.connect()
    try:
        measured = arm.get_joint_positions().astype(float)
        current, notes = prepare_hold_pose(measured, arm.joint_limits)
        if notes:
            print("限位微调: " + "; ".join(notes), flush=True)
        arm.lock_current_pose(current)
        limits = arm.joint_limits
        goal = current.copy()
        # 只动 ID1：往左（减小）；其余关节保持，避免抬肩挡画面
        id1_left = float(current[0]) - abs(LEFT_SWING_DEG)
        goal[0] = float(np.clip(id1_left, limits[0][0] + 2.0, limits[0][1] - 2.0))
        goal = clamp_plan(goal, limits, "清升降视野")
        print(
            f"清升降视野（左臂往左 ID1−{abs(LEFT_SWING_DEG):.0f}°，ID2不动）→ ID1–ID4="
            f"{goal[0]:.1f}/{goal[1]:.1f}/{goal[2]:.1f}/{goal[3]:.1f}°",
            flush=True,
        )
        if abs(float(goal[0]) - float(current[0])) < 1.0:
            print("已接近左侧限位，无需再摆。", flush=True)
        else:
            move_coordinated(arm, current, goal, "清升降视野-左臂往左")
            time.sleep(0.3)
        q = arm.get_joint_positions().astype(float)
        print(
            f"到位 Present ID1–ID4={q[0]:.1f}/{q[1]:.1f}/{q[2]:.1f}/{q[3]:.1f}°",
            flush=True,
        )
        arm.lock_current_pose(q)
    finally:
        try:
            arm.bus.disconnect(disable_torque=False)
        except Exception:
            try:
                arm.disconnect()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
