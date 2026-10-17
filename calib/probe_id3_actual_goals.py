#!/usr/bin/env python3
"""在四个 ID3 角度上，找出前伸实测约 2°、3° 时要写的 Goal。ID2 Goal 不动。"""
from __future__ import annotations

import time

import numpy as np

from test_analytic_ibvs import LEFT_ARM_PORT, LeftArmInterface

ANCHORS = (-25.0, -35.0, -45.0, -55.0)
TARGETS = (2.0, 3.0)
# 由已有曲线粗估的前伸 Goal（负号=ID3 减小）
GUESSES = {
    -25.0: {2.0: 3.6, 3.0: 4.4},
    -35.0: {2.0: 3.8, 3.0: 4.8},
    -45.0: {2.0: 4.0, 3.0: 5.3},
    -55.0: {2.0: 4.4, 3.0: 5.8},
}


def _read(arm) -> np.ndarray:
    return arm.get_joint_positions().astype(float)


def _command_id3(arm, target_deg: float, settle_s: float = 0.9) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = float(arm.joint_limits[2][0]) + 2.0, float(arm.joint_limits[2][1]) - 2.0
    present = _read(arm)
    goals = arm.get_joint_goals().astype(float)
    cmd = goals.copy()
    cmd[1] = float(goals[1])
    for index in (0, 3, 4, 5, 6):
        cmd[index] = float(present[index])
    cmd[2] = float(np.clip(target_deg, lo, hi))
    arm.set_joint_positions(cmd)
    time.sleep(settle_s)
    return present, _read(arm)


def _go(arm, target: float) -> np.ndarray:
    q = _read(arm)
    for n in range(1, 12):
        err = float(target - q[2])
        if abs(err) <= 1.0:
            return q
        step = float(np.clip(err * 2.2, -4.0, 4.0))
        if abs(step) < 1.6:
            step = float(np.sign(err) * 2.0)
        before, q = _command_id3(arm, float(q[2]) + step)
        print(
            f"   回锚 {n}: 命令 {step:+.2f}° 实测 {q[2] - before[2]:+.2f}° ID3={q[2]:.2f}°",
            flush=True,
        )
    return q


def main() -> int:
    arm = LeftArmInterface(LEFT_ARM_PORT)
    arm.connect()
    try:
        q0 = _read(arm)
        g0 = arm.get_joint_goals().astype(float)
        print(
            f"起点 ID3={q0[2]:.2f}° ID2={q0[1]:.2f}° Goal={g0[1]:.2f}°",
            flush=True,
        )
        print("angle want_actual goal_cmd measured", flush=True)
        for anchor in ANCHORS:
            for want in TARGETS:
                _go(arm, anchor)
                q = _read(arm)
                guess = GUESSES[anchor][want]
                goal_mag = guess
                measured = None
                for attempt in range(1, 4):
                    before, after = _command_id3(arm, float(q[2]) - goal_mag)
                    measured = float(before[2] - after[2])  # 前伸为正
                    print(
                        f"ID3={before[2]:.1f} want={want:.1f} goal=-{goal_mag:.2f} "
                        f"actual_fwd={measured:.2f} try={attempt}",
                        flush=True,
                    )
                    if abs(measured - want) <= 0.35 or attempt == 3:
                        break
                    if measured < 0.2:
                        goal_mag += 1.5
                    else:
                        goal_mag *= want / measured
                    goal_mag = float(np.clip(goal_mag, 1.5, 8.0))
                    q = _go(arm, anchor)
        return 0
    finally:
        try:
            arm.bus.disconnect(disable_torque=False)
        except Exception:
            pass
        print("测完，扭矩保持。", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
