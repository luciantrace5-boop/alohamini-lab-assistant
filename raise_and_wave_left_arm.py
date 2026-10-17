#!/usr/bin/env python3
"""将 AlohaMini 左臂 ID2 低速举至 0°，再执行多关节招手。

ID2 是承重关节。本脚本以约 2° 实测位移为目标逐步接近 0°，每步检查温度、
实际进展和反向运动；出现异常即停止并关闭扭矩。只有输入 ``WAVE`` 后才运动。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from gravity_compensation import ShoulderLiftCompensator
from test_analytic_ibvs import JOINT_NAMES, LEFT_ARM_PORT, LeftArmInterface
from wave_left_arm_humanlike import (
    ELBOW_FLEX,
    SHOULDER_PAN,
    WRIST_YAW,
    bounded_pose,
    move_pose_slowly,
)


SHOULDER_LIFT = JOINT_NAMES.index("arm_left_shoulder_lift")  # ID2
TARGET_SHOULDER_LIFT_DEG = 0.0
LIFT_STEP_ACTUAL_DEG = 2.0
LIFT_STEP_WAIT_S = 0.25
LIFT_TOLERANCE_DEG = 2.0
MAX_ID2_TEMPERATURE_C = 60
MAX_STALLED_STEPS = 5
MAX_WRONG_DIRECTION_STEPS = 2
GRAVITY_MODEL_PATH = (
    Path(__file__).resolve().parent
    / "gravity_identification"
    / "shoulder_lift_compensation_model.npz"
)


def move_shoulder_lift_to(
    arm: LeftArmInterface, reference: np.ndarray, target_deg: float
) -> np.ndarray:
    """低速将 ID2 的实测角度移至目标，返回保持该姿态所需的目标向量。"""
    if not GRAVITY_MODEL_PATH.exists():
        raise RuntimeError(f"缺少 ID2 重力补偿模型：{GRAVITY_MODEL_PATH}")
    compensator = ShoulderLiftCompensator(GRAVITY_MODEL_PATH)
    goal = reference.copy()
    measured = arm.get_joint_positions().astype(float)
    lo, hi = arm.joint_limits[SHOULDER_LIFT]
    target_deg = float(np.clip(target_deg, lo, hi))
    stalled_steps = 0
    wrong_direction_steps = 0

    while abs(target_deg - measured[SHOULDER_LIFT]) > LIFT_TOLERANCE_DEG:
        temperature = arm.read_raw_register("Present_Temperature", JOINT_NAMES[SHOULDER_LIFT])
        if temperature >= MAX_ID2_TEMPERATURE_C:
            raise RuntimeError(f"ID2 温度 {temperature}°C 达到安全上限 {MAX_ID2_TEMPERATURE_C}°C")

        previous = measured.copy()
        remaining = target_deg - previous[SHOULDER_LIFT]
        desired_actual_delta = float(np.clip(remaining, -LIFT_STEP_ACTUAL_DEG, LIFT_STEP_ACTUAL_DEG))
        compensation = compensator.inverse_goal_delta(previous, desired_actual_delta)
        if not compensation["action"]:
            raise RuntimeError(
                "ID2 重力补偿模型拒绝当前步："
                f"{compensation['reason']}（不进行模型范围外强行运动）"
            )

        goal[SHOULDER_LIFT] += compensation["goal_delta_deg"]
        goal[SHOULDER_LIFT] = float(np.clip(goal[SHOULDER_LIFT], lo, hi))
        arm.set_joint_positions(goal)
        time.sleep(LIFT_STEP_WAIT_S)
        measured = arm.get_joint_positions().astype(float)

        actual_delta = measured[SHOULDER_LIFT] - previous[SHOULDER_LIFT]
        print(
            f"ID2 实测 {measured[SHOULDER_LIFT]:.1f}° -> 目标 {target_deg:.1f}°，"
            f"温度 {temperature}°C，单步实际 {actual_delta:+.2f}°"
        )
        if np.sign(actual_delta) != np.sign(desired_actual_delta) and abs(actual_delta) >= 0.15:
            wrong_direction_steps += 1
        else:
            wrong_direction_steps = 0
        if abs(target_deg - measured[SHOULDER_LIFT]) >= (
            abs(target_deg - previous[SHOULDER_LIFT]) - 0.10
        ):
            stalled_steps += 1
        else:
            stalled_steps = 0
        if wrong_direction_steps >= MAX_WRONG_DIRECTION_STEPS:
            raise RuntimeError("ID2 连续向错误方向运动，已停止")
        if stalled_steps >= MAX_STALLED_STEPS:
            raise RuntimeError("ID2 连续 5 步没有足够进展，已停止")
    return goal


def main() -> None:
    print("=" * 72)
    print("AlohaMini 举手招呼：ID2 低速举至 0°，再做肩、肘、手腕协同挥手")
    print("=" * 72)
    print("确保机械臂上方及前方完全净空；ID2 是承重关节，随时可按 Ctrl+C。")
    input("扶稳左臂后按回车，读取当前位置并无冲击锁定... ")

    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    try:
        arm.connect()
        reference = arm.get_joint_positions().astype(float)
        arm.lock_current_pose(reference)
        print(f"ID2 当前 {reference[SHOULDER_LIFT]:.1f}°，将低速举至 0°。")
        if input("确认上方净空后输入 WAVE 开始；其他输入将取消： ").strip() != "WAVE":
            print("已取消，未下发举手运动命令。")
            return

        print("正在低速举手...")
        base = move_shoulder_lift_to(arm, reference, TARGET_SHOULDER_LIFT_DEG)
        print("ID2 已到举手位置，开始招手...")
        ready = bounded_pose(arm, base, {SHOULDER_PAN: 6.0, ELBOW_FLEX: 10.0})
        left_wave = bounded_pose(
            arm, base, {SHOULDER_PAN: 5.0, ELBOW_FLEX: 12.0, WRIST_YAW: 8.0}
        )
        right_wave = bounded_pose(
            arm, base, {SHOULDER_PAN: 8.0, ELBOW_FLEX: 7.0, WRIST_YAW: -8.0}
        )
        current = move_pose_slowly(arm, base, ready)
        for cycle in range(1, 3):
            print(f"第 {cycle}/2 次招手")
            current = move_pose_slowly(arm, current, left_wave)
            current = move_pose_slowly(arm, current, right_wave)
        print("招手完成，正在回到举手前姿态...")
        move_pose_slowly(arm, current, base)
        move_shoulder_lift_to(arm, base, float(reference[SHOULDER_LIFT]))
        print("已回到举手前的 ID2 姿态。")
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，停止继续下发动作。")
    except Exception as exc:
        print(f"举手招手未完成：{exc}", file=sys.stderr)
    finally:
        try:
            arm.disconnect()
        except Exception as exc:
            print(f"关闭扭矩时出现异常：{exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
