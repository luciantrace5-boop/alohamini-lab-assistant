#!/usr/bin/env python3
"""低速、基于当前姿态的 AlohaMini 左臂多关节招手。

动作只在用户输入 ``WAVE`` 后执行。它不使用固定的绝对姿态：肩、肘和
手腕的所有目标都相对启动时的实测姿态生成，并受各自校准限位约束。
"""

from __future__ import annotations

import sys
import time

import numpy as np

from test_analytic_ibvs import JOINT_NAMES, LEFT_ARM_PORT, LeftArmInterface


# 仅三个关节参与“人形”招手：肩部轻摆、肘部轻屈伸、手腕左右挥动。
SHOULDER_PAN = JOINT_NAMES.index("arm_left_shoulder_pan")  # ID1
ELBOW_FLEX = JOINT_NAMES.index("arm_left_elbow_flex")      # ID3
WRIST_YAW = JOINT_NAMES.index("arm_left_wrist_yaw")        # ID7
ACTIVE_INDICES = (SHOULDER_PAN, ELBOW_FLEX, WRIST_YAW)

# 保守首次参数：所有偏移均相对当前实测姿态，不使用预设绝对关节角。
STEP_DEG = 1.5
STEP_INTERVAL_S = 0.12
RESPONSE_TIMEOUT_S = 1.5
MIN_RESPONSE_RATIO = 0.45


def bounded_pose(arm: LeftArmInterface, reference: np.ndarray, offsets: dict[int, float]) -> np.ndarray:
    """将相对偏移转换为经过校准限位限制的关节目标。"""
    goal = reference.copy()
    for index, offset in offsets.items():
        lo, hi = arm.joint_limits[index]
        goal[index] = float(np.clip(reference[index] + offset, lo, hi))
    return goal


def move_pose_slowly(arm: LeftArmInterface, start: np.ndarray, target: np.ndarray) -> np.ndarray:
    """以最多 1° 的小步移动，并验证每个有计划位移的关节实际跟随。"""
    requested = target - start
    steps = max(1, int(np.ceil(np.max(np.abs(requested[list(ACTIVE_INDICES)])) / STEP_DEG)))
    measured_before = arm.get_joint_positions().astype(float)

    for alpha in np.linspace(0.0, 1.0, steps + 1)[1:]:
        arm.set_joint_positions(start + requested * alpha)
        time.sleep(STEP_INTERVAL_S)

    measured_after = measured_before.copy()
    deadline = time.monotonic() + RESPONSE_TIMEOUT_S
    while time.monotonic() < deadline:
        measured_after = arm.get_joint_positions().astype(float)
        responsive = True
        for index in ACTIVE_INDICES:
            planned = target[index] - measured_before[index]
            actual = measured_after[index] - measured_before[index]
            if abs(planned) >= 1.0 and abs(actual) < abs(planned) * MIN_RESPONSE_RATIO:
                responsive = False
                break
        if responsive:
            break
        time.sleep(0.10)

    print(
        "实测角度："
        + ", ".join(
            f"{JOINT_NAMES[i]} 目标={target[i]:.1f}° / 实测={measured_after[i]:.1f}°"
            for i in ACTIVE_INDICES
        )
    )
    for index in ACTIVE_INDICES:
        planned = target[index] - measured_before[index]
        actual = measured_after[index] - measured_before[index]
        if abs(planned) >= 1.0 and abs(actual) < abs(planned) * MIN_RESPONSE_RATIO:
            raise RuntimeError(
                f"{JOINT_NAMES[index]} 实际响应不足，已停止动作；请勿通过增大幅度强行重试。"
            )
    return target


def main() -> None:
    print("=" * 72)
    print("AlohaMini 左臂人形招手：肩部 + 肘部 + 手腕的低速协同动作")
    print("=" * 72)
    print("确保机械臂周围无人、无障碍物，并随时可按 Ctrl+C。")
    input("扶稳左臂后按回车，程序将读取当前位置并无冲击锁定... ")

    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    try:
        arm.connect()
        reference = arm.get_joint_positions().astype(float)
        arm.lock_current_pose(reference)

        # 先轻微“抬手”，随后让肩、肘、手腕形成两次小幅摆动。
        ready = bounded_pose(arm, reference, {SHOULDER_PAN: 6.0, ELBOW_FLEX: 10.0})
        left_wave = bounded_pose(
            arm, reference, {SHOULDER_PAN: 5.0, ELBOW_FLEX: 12.0, WRIST_YAW: 8.0}
        )
        right_wave = bounded_pose(
            arm, reference, {SHOULDER_PAN: 8.0, ELBOW_FLEX: 7.0, WRIST_YAW: -8.0}
        )
        print("动作范围均相对当前姿态：肩部最多 8°、肘部最多 12°、手腕最多 ±8°。")
        if input("确认安全后输入 WAVE 开始；其他输入将取消： ").strip() != "WAVE":
            print("已取消，未下发招手运动命令。")
            return

        current = reference
        print("进入招手姿态...")
        current = move_pose_slowly(arm, current, ready)
        for cycle in range(1, 3):
            print(f"第 {cycle}/2 次招手")
            current = move_pose_slowly(arm, current, left_wave)
            current = move_pose_slowly(arm, current, right_wave)
        print("低速回到启动姿态...")
        move_pose_slowly(arm, current, reference)
        print("招手完成。")
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，停止继续下发动作。")
    except Exception as exc:
        print(f"招手未完成：{exc}", file=sys.stderr)
    finally:
        try:
            arm.disconnect()
        except Exception as exc:
            print(f"关闭扭矩时出现异常：{exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
