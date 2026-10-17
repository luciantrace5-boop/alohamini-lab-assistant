#!/usr/bin/env python3
"""以低速小幅度挥动 AlohaMini 左臂的手腕偏航关节。

本脚本不会在导入时连接硬件；只有手动运行、完成无冲击接管，并输入
``WAVE`` 确认后才会下发运动命令。运动仅作用于 ID7（手腕偏航），
其余六个关节维持启动时读取到的姿态。
"""

from __future__ import annotations

import sys
import time

import numpy as np

from test_analytic_ibvs import JOINT_NAMES, LEFT_ARM_PORT, LeftArmInterface


# 保守的首次实机参数。每次只更新 1°，间隔 0.18 秒。
WAVE_JOINT_INDEX = JOINT_NAMES.index("arm_left_wrist_yaw")  # 物理 ID7
WAVE_AMPLITUDE_DEG = 6.0
STEP_DEG = 1.0
STEP_INTERVAL_S = 0.18
WAVE_CYCLES = 2
ACTUAL_RESPONSE_TIMEOUT_S = 1.5
MIN_RESPONSE_RATIO = 0.50


def move_wrist_yaw_slowly(
    arm: LeftArmInterface, reference_q: np.ndarray, from_deg: float, to_deg: float
) -> tuple[float, float]:
    """以 1° 小步插值移动 ID7，并确认实测角至少跟随目标的一半。"""
    lo, hi = arm.joint_limits[WAVE_JOINT_INDEX]
    safe_target = float(np.clip(to_deg, lo, hi))
    if safe_target != to_deg:
        print(f"目标 {to_deg:.1f}° 超出校准限位，已限制为 {safe_target:.1f}°")

    steps = max(1, int(np.ceil(abs(safe_target - from_deg) / STEP_DEG)))
    measured_before = float(arm.get_joint_positions()[WAVE_JOINT_INDEX])
    for yaw_deg in np.linspace(from_deg, safe_target, steps + 1)[1:]:
        goal = reference_q.copy()
        goal[WAVE_JOINT_INDEX] = yaw_deg
        arm.set_joint_positions(goal)
        time.sleep(STEP_INTERVAL_S)

    deadline = time.monotonic() + ACTUAL_RESPONSE_TIMEOUT_S
    measured_after = measured_before
    while time.monotonic() < deadline:
        measured_after = float(arm.get_joint_positions()[WAVE_JOINT_INDEX])
        requested = safe_target - measured_before
        actual = measured_after - measured_before
        if abs(requested) < 0.1 or abs(actual) >= abs(requested) * MIN_RESPONSE_RATIO:
            break
        time.sleep(0.10)

    print(
        f"ID7 目标 {safe_target:.1f}°，实测 {measured_after:.1f}° "
        f"（起点 {measured_before:.1f}°）"
    )
    requested = safe_target - measured_before
    actual = measured_after - measured_before
    if abs(requested) >= 0.1 and abs(actual) < abs(requested) * MIN_RESPONSE_RATIO:
        raise RuntimeError(
            "ID7 实际响应不足，已停止挥手。请检查 ID7 舵机、连杆和校准；"
            "不要通过增大动作幅度强行重试。"
        )
    return safe_target, measured_after


def main() -> None:
    print("=" * 72)
    print("AlohaMini 左臂打招呼：仅低速摆动手腕偏航（ID7）")
    print("=" * 72)
    print("运行前：确保机械臂周围无人、无障碍物，并随时可按 Ctrl+C。")
    input("扶稳左臂后按回车，程序将读取当前位置并无冲击锁定... ")

    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    try:
        arm.connect()
        reference_q = arm.get_joint_positions().astype(float)
        arm.lock_current_pose(reference_q)

        center = float(reference_q[WAVE_JOINT_INDEX])
        lo, hi = arm.joint_limits[WAVE_JOINT_INDEX]
        left = float(np.clip(center + WAVE_AMPLITUDE_DEG, lo, hi))
        right = float(np.clip(center - WAVE_AMPLITUDE_DEG, lo, hi))
        print(
            f"已锁定当前姿态。ID7 当前 {center:.1f}°；"
            f"挥手范围 {right:.1f}° 到 {left:.1f}°，共 {WAVE_CYCLES} 次。"
        )
        if input("确认安全后输入 WAVE 开始；其他输入将取消： ").strip() != "WAVE":
            print("已取消，未下发挥手运动命令。")
            return

        current = center
        for cycle in range(1, WAVE_CYCLES + 1):
            print(f"第 {cycle}/{WAVE_CYCLES} 次挥手")
            current, _ = move_wrist_yaw_slowly(arm, reference_q, current, left)
            current, _ = move_wrist_yaw_slowly(arm, reference_q, current, right)

        print("正在低速回到起始手腕角度...")
        move_wrist_yaw_slowly(arm, reference_q, current, center)
        print("挥手完成。")
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，停止继续下发动作。")
    except Exception as exc:
        print(f"挥手未完成：{exc}", file=sys.stderr)
    finally:
        # 无论正常完成、异常或 Ctrl+C，均关闭全部舵机扭矩。
        try:
            arm.disconnect()
        except Exception as exc:
            print(f"关闭扭矩时出现异常：{exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
