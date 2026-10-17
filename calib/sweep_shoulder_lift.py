#!/usr/bin/env python3
"""安全确认后让左臂 ID2 在 -45° 与 +45° 之间低速往返一次。"""
from __future__ import annotations

import sys
import time
import numpy as np

from test_analytic_ibvs import JOINT_NAMES, LEFT_ARM_PORT, LeftArmInterface
from raise_and_wave_left_arm import move_shoulder_lift_to, SHOULDER_LIFT


def main() -> None:
    port = sys.argv[1] if len(sys.argv) > 1 else LEFT_ARM_PORT
    print("ID2 肩部抬升测试：实测角度 -45° → +45° → -45° → 初始角度")
    print("注意：-45°/+45° 超出当前人工教学安全包络，仅在确认桌面、右臂和线缆完全避让后运行。")
    input("扶稳左臂，确认周围无障碍物后按回车连接：")
    arm = LeftArmInterface(port=port)
    try:
        arm.connect()
        reference = arm.get_joint_positions().astype(float)
        arm.lock_current_pose(reference)
        lo, hi = arm.joint_limits[SHOULDER_LIFT]
        for target in (-45.0, 45.0, -45.0, float(reference[SHOULDER_LIFT])):
            if not lo <= target <= hi:
                raise RuntimeError(f"目标 {target:.1f}° 超出舵机硬件标定范围 {lo:.1f}°~{hi:.1f}°")
        print(f"ID2 当前 {reference[SHOULDER_LIFT]:.1f}°；硬件范围 {lo:.1f}°~{hi:.1f}°。")
        if input("最后确认净空后输入 SWEEP 开始：").strip() != "SWEEP":
            print("已取消，未执行运动。")
            return
        goal = reference.copy()
        for target in (-45.0, 45.0, -45.0, float(reference[SHOULDER_LIFT])):
            print(f"移动 ID2 至 {target:.1f}° ...")
            goal = move_shoulder_lift_to(arm, goal, target)
            time.sleep(0.5)
        print("ID2 往返测试完成。")
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，立即停止后续动作。")
    except Exception as exc:
        print(f"测试未完成：{exc}", file=sys.stderr)
    finally:
        try:
            arm.disconnect()
        except Exception as exc:
            print(f"关闭扭矩时出现异常：{exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
