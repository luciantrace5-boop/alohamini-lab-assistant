#!/usr/bin/env python3
from __future__ import annotations
import sys
import numpy as np
from test_analytic_ibvs import LEFT_ARM_PORT, LeftArmInterface
from raise_and_wave_left_arm import move_shoulder_lift_to, SHOULDER_LIFT

def main():
    port = sys.argv[1] if len(sys.argv) > 1 else LEFT_ARM_PORT
    arm = LeftArmInterface(port=port)
    print("将左臂 ID2（肩部抬升轴）移动到 90°，其他关节保持当前姿态。")
    input("确认桌面、右臂和线缆均不会干涉后按回车：")
    try:
        arm.connect()
        start = arm.get_joint_positions().astype(float)
        arm.lock_current_pose(start)
        lo, hi = arm.joint_limits[SHOULDER_LIFT]
        if not lo <= 90.0 <= hi:
            raise RuntimeError(f"90° 超出 ID2 硬件范围 {lo:.1f}°~{hi:.1f}°")
        print(f"ID2 当前 {start[SHOULDER_LIFT]:.1f}°，目标 90.0°。")
        if input("输入 MOVE 开始：").strip() != "MOVE":
            print("已取消。")
            return
        move_shoulder_lift_to(arm, start, 90.0)
        measured = arm.get_joint_positions().astype(float)
        print(f"ID2 实测 {measured[SHOULDER_LIFT]:.2f}°")
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C。")
    except Exception as exc:
        print(f"测试未完成：{exc}", file=sys.stderr)
    finally:
        try: arm.disconnect()
        except Exception as exc: print(f"断开时出现异常：{exc}", file=sys.stderr)

if __name__ == "__main__": main()
