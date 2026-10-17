#!/usr/bin/env python3
from __future__ import annotations
import sys, time
import numpy as np
from test_analytic_ibvs import JOINT_NAMES, LEFT_ARM_PORT, LeftArmInterface

def main():
    port = sys.argv[1] if len(sys.argv) > 1 else LEFT_ARM_PORT
    arm = LeftArmInterface(port=port)
    print("将左臂 ID1（肩部水平轴）移动到 0°，其他关节保持当前姿态。")
    input("确认左臂周围无障碍物后按回车：")
    try:
        arm.connect()
        start = arm.get_joint_positions().astype(float)
        arm.lock_current_pose(start)
        lo, hi = arm.joint_limits[0]
        if not lo <= 0.0 <= hi:
            raise RuntimeError(f"0° 超出 ID1 硬件范围 {lo:.1f}°~{hi:.1f}°")
        print(f"ID1 当前 {start[0]:.1f}°，目标 0.0°。")
        if input("输入 MOVE 开始：").strip() != "MOVE":
            print("已取消。")
            return
        goal = start.copy(); goal[0] = 0.0
        arm.set_joint_positions(goal)
        time.sleep(1.0)
        measured = arm.get_joint_positions().astype(float)
        print(f"ID1 实测 {measured[0]:.2f}°，误差 {measured[0]:+.2f}°")
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C。")
    finally:
        try: arm.disconnect()
        except Exception as exc: print(f"断开时出现异常：{exc}", file=sys.stderr)

if __name__ == "__main__": main()
