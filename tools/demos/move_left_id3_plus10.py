#!/usr/bin/env python3
from __future__ import annotations
import sys, time
import numpy as np
from test_analytic_ibvs import JOINT_NAMES, LEFT_ARM_PORT, LeftArmInterface

def main():
    port = sys.argv[1] if len(sys.argv) > 1 else LEFT_ARM_PORT
    arm = LeftArmInterface(port=port)
    idx = JOINT_NAMES.index("arm_left_elbow_flex")
    print("将左臂 ID3（肘部）从当前位置向正方向移动 10°，其他关节保持不变。")
    input("确认肘部周围无障碍物后按回车：")
    try:
        arm.connect()
        start = arm.get_joint_positions().astype(float)
        arm.lock_current_pose(start)
        lo, hi = arm.joint_limits[idx]
        target = float(start[idx] - 10.0)
        if target > hi:
            raise RuntimeError(f"目标 {target:.1f}° 超出 ID3 硬件上限 {hi:.1f}°")
        print(f"ID3 当前 {start[idx]:.2f}°，目标 {target:.2f}°；硬件范围 {lo:.1f}°~{hi:.1f}°。")
        if input("输入 MOVE 开始：").strip() != "MOVE":
            print("已取消。")
            return
        goal = start.copy(); goal[idx] = target
        arm.set_joint_positions(goal)
        time.sleep(1.0)
        measured = arm.get_joint_positions().astype(float)
        print(f"ID3 实测 {measured[idx]:.2f}°，实际变化 {measured[idx]-start[idx]:+.2f}°")
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C。")
    except Exception as exc:
        print(f"测试未完成：{exc}", file=sys.stderr)
    finally:
        try: arm.disconnect()
        except Exception as exc: print(f"断开时出现异常：{exc}", file=sys.stderr)

if __name__ == "__main__": main()
