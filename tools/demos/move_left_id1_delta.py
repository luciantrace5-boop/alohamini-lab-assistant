#!/usr/bin/env python3
"""左臂 ID1（肩部水平轴）相对当前位置转动指定角度，默认 +20°。

约定（与 robot_model 一致）：角度增大时手臂向右。
用法：
  PYTHONPATH=src python move_left_id1_delta.py          # +20°
  PYTHONPATH=src python move_left_id1_delta.py -- -20    # 向左 20°
  PYTHONPATH=src python move_left_id1_delta.py /dev/ttyACM0 15
"""

from __future__ import annotations

import sys
import time

import numpy as np

from test_analytic_ibvs import LEFT_ARM_PORT, LeftArmInterface


def parse_args(argv: list[str]) -> tuple[str, float]:
    args = [a for a in argv[1:] if a != "--"]
    port = LEFT_ARM_PORT
    delta = 20.0
    if not args:
        return port, delta
    if args[0].startswith("/dev/") or args[0].startswith("COM"):
        port = args[0]
        if len(args) > 1:
            delta = float(args[1])
    else:
        delta = float(args[0])
        if len(args) > 1:
            port = args[1]
    return port, delta


def main() -> None:
    port, delta = parse_args(sys.argv)
    arm = LeftArmInterface(port=port)
    print(f"将左臂 ID1（肩部水平轴）相对当前位置转动 {delta:+.1f}°，其他关节保持不变。")
    print("约定：正角度向右，负角度向左。")
    input("确认左臂周围无障碍物后按回车：")
    try:
        arm.connect()
        start = arm.get_joint_positions().astype(float)
        arm.lock_current_pose(start)
        lo, hi = arm.joint_limits[0]
        target = float(start[0] + delta)
        if not lo <= target <= hi:
            raise RuntimeError(
                f"目标 {target:.1f}° 超出 ID1 硬件范围 {lo:.1f}°~{hi:.1f}°"
            )
        print(f"ID1 当前 {start[0]:.2f}°，目标 {target:.2f}°；硬件范围 {lo:.1f}°~{hi:.1f}°。")
        if input("输入 MOVE 开始：").strip() != "MOVE":
            print("已取消。")
            return
        goal = start.copy()
        goal[0] = target
        arm.set_joint_positions(goal)
        time.sleep(1.0)
        measured = arm.get_joint_positions().astype(float)
        print(
            f"ID1 实测 {measured[0]:.2f}°，实际变化 {measured[0] - start[0]:+.2f}°"
        )
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C。")
    except Exception as exc:
        print(f"测试未完成：{exc}", file=sys.stderr)
    finally:
        try:
            arm.disconnect()
        except Exception as exc:
            print(f"断开时出现异常：{exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
