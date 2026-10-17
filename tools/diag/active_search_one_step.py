#!/usr/bin/env python3
"""受限的左臂视觉搜索验证：两次识图，中间仅转动一次肩部水平关节。"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

from analyze_lab_scene import DEFAULT_MODEL, analyze, capture_frame
from test_analytic_ibvs import JOINT_NAMES, LEFT_ARM_PORT, LeftArmInterface


SHOULDER_PAN = JOINT_NAMES.index("arm_left_shoulder_pan")  # 物理 ID1
STEP_DEG = 3.0
INCREMENT_DEG = 1.0
INCREMENT_INTERVAL_S = 0.25


def scene_prompt(target: str, index: int) -> str:
    return (
        f"这是左臂摄像头的第 {index} 张实验室画面。请列出可辨认物体及其大致位置。"
        f"重点判断目标‘{target}’是否可见；请明确回答‘可见’、‘不可见’或‘无法确定’，"
        "并简述依据。不要猜测模糊物体。用简洁中文回答。"
    )


def inspect_scene(device: str, width: int, height: int, api_key: str, model: str, target: str, index: int) -> None:
    image = capture_frame(device, width, height)
    print(f"\n===== 第 {index} 次视觉识别 =====")
    last_error = None
    for attempt in range(1, 3):
        try:
            answer = analyze(image, api_key, model, scene_prompt(target, index))
            print(answer)
            return
        except Exception as exc:
            last_error = exc
            if attempt < 2:
                print("模型返回异常，正在重试第 2 次...")
                time.sleep(1.0)
    raise RuntimeError(f"第 {index} 次视觉识别失败: {last_error}")


def move_one_step(arm: LeftArmInterface, reference_q: np.ndarray, step_deg: float) -> None:
    current = float(reference_q[SHOULDER_PAN])
    lo, hi = arm.joint_limits[SHOULDER_PAN]
    target = float(np.clip(current + step_deg, lo, hi))
    if abs(target - current) < 0.2:
        raise RuntimeError("肩部水平关节已接近限位，取消本次扫描步长")

    print(f"\n肩部水平关节（ID1）: {current:.1f}° → {target:.1f}°")
    count = max(1, int(np.ceil(abs(target - current) / INCREMENT_DEG)))
    for value in np.linspace(current, target, count + 1)[1:]:
        goal = reference_q.copy()
        goal[SHOULDER_PAN] = value
        arm.set_joint_positions(goal)
        time.sleep(INCREMENT_INTERVAL_S)


def main() -> int:
    parser = argparse.ArgumentParser(description="左臂单步主动视觉搜索验证")
    parser.add_argument("--target", required=True, help="要寻找的物体，例如：电光效应实验仪")
    parser.add_argument("--device", default="/dev/video0")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--step-deg", type=float, default=STEP_DEG, help="ID1 单次扫描步长，默认 +3°")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()

    api_key = os.environ.get("SILICONFLOW_API_KEY")
    if not api_key:
        print("未找到 SILICONFLOW_API_KEY，请先执行 source ~/.bashrc", file=sys.stderr)
        return 2
    if abs(args.step_deg) > 10:
        print("为安全起见，--step-deg 不能超过 ±10°", file=sys.stderr)
        return 2

    print("本程序只执行一次肩部扫描步长，先后调用视觉模型两次；不会抓取、不会移动底盘。")
    print("运行前请停止 /dev/video0 的实时视频服务，确保机械臂周围无人和无障碍物。")
    inspect_scene(args.device, args.width, args.height, api_key, args.model, args.target, 1)

    if input("确认安全后输入 STEP，执行一次肩部扫描步长；其他输入取消： ").strip() != "STEP":
        print("已取消，未下发机械臂运动命令。")
        return 0

    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    try:
        arm.connect()
        reference_q = arm.get_joint_positions().astype(float)
        arm.lock_current_pose(reference_q)
        move_one_step(arm, reference_q, args.step_deg)
        time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，停止继续下发动作。")
        return 130
    finally:
        try:
            arm.disconnect()
        except Exception as exc:
            print(f"关闭左臂扭矩时出现异常：{exc}", file=sys.stderr)

    # 机械臂断开后再打开摄像头，避免视觉和运动控制长期同时占用资源。
    inspect_scene(args.device, args.width, args.height, api_key, args.model, args.target, 2)
    print("\n单步验证完成。机械臂已松开，停留在本次扫描后的姿态。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
