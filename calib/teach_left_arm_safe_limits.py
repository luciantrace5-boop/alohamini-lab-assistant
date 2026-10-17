#!/usr/bin/env python3
"""实验性人工姿态记录工具。输出尚未完成验证，当前不作为任何运行时安全限制；全程只读，不使能扭矩、不发送目标角度。"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from test_analytic_ibvs import JOINT_NAMES, LEFT_ARM_PORT, MOTOR_IDS
from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus


CALIBRATION_PATH = Path.home() / ".cache/huggingface/lerobot/calibration/robots/alohamini/AlohaMiniRobot.json"


def connect_read_only(port: str) -> tuple[FeetechMotorsBus, list[tuple[float, float]]]:
    if not CALIBRATION_PATH.exists():
        raise RuntimeError(f"找不到校准文件：{CALIBRATION_PATH}")
    raw_calibration = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
    by_id = {
        int(value["id"]): value
        for name, value in raw_calibration.items()
        if name.startswith("arm_left_") and value.get("id") in MOTOR_IDS.values()
    }
    calibration = {
        name: MotorCalibration(
            id=by_id[motor_id]["id"],
            drive_mode=by_id[motor_id]["drive_mode"],
            homing_offset=by_id[motor_id]["homing_offset"],
            range_min=by_id[motor_id]["range_min"],
            range_max=by_id[motor_id]["range_max"],
        )
        for name, motor_id in MOTOR_IDS.items()
    }
    motors = {name: Motor(motor_id, "sts3215", MotorNormMode.DEGREES) for name, motor_id in MOTOR_IDS.items()}
    bus = FeetechMotorsBus(port=port, motors=motors, calibration=calibration)
    bus.connect()  # 握手和读取，不改变扭矩或目标位置。
    resolution = bus.model_resolution_table["sts3215"] - 1
    center = int(resolution / 2)
    limits = [
        ((calibration[name].range_min - center) * 360.0 / resolution,
         (calibration[name].range_max - center) * 360.0 / resolution)
        for name in JOINT_NAMES
    ]
    return bus, limits


def read_pose(bus: FeetechMotorsBus) -> tuple[list[float], list[int]]:
    resolution = bus.model_resolution_table["sts3215"] - 1
    center = int(resolution / 2)
    degrees = []
    torques = []
    for name in JOINT_NAMES:
        raw = int(bus.read("Present_Position", name, normalize=False))
        degrees.append(round((raw - center) * 360.0 / resolution, 2))
        torques.append(int(bus.read("Torque_Enable", name, normalize=False)))
    return degrees, torques


def main() -> int:
    parser = argparse.ArgumentParser(description="左臂安全姿态教学（只读）")
    parser.add_argument("--port", default=LEFT_ARM_PORT)
    parser.add_argument("--output", default="left_arm_safe_limits.json")
    args = parser.parse_args()

    print("本工具只读取舵机位置和扭矩状态，不会发送任何运动命令。")
    print("请在录制前确认机械臂已松开；每个姿态都应是人工确认不会碰撞的姿态。")
    bus = None
    try:
        bus, calibration_limits = connect_read_only(args.port)
        pose, torques = read_pose(bus)
        print("当前扭矩状态 ID1~7:", torques)
        if any(torques):
            raise RuntimeError("检测到至少一个舵机扭矩开启；为方便手动摆姿，请先关闭控制程序并松开机械臂。")

        poses: list[dict] = []
        while True:
            label = input("摆到一个安全姿态后输入名称（例如 home/far_left），输入 done 完成： ").strip()
            if label.lower() == "done":
                break
            if not label:
                print("名称不能为空。")
                continue
            pose, torques = read_pose(bus)
            if any(torques):
                raise RuntimeError("录制期间检测到扭矩开启，已停止，不写入文件。")
            print("记录角度(°):", ", ".join(f"{n}={v:.1f}" for n, v in zip(JOINT_NAMES, pose)))
            poses.append({"name": label, "joint_degrees": dict(zip(JOINT_NAMES, pose))})

        if len(poses) < 2:
            raise RuntimeError("至少需要记录两个安全姿态，才可生成范围。")
        matrix = np.array([[record["joint_degrees"][name] for name in JOINT_NAMES] for record in poses])
        taught_limits = {
            name: {"min_deg": round(float(matrix[:, i].min()), 2), "max_deg": round(float(matrix[:, i].max()), 2)}
            for i, name in enumerate(JOINT_NAMES)
        }
        payload = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "port": args.port,
            "joint_order": JOINT_NAMES,
            "calibration_hard_limits_deg": {
                name: {"min_deg": round(lo, 2), "max_deg": round(hi, 2)}
                for name, (lo, hi) in zip(JOINT_NAMES, calibration_limits)
            },
            "taught_joint_envelope_deg": taught_limits,
            "taught_safe_poses": poses,
            "warning": "逐关节最小/最大值仅是第一层限位；不同安全姿态的角度不能任意组合，自动规划仍须检查整姿态碰撞。",
        }
        Path(args.output).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已写入 {args.output}，共记录 {len(poses)} 个安全姿态。")
        return 0
    except Exception as exc:
        print(f"教学未完成：{exc}")
        return 1
    finally:
        if bus is not None:
            bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    raise SystemExit(main())
