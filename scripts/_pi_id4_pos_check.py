#!/usr/bin/env python3
"""实机只把 ID4 往正方向走一截，并打印模型对爪尖高度和画面的预测。不动 ID2。"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from lerobot.cerebellum.robot_model import AlohaMiniRobotModel
from raise_and_wave_left_arm import LeftArmInterface
from target_range import wrist_camera_pose
from test_analytic_ibvs import CAMERA_DEVICE, CAMERA_HEIGHT, CAMERA_WIDTH, LEFT_ARM_PORT
from vision_scene_analyzer import capture_jpeg
from visual_approach import load_wrist_calibration, project_locked_target_uv

OUT = Path("/tmp/id4_pos_check")
DELTA = float(os.environ.get("ACT_ID4_POS_CHECK_DEG", "8"))


def _predict(q_deg: np.ndarray, delta_deg: float) -> None:
    robot = AlohaMiniRobotModel()
    K, _ = load_wrist_calibration()
    q1 = np.asarray(q_deg, dtype=float).copy()
    q1[3] += delta_deg
    tip0, _ = robot.press_tip_pose(np.radians(q_deg))
    tip1, _ = robot.press_tip_pose(np.radians(q1))
    _, origin0, axis0 = wrist_camera_pose(q_deg)
    point = origin0 + 0.15 * axis0
    uv0 = project_locked_target_uv(q_deg, point, K)
    uv1 = project_locked_target_uv(q1, point, K)
    duv = None if uv0 is None or uv1 is None else np.round(uv1 - uv0, 1)
    print(
        f"model ID4{delta_deg:+.1f}: tip_z_mm={(tip1[2] - tip0[2]) * 1000:+.1f} "
        f"scene_duv={duv} (v>0 表示该点在画面里下移)",
        flush=True,
    )


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    arm.connect()
    try:
        q0 = arm.get_joint_positions().astype(float)
        g0 = arm.get_joint_goals().astype(float)
        print("q_before", [round(float(x), 2) for x in q0], flush=True)
        _predict(q0, DELTA)
        try:
            (OUT / "before.jpg").write_bytes(
                capture_jpeg(CAMERA_DEVICE, CAMERA_WIDTH, CAMERA_HEIGHT)
            )
        except Exception as exc:
            print("before capture", exc, flush=True)
        goal = g0.copy()
        goal[3] = float(np.clip(g0[3] + DELTA, *arm.joint_limits[3]))
        print(
            f"ID4 Goal {g0[3]:.2f} -> {goal[3]:.2f} (delta {DELTA:+.1f}°) ID2不变",
            flush=True,
        )
        arm.set_joint_positions(goal)
        time.sleep(0.9)
        q1 = arm.get_joint_positions().astype(float)
        print(
            "q_after",
            [round(float(x), 2) for x in q1],
            f"ID4Δpresent={q1[3] - q0[3]:+.2f}° ID2Δpresent={q1[1] - q0[1]:+.2f}°",
            flush=True,
        )
        try:
            (OUT / "after.jpg").write_bytes(
                capture_jpeg(CAMERA_DEVICE, CAMERA_WIDTH, CAMERA_HEIGHT)
            )
        except Exception as exc:
            print("after capture", exc, flush=True)
        arm.set_joint_positions(g0)
        time.sleep(0.6)
        print("ID4 Goal 已回到", round(float(g0[3]), 2), flush=True)
    finally:
        try:
            arm.bus.disconnect(disable_torque=False)
        except Exception:
            arm.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
