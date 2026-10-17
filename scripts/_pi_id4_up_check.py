#!/usr/bin/env python3
"""只动 ID4：与上次短按的 +ID4 相反，往上抬一截，便于看方向。不动 ID2。"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from raise_and_wave_left_arm import LeftArmInterface
from test_analytic_ibvs import CAMERA_DEVICE, CAMERA_HEIGHT, CAMERA_WIDTH, LEFT_ARM_PORT
from vision_scene_analyzer import capture_jpeg

OUT = Path("/tmp/id4_up_check")
DELTA = float(os.environ.get("ACT_ID4_UP_CHECK_DEG", "-10"))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    arm.connect()
    try:
        q0 = arm.get_joint_positions().astype(float)
        g0 = arm.get_joint_goals().astype(float)
        print("q_before", [round(float(x), 2) for x in q0], flush=True)
        print("goal_before", [round(float(x), 2) for x in g0], flush=True)
        try:
            (OUT / "before.jpg").write_bytes(
                capture_jpeg(CAMERA_DEVICE, CAMERA_WIDTH, CAMERA_HEIGHT)
            )
        except Exception as exc:
            print("before capture", exc, flush=True)
        goal = g0.copy()
        goal[3] = float(np.clip(goal[3] + DELTA, *arm.joint_limits[3]))
        print(
            f"ID4 Goal {g0[3]:.2f} -> {goal[3]:.2f} (delta {DELTA:+.1f}°) "
            "ID2 Goal 不变",
            flush=True,
        )
        arm.set_joint_positions(goal)
        time.sleep(0.8)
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
    finally:
        try:
            arm.bus.disconnect(disable_torque=False)
            print("hold", flush=True)
        except Exception:
            arm.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
