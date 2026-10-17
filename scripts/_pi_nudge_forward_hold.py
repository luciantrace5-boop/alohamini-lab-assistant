#!/usr/bin/env python3
"""短推前伸并扭矩保持。默认再往前 25mm（ID3−/ID4+）。"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from raise_and_wave_left_arm import LeftArmInterface  # noqa: E402
from test_analytic_ibvs import LEFT_ARM_PORT  # noqa: E402


def main() -> int:
    dist_m = abs(float(os.environ.get("ACT_NUDGE_M", "0.025")))
    scale = dist_m / 0.005
    dq3 = -2.0 * scale
    dq4 = 2.0 * scale
    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    arm.connect()
    try:
        before = arm.get_joint_positions().astype(float)
        goal = arm.get_joint_goals().astype(float)
        from visual_approach import id3_goal_delta

        dq3_cmd = id3_goal_delta(before, dq3)
        print(
            "before Present ID1-4="
            + "/".join(f"{float(before[i]):.1f}" for i in range(4))
            + f" Goal3/4={goal[2]:.1f}/{goal[3]:.1f}",
            flush=True,
        )
        goal[2] = float(np.clip(float(before[2]) + dq3_cmd, *arm.joint_limits[2]))
        goal[3] = float(np.clip(goal[3] + dq4, *arm.joint_limits[3]))
        print(
            f"nudge_forward {dist_m*1000:.0f}mm 期望ID3={dq3:+.1f}° Goal={dq3_cmd:+.1f}° dq4={dq4:+.1f}° "
            f"-> Goal3/4={goal[2]:.1f}/{goal[3]:.1f}",
            flush=True,
        )
        arm.set_joint_positions(goal)
        time.sleep(0.9)
        after = arm.get_joint_positions().astype(float)
        print(
            "after Present ID1-4="
            + "/".join(f"{float(after[i]):.1f}" for i in range(4))
            + f" d3/d4={after[2]-before[2]:+.2f}/{after[3]-before[3]:+.2f}",
            flush=True,
        )
        arm.lock_current_pose(after)
    finally:
        try:
            arm.bus.disconnect(disable_torque=False)
            print("总线已断，扭矩保持。", flush=True)
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
