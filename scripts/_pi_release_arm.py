#!/usr/bin/env python3
"""断开左臂并关闭扭矩（松开）。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from raise_and_wave_left_arm import LeftArmInterface
from test_analytic_ibvs import LEFT_ARM_PORT


def main() -> int:
    port = os.environ.get("ALOHA_LEFT_ARM_PORT", LEFT_ARM_PORT)
    arm = LeftArmInterface(port=port)
    arm.connect()
    q = arm.get_joint_positions()
    print("q_before=", [round(float(x), 2) for x in q], flush=True)
    try:
        arm.disconnect()  # 默认关扭矩松开
    except Exception:
        try:
            arm.bus.disconnect(disable_torque=True)
        except Exception as exc:
            print("release_fail", exc, flush=True)
            return 1
    print("released torque_off port=", port, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
