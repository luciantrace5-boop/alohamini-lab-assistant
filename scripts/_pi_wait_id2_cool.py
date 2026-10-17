#!/usr/bin/env python3
"""等待 ID2 温度降到安全线以下再动臂。"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from test_analytic_ibvs import LEFT_ARM_PORT, LeftArmInterface, JOINT_NAMES  # noqa: E402

LIMIT = float(os.environ.get("ID2_COOL_BELOW_C", "58"))
TIMEOUT_S = float(os.environ.get("ID2_COOL_TIMEOUT_S", "180"))


def main() -> int:
    port = os.environ.get("ALOHA_LEFT_ARM_PORT", LEFT_ARM_PORT)
    arm = LeftArmInterface(port)
    arm.connect()
    try:
        t0 = time.time()
        while True:
            temp = float(arm.read_raw_register("Present_Temperature", JOINT_NAMES[1]))
            print(f"ID2_temp={temp:.0f}C limit={LIMIT:.0f}C", flush=True)
            if temp < LIMIT:
                return 0
            if time.time() - t0 > TIMEOUT_S:
                print(f"COOL_TIMEOUT still={temp:.0f}C", flush=True)
                return 2
            time.sleep(5.0)
    finally:
        try:
            arm.bus.disconnect(disable_torque=False)
        except Exception:
            try:
                arm.disconnect()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
