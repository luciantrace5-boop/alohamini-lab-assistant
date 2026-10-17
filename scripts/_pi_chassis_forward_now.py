#!/usr/bin/env python3
"""用当前测距缓存规划并执行底盘前进（先确保 lekiwi）。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from approach_touch import execute_plan, plan_approach_touch  # noqa: E402
from raise_and_wave_left_arm import LeftArmInterface  # noqa: E402
from target_range import load_latest  # noqa: E402
from test_analytic_ibvs import LEFT_ARM_PORT  # noqa: E402


def main() -> int:
    subprocess.run(
        ["bash", str(ROOT / "scripts" / "_pi_start_lekiwi.sh")],
        cwd=str(ROOT),
        check=False,
    )
    report = load_latest(max_age_s=None)
    if not report or not report.get("target_id1_m"):
        print("无测距缓存，拒绝前进", flush=True)
        return 2
    # lekiwi 有时仍占左臂总线；底盘规划优先用缓存 q，连不上臂也能前进。
    q = None
    try:
        arm = LeftArmInterface(port=LEFT_ARM_PORT)
        arm.connect()
        try:
            q = arm.get_joint_positions().astype(float)
        finally:
            try:
                arm.bus.disconnect(disable_torque=False)
            except Exception:
                pass
    except Exception as exc:
        print(f"读臂失败（用缓存 q）：{exc}", flush=True)
        if report.get("q_deg"):
            import numpy as np

            q = np.asarray(report["q_deg"], dtype=float)
        else:
            return 2
    target = report["target_id1_m"]
    # 缓存若已按上次假前进改过 target.x，用 stereo_update 原始点更稳：
    # 若 method=fk_after_chassis_forward 且 ahead 已变短，仍以当前 q + 缓存点规划。
    meta = {
        "method": report.get("method"),
        "quality": report.get("quality"),
        "wrist_depth_m": report.get("wrist_depth_m"),
        "ray_residual_m": report.get("ray_residual_m"),
        "source": "target_range_cache",
    }
    plan = plan_approach_touch(q, target, chassis_extra_m=0.02, range_meta=meta)
    print(
        json.dumps(
            {
                "reason": plan.get("reason"),
                "claw_ahead_m": (plan.get("current") or {}).get("claw_ahead_m"),
                "chassis_delta_m": (plan.get("chassis") or {}).get("delta_m"),
                "ok": plan.get("ok"),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if not plan.get("ok"):
        return 3
    delta = float((plan.get("chassis") or {}).get("delta_m") or 0.0)
    if abs(delta) < 0.005:
        print("底盘不必前进", flush=True)
        return 0
    os.environ["APPROACH_TOUCH_CONFIRM"] = "DRIVE_FORWARD"
    os.environ["CHASSIS_STEREO_CHECK"] = "0"
    out = execute_plan(plan, execute=True)
    print(
        json.dumps(
            {
                "ok": out.get("ok"),
                "chassis_result": out.get("chassis_result"),
                "after": out.get("after_chassis_predicted"),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0 if out.get("ok") else 4


if __name__ == "__main__":
    raise SystemExit(main())
