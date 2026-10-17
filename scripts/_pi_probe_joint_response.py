#!/usr/bin/env python3
"""各关节小步 Goal 探响应：看 GoalΔ→PresentΔ，判断是否需要重力/回差标定。

在现姿态原地测，默认 ±1.5°；不调用补偿模型（测的是裸响应）。
"""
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
from test_analytic_ibvs import JOINT_NAMES, LEFT_ARM_PORT  # noqa: E402

SHORT = [
    "ID1_pan",
    "ID2_lift",
    "ID3_elbow",
    "ID4_wrist",
    "ID5_roll",
    "ID6_yaw",
    "ID7_grip",
]


def settle(arm, timeout=2.5, thr=0.15):
    t0 = time.time()
    prev = arm.get_joint_positions().astype(float)
    stable = 0
    while time.time() - t0 < timeout:
        time.sleep(0.1)
        cur = arm.get_joint_positions().astype(float)
        if float(np.max(np.abs(cur[:6] - prev[:6]))) <= thr:
            stable += 1
            if stable >= 4:
                return cur
        else:
            stable = 0
        prev = cur
    return prev


def main() -> int:
    step = abs(float(os.environ.get("PROBE_STEP_DEG", "1.5")))
    joints = os.environ.get("PROBE_JOINTS", "0,1,2,3,4,5")
    indices = [int(x) for x in joints.split(",") if x.strip() != ""]
    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    arm.connect()
    try:
        q0 = arm.get_joint_positions().astype(float)
        g0 = arm.get_joint_goals().astype(float)
        print(
            "probe start Present="
            + "/".join(f"{q0[i]:.1f}" for i in range(7))
            + "  Goal="
            + "/".join(f"{g0[i]:.1f}" for i in range(7)),
            flush=True,
        )
        print(
            f"{'joint':12s} {'sign':>4s} {'dGoal':>7s} {'dAct':>7s} "
            f"{'ratio':>7s} {'lag':>7s}  note",
            flush=True,
        )
        rows = []
        for j in indices:
            lo, hi = arm.joint_limits[j]
            for sign in (+1, -1):
                before = arm.get_joint_positions().astype(float)
                goal = arm.get_joint_goals().astype(float)
                target = float(np.clip(goal[j] + sign * step, lo, hi))
                d_cmd = target - float(goal[j])
                if abs(d_cmd) < 0.2:
                    print(f"{SHORT[j]:12s} {sign:+4d}  skip (limit)", flush=True)
                    continue
                goal[j] = target
                arm.set_joint_positions(goal)
                after = settle(arm)
                d_act = float(after[j] - before[j])
                ratio = d_act / d_cmd if abs(d_cmd) > 1e-6 else float("nan")
                lag = d_cmd - d_act
                note = ""
                if abs(d_act) < 0.25:
                    note = "DEAD/弱响应→建议标"
                elif abs(ratio) < 0.55:
                    note = "明显欠行程→建议标"
                elif abs(ratio) < 0.85:
                    note = "轻度欠行程"
                elif abs(ratio - 1.0) <= 0.15 and abs(lag) < 0.4:
                    note = "跟得住"
                else:
                    note = "有偏差"
                line = (
                    f"{SHORT[j]:12s} {sign:+4d} {d_cmd:+7.2f} {d_act:+7.2f} "
                    f"{ratio:+7.2f} {lag:+7.2f}  {note}"
                )
                print(line, flush=True)
                rows.append((j, sign, d_cmd, d_act, ratio, note))
            # 回到该关节探测前 Goal（整臂 Goal 基底）
            restore = arm.get_joint_goals().astype(float)
            restore[j] = float(g0[j])
            arm.set_joint_positions(restore)
            settle(arm)

        print("\n=== 汇总（按关节取 |ratio| 较差侧）===", flush=True)
        need = []
        for j in indices:
            js = [r for r in rows if r[0] == j]
            if not js:
                continue
            worst = min(js, key=lambda r: abs(r[4]) if np.isfinite(r[4]) else 0.0)
            flag = "需要标定" if (
                abs(worst[3]) < 0.25 or (np.isfinite(worst[4]) and abs(worst[4]) < 0.7)
            ) else "可暂缓"
            print(
                f"  {SHORT[j]:12s} worst_ratio={worst[4]:+.2f} "
                f"dAct={worst[3]:+.2f}° → {flag}",
                flush=True,
            )
            if flag == "需要标定":
                need.append(SHORT[j])
        print(
            "建议优先标定: " + (", ".join(need) if need else "本姿态下都还行"),
            flush=True,
        )
        arm.lock_current_pose(arm.get_joint_positions().astype(float))
    finally:
        try:
            arm.bus.disconnect(disable_torque=False)
            print("总线已断，扭矩保持。", flush=True)
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
