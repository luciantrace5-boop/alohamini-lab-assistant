#!/usr/bin/env python3
"""用新采的多关节重力模型做小幅摆动验收：期望实测Δ vs 有/无补偿。"""
from __future__ import annotations

import glob
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from gravity_compensation import JointCompensator  # noqa: E402
from raise_and_wave_left_arm import LeftArmInterface  # noqa: E402
from test_analytic_ibvs import LEFT_ARM_PORT  # noqa: E402

SHORT = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "wrist_yaw",
    "gripper",
]
# 短档刚采的三个
JOINTS = {
    "elbow_flex": 2,
    "wrist_flex": 3,
    "shoulder_lift": 1,
}


def latest_model(joint: str) -> Path | None:
    pat = str(ROOT / "gravity_identification" / f"{joint}_compensation_model_auto_*.npz")
    files = sorted(glob.glob(pat))
    return Path(files[-1]) if files else None


def settle(arm, timeout=2.8, thr=0.12):
    t0 = time.time()
    prev = arm.get_joint_positions().astype(float)
    ok = 0
    while time.time() - t0 < timeout:
        time.sleep(0.1)
        cur = arm.get_joint_positions().astype(float)
        if float(np.max(np.abs(cur[:6] - prev[:6]))) <= thr:
            ok += 1
            if ok >= 4:
                return cur
        else:
            ok = 0
        prev = cur
    return prev


def step_raw(arm, j: int, goal_delta: float) -> tuple[float, float]:
    before = arm.get_joint_positions().astype(float)
    goal = arm.get_joint_goals().astype(float)
    lo, hi = arm.joint_limits[j]
    goal[j] = float(np.clip(goal[j] + goal_delta, lo, hi))
    arm.set_joint_positions(goal)
    after = settle(arm)
    return float(goal_delta), float(after[j] - before[j])


def step_comp(arm, comp: JointCompensator, j: int, desired_actual: float) -> dict:
    before = arm.get_joint_positions().astype(float)
    corr = comp.inverse_goal_delta(before, desired_actual)
    goal = arm.get_joint_goals().astype(float)
    lo, hi = arm.joint_limits[j]
    if corr.get("action"):
        gdel = float(corr["goal_delta_deg"])
    else:
        # 模型拒动时仍记一笔，便于看 reason
        return {
            "desired": desired_actual,
            "goal_delta": 0.0,
            "actual": 0.0,
            "action": False,
            "reason": corr.get("reason"),
            "pred": corr.get("predicted_actual_deg"),
        }
    goal[j] = float(np.clip(goal[j] + gdel, lo, hi))
    arm.set_joint_positions(goal)
    after = settle(arm)
    return {
        "desired": desired_actual,
        "goal_delta": gdel,
        "actual": float(after[j] - before[j]),
        "action": True,
        "reason": corr.get("reason"),
        "pred": corr.get("predicted_actual_deg"),
        "ctx": corr.get("context_distance"),
    }


def main() -> int:
    amp = abs(float(os.environ.get("PROBE_AMP_DEG", "2.0")))
    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    arm.connect()
    try:
        q0 = arm.get_joint_positions().astype(float)
        print(
            "start Present ID1-4="
            + "/".join(f"{q0[i]:.1f}" for i in range(4)),
            flush=True,
        )
        models = {}
        for name, idx in JOINTS.items():
            p = latest_model(name)
            if p is None:
                print(f"缺模型 {name}", flush=True)
                continue
            models[name] = (idx, JointCompensator(p), p)
            print(f"load {name}: {p.name}", flush=True)

        print(
            f"\n{'joint':14s} {'mode':6s} {'des/cmd':>8s} {'dAct':>7s} "
            f"{'err':>7s} {'ratio':>7s}  note",
            flush=True,
        )
        for name, (idx, comp, _) in models.items():
            # 先裸 Goal：±amp 当 GoalΔ
            for sign in (+1.0, -1.0):
                cmd, act = step_raw(arm, idx, sign * amp)
                err = act - sign * amp  # 若期望实测=Goal（无补偿假设）
                ratio = act / cmd if abs(cmd) > 1e-6 else float("nan")
                print(
                    f"{name:14s} {'raw':6s} {cmd:+8.2f} {act:+7.2f} "
                    f"{err:+7.2f} {ratio:+7.2f}  Goal=期望",
                    flush=True,
                )
            # 再补偿：期望实测 ±amp → Goal
            for sign in (+1.0, -1.0):
                des = sign * amp
                r = step_comp(arm, comp, idx, des)
                if not r["action"]:
                    print(
                        f"{name:14s} {'comp':6s} {des:+8.2f} {'—':>7s} "
                        f"{'—':>7s} {'—':>7s}  skip {r.get('reason')}",
                        flush=True,
                    )
                    continue
                err = r["actual"] - des
                ratio = r["actual"] / des if abs(des) > 1e-6 else float("nan")
                print(
                    f"{name:14s} {'comp':6s} {des:+8.2f} {r['actual']:+7.2f} "
                    f"{err:+7.2f} {ratio:+7.2f}  "
                    f"GoalΔ={r['goal_delta']:+.2f} pred={r.get('pred')}",
                    flush=True,
                )

        # 锁回附近
        arm.lock_current_pose(arm.get_joint_positions().astype(float))
        print("\nprobe done; torque hold", flush=True)
    finally:
        try:
            arm.bus.disconnect(disable_torque=False)
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
