#!/usr/bin/env python3
"""ID2 停在当前极限附近，只标定 ID3 在不同角度下的重力阻力。

每个锚点对 Goal 增量 ±1、±1.5、±2、±3° 记录实测位移。
ID2 的 Goal 不改，避免抹掉持重偏置。结束时扭矩保持。
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from test_analytic_ibvs import JOINT_NAMES, LEFT_ARM_PORT, LeftArmInterface

ROOT = Path(__file__).resolve().parents[1]
SHORT = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "wrist_yaw",
    "gripper",
]
DELTAS = (1.0, 1.5, 2.0, 3.0)
ANCHORS = (-25.0, -35.0, -45.0, -55.0)


def _bus(arm, action, what: str):
    last: BaseException | None = None
    for attempt in range(1, 6):
        try:
            return action()
        except Exception as exc:
            last = exc
            text = str(exc)
            transient = any(
                token in text
                for token in ("Input/output error", "[Errno 5]", "no status packet", "Failed to read")
            )
            if not transient:
                raise
            print(f"   总线异常（{what}）重试 {attempt}/5: {exc}", flush=True)
            time.sleep(0.2 * attempt)
            if "Input/output error" in text or "[Errno 5]" in text:
                try:
                    arm.bus.disconnect(disable_torque=False)
                except Exception:
                    pass
                time.sleep(0.4)
                arm.connect()
    raise RuntimeError(f"总线连续失败（{what}）：{last}") from last


def _read(arm) -> np.ndarray:
    return _bus(arm, lambda: arm.get_joint_positions().astype(float), "读位置")


def _command_id3(arm, target_deg: float, settle_s: float) -> tuple[np.ndarray, np.ndarray]:
    """只改 ID3。ID2 保持当前 Goal。其余关节按实测握住。"""
    limits = arm.joint_limits
    lo, hi = float(limits[2][0]) + 2.0, float(limits[2][1]) - 2.0
    present = _read(arm)
    goals = _bus(arm, lambda: arm.get_joint_goals().astype(float), "读Goal")
    cmd = goals.copy()
    cmd[1] = float(goals[1])
    for index in (0, 3, 4, 5, 6):
        cmd[index] = float(present[index])
    cmd[2] = float(np.clip(target_deg, lo, hi))

    def _write() -> None:
        arm.set_joint_positions(cmd)

    _bus(arm, _write, "写ID3")
    time.sleep(settle_s)
    return present, _read(arm)


def _go_id3(arm, target: float, *, tol: float, tries: int, settle_s: float) -> np.ndarray:
    q = _read(arm)
    for n in range(1, tries + 1):
        err = float(target - q[2])
        if abs(err) <= tol:
            print(f"   到位 ID3={q[2]:.2f}°（目标 {target:.1f}°）", flush=True)
            return q
        step = float(np.clip(err * 2.2, -4.0, 4.0))
        if abs(step) < 1.6:
            step = float(np.sign(err) * 2.0)
        before, q = _command_id3(arm, float(q[2]) + step, settle_s)
        print(
            f"   走到锚点 {n}/{tries}: 命令 {step:+.2f}° "
            f"实测 {q[2] - before[2]:+.2f}° → ID3={q[2]:.2f}°",
            flush=True,
        )
    print(f"   锚点未完全到位，停在 ID3={q[2]:.2f}°（目标 {target:.1f}°）", flush=True)
    return q


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--settle", type=float, default=0.85)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--deltas", default="1,1.5,2,3")
    parser.add_argument("--signs", default="-1,1", help="1=ID3增大(小臂下)，-1=ID3减小(前伸)")
    parser.add_argument("--append", action="store_true")
    args = parser.parse_args()
    if not args.yes:
        print("需要 --yes。确认前方已清空。", flush=True)
        return 2

    out = args.output or (
        ROOT / "gravity_identification" / "elbow_flex_id2limit_probe.csv"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    arm = LeftArmInterface(LEFT_ARM_PORT)
    arm.connect()
    rows: list[dict] = []
    try:
        q0 = _read(arm)
        g0 = arm.get_joint_goals().astype(float)
        print(
            f"起点 ID1–4={q0[0]:.2f}/{q0[1]:.2f}/{q0[2]:.2f}/{q0[3]:.2f}° "
            f"ID2 Goal={g0[1]:.2f}°（标定中不改 ID2）",
            flush=True,
        )
        id2_ref = float(q0[1])
        fieldnames = (
            ["pose_index", "joint", "baseline_offset_deg", "command_delta_goal_deg", "actual_delta_deg"]
            + [f"initial_actual_{name}_deg" for name in SHORT]
        )
        deltas = tuple(float(x) for x in args.deltas.split(",") if x.strip())
        signs = tuple(float(x) for x in args.signs.split(",") if x.strip())
        write_header = not (args.append and out.exists() and out.stat().st_size > 0)
        with out.open("a" if args.append else "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            for pose_index, anchor in enumerate(ANCHORS):
                print(f"锚点 {pose_index}: ID3 → {anchor:.1f}°", flush=True)
                q_anchor = _go_id3(arm, anchor, tol=1.2, tries=10, settle_s=args.settle)
                if abs(float(q_anchor[1]) - id2_ref) > 5.0:
                    print("ID2 实测偏离起点超过 5°，停止标定。", flush=True)
                    return 3
                for sign in signs:
                    for mag in deltas:
                        q_anchor = _go_id3(
                            arm, anchor, tol=1.2, tries=6, settle_s=args.settle
                        )
                        delta = sign * mag
                        before, after = _command_id3(arm, float(q_anchor[2]) + delta, args.settle)
                        actual = float(after[2] - before[2])
                        row = {
                            "pose_index": pose_index,
                            "joint": "elbow_flex",
                            "baseline_offset_deg": 0.0,
                            "command_delta_goal_deg": round(delta, 3),
                            "actual_delta_deg": round(actual, 3),
                        }
                        for name, value in zip(SHORT, before):
                            row[f"initial_actual_{name}_deg"] = round(float(value), 3)
                        writer.writerow(row)
                        handle.flush()
                        rows.append(row)
                        print(
                            f"   ID3={before[2]:.2f}° 命令 {delta:+.2f}° 实测 {actual:+.2f}°",
                            flush=True,
                        )
        print(f"样本 {len(rows)} 行 → {out}", flush=True)
        return 0
    finally:
        try:
            arm.bus.disconnect(disable_torque=False)
        except Exception:
            pass
        print("标定结束，扭矩保持。", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
