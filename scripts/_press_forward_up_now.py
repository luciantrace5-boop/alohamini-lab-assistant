#!/usr/bin/env python3
"""从当前持扭矩姿态：Goal 基底闭爪，先再前顶贴实，再只往前短按。不动 ID2。"""
from __future__ import annotations

import json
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
from test_analytic_ibvs import (
    CAMERA_DEVICE,
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    JOINT_NAMES,
    LEFT_ARM_PORT,
)
from vision_scene_analyzer import capture_jpeg

OUT = Path("/tmp/press_from_here")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    distance_m = float(os.environ.get("ACT_NUDGE_M", "0.015"))
    seat_m = float(os.environ.get("ACT_SEAT_M", "0.010"))
    up_m = float(os.environ.get("ACT_PRESS_UP_M", "0"))
    max_current = int(os.environ.get("ACT_MAX_CURRENT", "320"))
    closed = float(AlohaMiniRobotModel.GRIPPER_CLOSED_DEG)

    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    arm.connect()
    report: dict = {"distance_m": distance_m, "seat_m": seat_m, "up_m": up_m}
    try:
        q0 = arm.get_joint_positions().astype(float)
        g0 = arm.get_joint_goals().astype(float)
        report["q_before"] = [round(float(x), 2) for x in q0]
        report["goal_before"] = [round(float(x), 2) for x in g0]
        print("q_before=", report["q_before"], flush=True)

        # 闭爪：只写夹爪 Goal，禁止 sync_write 全臂（会拖垮总线/误动 ID2）
        grip_name = "arm_left_gripper"
        grip_i = list(JOINT_NAMES).index(grip_name)
        before_g = float(arm.get_joint_position(grip_name))
        grip_goal = float(np.clip(closed, *arm.joint_limits[grip_i]))
        if abs(before_g - grip_goal) < 0.4:
            print(
                f"close_gripper 已闭合 {before_g:.1f}°≈{grip_goal:.1f}°，跳过写 Goal",
                flush=True,
            )
        else:
            print(
                f"close_gripper 仅写夹爪 {before_g:.1f} -> {grip_goal:.1f}",
                flush=True,
            )
            arm.set_joint_position(grip_name, grip_goal)
            time.sleep(0.65)
        after_g = float(arm.get_joint_position(grip_name))
        goal = arm.get_joint_goals().astype(float)
        report["gripper"] = {
            "before": before_g,
            "after": after_g,
            "target": closed,
        }

        try:
            (OUT / "before.jpg").write_bytes(
                capture_jpeg(CAMERA_DEVICE, CAMERA_WIDTH, CAMERA_HEIGHT)
            )
        except Exception as exc:
            print(f"before capture warn: {exc}", flush=True)

        # 到 10mm 或舵机顶住之后：先再前顶一截贴实，再短按。只走 ID3−/ID4+，不上抬，不动 ID2。
        scale_seat = seat_m / 0.005
        dq3_seat = -2.0 * scale_seat
        dq4_seat = 2.0 * scale_seat
        from visual_approach import id3_goal_delta

        present = arm.get_joint_positions().astype(float)
        dq3_seat_cmd = id3_goal_delta(present, dq3_seat)
        id2_before = float(goal[1])
        goal[2] = float(np.clip(float(present[2]) + dq3_seat_cmd, *arm.joint_limits[2]))
        goal[3] = float(np.clip(goal[3] + dq4_seat, *arm.joint_limits[3]))
        goal[1] = id2_before
        print(
            f"seat_forward 期望ID3={dq3_seat:+.2f} Goal={dq3_seat_cmd:+.2f} dq4={dq4_seat:+.2f} ID2不变 seat={seat_m:.3f}m",
            flush=True,
        )
        arm.set_joint_positions(goal)
        time.sleep(0.55)
        goal = arm.get_joint_goals().astype(float)
        goal[1] = id2_before

        scale_fwd = distance_m / 0.005
        scale_up = up_m / 0.005
        dq3 = -2.0 * scale_fwd
        dq4_fwd = 2.0 * scale_fwd
        dq4_up = -2.0 * scale_up
        dq4 = dq4_fwd + dq4_up
        before_cur = {
            n: int(arm.read_raw_register("Present_Current", n) or 0)
            for n in JOINT_NAMES[:4]
        }
        present = arm.get_joint_positions().astype(float)
        dq3_cmd = id3_goal_delta(present, dq3)
        id2_before = float(goal[1])
        goal[2] = float(np.clip(float(present[2]) + dq3_cmd, *arm.joint_limits[2]))
        goal[3] = float(np.clip(goal[3] + dq4, *arm.joint_limits[3]))
        print(
            f"nudge_forward 期望ID3={dq3:+.2f} Goal={dq3_cmd:+.2f} dq4={dq4:+.2f} "
            f"(fwd={dq4_fwd:+.2f}+up={dq4_up:+.2f}) ID2不变 "
            f"dist={distance_m:.3f}m up={up_m:.3f}m",
            flush=True,
        )
        arm.set_joint_positions(goal)
        time.sleep(0.55)
        after_cur = {
            n: int(arm.read_raw_register("Present_Current", n) or 0)
            for n in JOINT_NAMES[:4]
        }
        peak = max(abs(v) for v in after_cur.values()) if after_cur else 0
        aborted = None
        if peak >= max_current:
            mid = arm.get_joint_goals().astype(float)
            mid[2] -= 0.5 * dq3_cmd
            mid[3] -= 0.5 * dq4
            arm.set_joint_positions(mid)
            aborted = f"peak={peak}>={max_current}"
            print(f"ABORT soft retract: {aborted}", flush=True)

        q2 = arm.get_joint_positions().astype(float)
        g2 = arm.get_joint_goals().astype(float)
        report.update(
            {
                "dq_deg": {
                    "id2": 0.0,
                    "id3_seat": dq3_seat,
                    "id4_seat": dq4_seat,
                    "id3": dq3,
                    "id4": dq4,
                    "id4_fwd": dq4_fwd,
                    "id4_up": dq4_up,
                },
                "id2_goal_delta": float(g2[1] - id2_before),
                "id2_present_delta": float(q2[1] - q0[1]),
                "before_current": before_cur,
                "current": after_cur,
                "peak": peak,
                "aborted": aborted,
                "ok": aborted is None,
                "q_after": [round(float(x), 2) for x in q2],
                "goal_after": [round(float(x), 2) for x in g2],
            }
        )
        print(
            "q_after=",
            report["q_after"],
            f"ID2Δpresent={report['id2_present_delta']:+.2f}°",
            "peak=",
            peak,
            flush=True,
        )

        try:
            (OUT / "after.jpg").write_bytes(
                capture_jpeg(CAMERA_DEVICE, CAMERA_WIDTH, CAMERA_HEIGHT)
            )
        except Exception as exc:
            print(f"after capture warn: {exc}", flush=True)
    finally:
        try:
            arm.bus.disconnect(disable_torque=False)
            print("总线已断，扭矩保持。", flush=True)
        except Exception as exc:
            print(f"hold warn: {exc}", flush=True)

    (OUT / "press_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print(f"=== press_from_here done ok={report.get('ok')} ===", flush=True)
    return 0 if report.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
