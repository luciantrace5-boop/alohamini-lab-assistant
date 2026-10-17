#!/usr/bin/env python3
"""按开关分阶段执行，便于定位多出来的动作在哪一步。

用法（主机上）：
  PYTHONPATH=.:src .venv/bin/python scripts/run_press_one_stage.py close_gripper
  PYTHONPATH=.:src .venv/bin/python scripts/run_press_one_stage.py approach
  PYTHONPATH=.:src .venv/bin/python scripts/run_press_one_stage.py nudge_forward
  PYTHONPATH=.:src .venv/bin/python scripts/run_press_one_stage.py retract
  PYTHONPATH=.:src .venv/bin/python scripts/run_press_one_stage.py release

默认目标：光纤光源开关。顺序：先闭合再靠近。阶段之间保持扭矩（除 release）。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

STAGES = ("close_gripper", "approach", "approach_tip", "nudge_forward", "retract", "release")


def _pkill_lekiwi() -> None:
    subprocess.run(
        ["pkill", "-f", "[l]erobot.robots.alohamini.lekiwi_host"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _arm():
    from raise_and_wave_left_arm import LeftArmInterface
    from test_analytic_ibvs import LEFT_ARM_PORT

    _pkill_lekiwi()
    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    arm.connect()
    return arm


def _hold_disconnect(arm) -> None:
    """断开总线但不关扭矩，便于下一阶段再连。"""
    try:
        if arm.bus is not None:
            arm.bus.disconnect(disable_torque=False)
            arm.torque_locked = True
            print("总线已断，扭矩保持。", flush=True)
    except Exception as exc:
        print(f"hold_disconnect 警告：{exc}", flush=True)


def stage_approach(target: str, *, tip_resume: bool = False) -> dict:
    max_steps = int(os.environ.get("ACT_APPROACH_MAX_STEPS", "28"))
    min_step = float(os.environ.get("ACT_APPROACH_MIN_STEP_DEG", "1.5"))
    if tip_resume:
        os.environ["ACT_FORCE_TIP_PHASE"] = "1"
        os.environ["ACT_PAUSE_ON_TIP_PHASE"] = "0"
        label = "approach_tip（爪尖相续跑）"
    else:
        os.environ["ACT_FORCE_TIP_PHASE"] = "0"
        os.environ["ACT_PAUSE_ON_TIP_PHASE"] = "1"
        label = "approach（光轴相；切入爪尖相即暂停）"
    cmd = [
        sys.executable,
        str(ROOT / "lift_camera_to_left_view.py"),
        target,
        "--execute",
        "--auto-confirm",
        "--stage",
        "approach",
        "--observe-mode",
        os.environ.get("ACT_OBSERVE_MODE", "project"),
        "--claw-clearance-m",
        "0.0050",
        "--approach-max-steps",
        str(max_steps),
        "--min-step-deg",
        f"{min_step:.3f}",
        "--return-holding",
    ]
    # 可跳过腕部再调视觉 API；爪尖相续跑禁止用陈旧框（会把 uv 假重置到 tip_u，ID1 不再拧）
    bbox = (os.environ.get("ACT_INITIAL_BBOX") or "").strip()
    if bbox and not tip_resume:
        cmd.extend(["--initial-bbox", bbox])
    elif bbox and tip_resume:
        print(
            f"忽略 ACT_INITIAL_BBOX={bbox}（approach_tip 必须现场重检，避免水平误差被抹成 0）",
            flush=True,
        )
    print(f"STAGE {label}", flush=True)
    print("CMD:", " ".join(cmd), flush=True)
    completed = subprocess.run(cmd, cwd=str(ROOT), check=False)
    return {
        "stage": "approach_tip" if tip_resume else "approach",
        "ok": completed.returncode == 0,
        "returncode": completed.returncode,
        "tip_resume": tip_resume,
    }


def stage_close_gripper() -> dict:
    from lerobot.cerebellum.robot_model import AlohaMiniRobotModel
    from test_analytic_ibvs import JOINT_NAMES

    target_deg = float(AlohaMiniRobotModel.GRIPPER_CLOSED_DEG)
    arm = _arm()
    try:
        grip_name = "arm_left_gripper"
        grip_i = list(JOINT_NAMES).index(grip_name)
        before = float(arm.get_joint_position(grip_name))
        goal_deg = float(np.clip(target_deg, *arm.joint_limits[grip_i]))
        if abs(before - goal_deg) < 0.4:
            print(
                f"STAGE close_gripper：已闭合 {before:.1f}°≈{goal_deg:.1f}°，跳过写 Goal",
                flush=True,
            )
            return {
                "stage": "close_gripper",
                "ok": True,
                "before_deg": before,
                "after_deg": before,
                "target_deg": target_deg,
                "skipped": True,
            }
        print(
            f"STAGE close_gripper：仅写夹爪 {before:.1f}° → {goal_deg:.1f}° "
            f"(标定 {target_deg:.1f}°，不 sync 全臂)",
            flush=True,
        )
        arm.set_joint_position(grip_name, goal_deg)
        time.sleep(0.55)
        after = float(arm.get_joint_position(grip_name))
        return {
            "stage": "close_gripper",
            "ok": True,
            "before_deg": before,
            "after_deg": after,
            "target_deg": target_deg,
            "skipped": False,
        }
    finally:
        _hold_disconnect(arm)


def stage_nudge_forward() -> dict:
    from test_analytic_ibvs import JOINT_NAMES

    distance_m = float(os.environ.get("ACT_NUDGE_M", "0.012"))
    up_m = float(os.environ.get("ACT_PRESS_UP_M", "0.025"))
    max_current = int(os.environ.get("ACT_MAX_CURRENT", "320"))
    arm = _arm()
    try:
        # 前推 ID3−/ID4+；上抬只加 ID4−，不动 ID2
        scale_fwd = distance_m / 0.005
        scale_up = up_m / 0.005 if up_m > 1e-6 else 0.0
        dq3 = -2.0 * scale_fwd
        dq4_fwd = 2.0 * scale_fwd
        dq4_up = -2.0 * scale_up
        dq4 = dq4_fwd + dq4_up
        before = {
            n: int(arm.read_raw_register("Present_Current", n) or 0) for n in JOINT_NAMES[:4]
        }
        q0 = arm.get_joint_positions().astype(float)
        from visual_approach import id3_goal_delta

        dq3_cmd = id3_goal_delta(q0, dq3)
        command = arm.get_joint_goals().astype(float)
        id2_goal = float(command[1])
        command[2] = float(np.clip(float(q0[2]) + dq3_cmd, *arm.joint_limits[2]))
        command[3] = float(np.clip(command[3] + dq4, *arm.joint_limits[3]))
        print(
            f"STAGE nudge_forward：期望ID3={dq3:+.2f}° Goal={dq3_cmd:+.2f}° dq4={dq4:+.2f}° "
            f"(fwd={dq4_fwd:+.2f}+up={dq4_up:+.2f}) ID2不变 "
            f"dist={distance_m:.3f}m up={up_m:.3f}m",
            flush=True,
        )
        arm.set_joint_positions(command)
        time.sleep(0.45)
        after = {
            n: int(arm.read_raw_register("Present_Current", n) or 0) for n in JOINT_NAMES[:4]
        }
        peak = max(abs(v) for v in after.values()) if after else 0
        aborted = None
        if peak >= max_current:
            aborted = f"peak={peak}>={max_current}"
        q1 = arm.get_joint_positions().astype(float)
        g1 = arm.get_joint_goals().astype(float)
        return {
            "stage": "nudge_forward",
            "ok": aborted is None,
            "aborted": aborted,
            "dq_deg": {
                "id2": 0.0,
                "id3": dq3,
                "id4": dq4,
                "id4_fwd": dq4_fwd,
                "id4_up": dq4_up,
            },
            "id2_goal_delta": float(g1[1] - id2_goal),
            "id2_present_delta": float(q1[1] - q0[1]),
            "before_current": before,
            "current": after,
            "peak": peak,
            "distance_m": distance_m,
            "up_m": up_m,
        }
    finally:
        _hold_disconnect(arm)


def stage_retract() -> dict:
    from test_analytic_ibvs import JOINT_NAMES

    distance_m = abs(float(os.environ.get("ACT_RETRACT_M", "0.005")))
    arm = _arm()
    try:
        scale = distance_m / 0.005
        dq3 = 2.0 * scale  # 回退：与前推相反
        dq4 = -2.0 * scale
        before = {
            n: int(arm.read_raw_register("Present_Current", n) or 0) for n in JOINT_NAMES[:4]
        }
        present = arm.get_joint_positions().astype(float)
        from visual_approach import id3_goal_delta

        dq3_cmd = id3_goal_delta(present, dq3)
        command = arm.get_joint_goals().astype(float)
        command[2] = float(np.clip(float(present[2]) + dq3_cmd, *arm.joint_limits[2]))
        command[3] += dq4
        print(
            f"STAGE retract：期望ID3={dq3:+.2f}° Goal={dq3_cmd:+.2f}° dq4={dq4:+.2f}° dist=-{distance_m:.3f}m",
            flush=True,
        )
        arm.set_joint_positions(command)
        time.sleep(0.45)
        after = {
            n: int(arm.read_raw_register("Present_Current", n) or 0) for n in JOINT_NAMES[:4]
        }
        peak = max(abs(v) for v in after.values()) if after else 0
        return {
            "stage": "retract",
            "ok": True,
            "dq_deg": {"id3": dq3, "id4": dq4},
            "before_current": before,
            "current": after,
            "peak": peak,
            "distance_m": -distance_m,
        }
    finally:
        _hold_disconnect(arm)


def stage_release() -> dict:
    arm = _arm()
    try:
        print("STAGE release：关闭扭矩（请先扶住左臂）", flush=True)
        arm.disconnect()
        return {"stage": "release", "ok": True}
    except Exception as exc:
        return {"stage": "release", "ok": False, "error": str(exc)}


def main() -> int:
    p = argparse.ArgumentParser(description="按开关单阶段执行")
    p.add_argument("stage", choices=STAGES, help="要执行的阶段")
    p.add_argument("--target", default="光纤光源开关")
    args = p.parse_args()

    os.environ.setdefault("ACT_TIP_UV_BIAS_PX", "50")
    os.environ.setdefault("ACT_TIP_UV_ABOVE_PX", "35")
    # tip_u≠cx：爪尖相要允许 ID1 把开关伺到 tip_u
    os.environ.setdefault("ACT_TIP_LOCK_ID1", "0")
    os.environ.setdefault("ACT_TIP_GEOM_ID2", "0")
    os.environ.setdefault("ACT_PRESS_UP_M", "0.025")
    os.environ.setdefault("ACT_APPROACH_MAX_STEPS", "28")
    os.environ.setdefault("ACT_APPROACH_MIN_STEP_DEG", "1.5")
    os.environ.setdefault("ACT_ID3_BACK_ABORT_DEG", "3.0")

    print(f"=== press stage={args.stage} target={args.target} ===", flush=True)
    if args.stage == "approach":
        report = stage_approach(args.target, tip_resume=False)
    elif args.stage == "approach_tip":
        report = stage_approach(args.target, tip_resume=True)
    elif args.stage == "close_gripper":
        report = stage_close_gripper()
    elif args.stage == "nudge_forward":
        report = stage_nudge_forward()
    elif args.stage == "retract":
        report = stage_retract()
    else:
        report = stage_release()

    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    print(f"=== stage {args.stage} done ok={report.get('ok')} ===", flush=True)
    if args.stage == "approach":
        print("若已暂停在爪尖相：回复「继续」跑 approach_tip。", flush=True)
    elif args.stage != "release":
        print("扭矩应仍保持。回复「下一阶段」继续。", flush=True)
    return 0 if report.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
