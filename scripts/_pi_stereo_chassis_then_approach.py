#!/usr/bin/env python3
"""重启后：锁臂扭矩 → 双目锁定测距 → 拉起 lekiwi → 底盘前进并刷停 → 再臂靠近。

底盘仍是开环时长，但 finally 连发零速度；前进前确认 5555 在听。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

OUT = Path("/tmp/approach_from_here")
TARGET = os.environ.get("ACT_STEREO_TARGET", "绿色POWER翘板靠近ON可按区")
LIFT_DEV = os.environ.get(
    "LIFT_CAMERA_DEVICE",
    "/dev/v4l/by-id/usb-ZSKJ-260319-K_Integrated_Webcam_HD-video-index0",
)


def _ann(path: Path, jpeg: bytes, uv, title: str) -> None:
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return
    cv2.putText(img, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    if uv is not None:
        cx, cy = int(uv[0]), int(uv[1])
        cv2.drawMarker(img, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 28, 2)
    cv2.imwrite(str(path), img)


def _hold_arm() -> np.ndarray:
    from lift_camera_to_left_view import LEFT_ARM_PORT, prepare_hold_pose
    from test_analytic_ibvs import LeftArmInterface

    arm = LeftArmInterface(LEFT_ARM_PORT)
    arm.connect()
    try:
        q = arm.get_joint_positions().astype(float)
        hold, notes = prepare_hold_pose(q, arm.joint_limits)
        if notes:
            print("限位微调: " + "; ".join(notes), flush=True)
        arm.lock_current_pose(hold)
        print(
            "扭矩锁定 Present ID1-4="
            + "/".join(f"{float(hold[i]):.1f}" for i in range(4)),
            flush=True,
        )
        return hold
    finally:
        try:
            arm.bus.disconnect(disable_torque=False)
            print("总线已断，扭矩保持。", flush=True)
        except Exception:
            pass


def _stereo_lock(q: np.ndarray) -> dict:
    from lift_target_observer import localize_stereo_correspondence, stereo_soft_gates
    from target_range import save_latest, triangulate_lift_wrist
    from test_analytic_ibvs import CAMERA_DEVICE, CAMERA_HEIGHT, CAMERA_WIDTH
    from vision_scene_analyzer import capture_jpeg
    from visual_approach import claw_to_target
    from lerobot.cerebellum.robot_model import AlohaMiniRobotModel

    OUT.mkdir(parents=True, exist_ok=True)
    # 读臂抓图
    from raise_and_wave_left_arm import LeftArmInterface
    from test_analytic_ibvs import LEFT_ARM_PORT

    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    arm.connect()
    try:
        q_now = arm.get_joint_positions().astype(float)
        lift_jpeg = capture_jpeg(LIFT_DEV, 640, 480)
        wrist_jpeg = capture_jpeg(CAMERA_DEVICE, CAMERA_WIDTH, CAMERA_HEIGHT)
        (OUT / "lift_raw.jpg").write_bytes(lift_jpeg)
        (OUT / "wrist_raw.jpg").write_bytes(wrist_jpeg)
    finally:
        try:
            arm.bus.disconnect(disable_torque=False)
        except Exception:
            pass

    last_err = None
    for attempt in range(1, 5):
        print(f"VLM 锁定 attempt {attempt}/4 …", flush=True)
        t0 = time.time()
        try:
            cand = localize_stereo_correspondence(
                lift_jpeg,
                wrist_jpeg,
                TARGET,
                lift_wh=(640, 480),
                wrist_wh=(CAMERA_WIDTH, CAMERA_HEIGHT),
            )
        except Exception as exc:
            last_err = exc
            print(f"  VLM失败: {exc}", flush=True)
            continue
        print(f"  localize {time.time()-t0:.1f}s accept={cand.get('accept')}", flush=True)
        if not cand.get("accept") or not cand.get("lift_uv") or not cand.get("wrist_uv"):
            last_err = cand.get("gates") or "not_accepted"
            continue
        try:
            tri = triangulate_lift_wrist(q_now, cand["lift_uv"], cand["wrist_uv"])
        except Exception as exc:
            last_err = exc
            print(f"  交会失败: {exc}", flush=True)
            continue
        g2 = stereo_soft_gates(
            cand.get("pair") or {},
            residual_m=tri.get("ray_residual_m"),
            verify=cand.get("verify"),
        )
        print(
            f"  Z={tri['wrist_depth_m']*1000:.0f}mm res={tri['ray_residual_m']*1000:.1f}mm "
            f"gates_ok={g2.get('ok')} failed={g2.get('failed')}",
            flush=True,
        )
        if not g2.get("ok"):
            last_err = g2.get("failed")
            continue
        robot = AlohaMiniRobotModel()
        dist, ahead = claw_to_target(robot, q_now, tri["target_id1_m"])
        report = {
            **tri,
            "method": "stereo_pair_lock",
            "quality": "ok",
            "stereo_landmark": cand.get("landmark") or TARGET,
            "q_deg": [float(x) for x in q_now],
            "lift_uv": list(cand["lift_uv"]),
            "wrist_uv": list(cand["wrist_uv"]),
            "updated_at": time.time(),
        }
        save_latest(report)
        _ann(OUT / "lift_lock.jpg", lift_jpeg, cand["lift_uv"], "lift/lock")
        _ann(OUT / "wrist_lock.jpg", wrist_jpeg, cand["wrist_uv"], "wrist/lock")
        (OUT / "lock_meta.json").write_text(
            json.dumps(
                {
                    "q": report["q_deg"],
                    "lift_uv": report["lift_uv"],
                    "wrist_uv": report["wrist_uv"],
                    "Z_mm": tri["wrist_depth_m"] * 1000,
                    "ahead_mm": ahead * 1000,
                    "residual_mm": tri["ray_residual_m"] * 1000,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"锁定成功 Z={tri['wrist_depth_m']*1000:.0f}mm ahead={ahead*1000:.0f}mm "
            f"dist={dist*1000:.0f}mm res={tri['ray_residual_m']*1000:.1f}mm",
            flush=True,
        )
        return {
            "ok": True,
            "q": q_now,
            "report": report,
            "ahead_m": float(ahead),
            "dist_m": float(dist),
        }
    return {"ok": False, "error": str(last_err)}


def _ensure_lekiwi() -> None:
    subprocess.run(
        ["bash", str(ROOT / "scripts" / "_pi_start_lekiwi.sh")],
        cwd=str(ROOT),
        check=False,
    )
    import socket

    t0 = time.time()
    while time.time() - t0 < 20:
        try:
            with socket.create_connection(("127.0.0.1", 5555), timeout=0.4):
                print("lekiwi 5555 就绪", flush=True)
                return
        except OSError:
            time.sleep(0.3)
    raise RuntimeError("lekiwi 5555 未就绪")


def _chassis(q: np.ndarray, target_id1) -> dict:
    from approach_touch import execute_plan, plan_approach_touch

    _ensure_lekiwi()
    plan = plan_approach_touch(
        q,
        target_id1,
        chassis_extra_m=0.02,
        range_meta={"method": "stereo_pair_lock", "source": "live"},
    )
    print(
        json.dumps(
            {
                "reason": plan.get("reason"),
                "claw_ahead_m": (plan.get("current") or {}).get("claw_ahead_m"),
                "chassis_delta_m": (plan.get("chassis") or {}).get("delta_m"),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if not plan.get("ok"):
        return {"ok": False, "plan": plan}
    delta = float((plan.get("chassis") or {}).get("delta_m") or 0.0)
    if abs(delta) < 0.005:
        print("底盘不必前进", flush=True)
        return {"ok": True, "skipped": True, "plan": plan}
    os.environ["APPROACH_TOUCH_CONFIRM"] = "DRIVE_FORWARD"
    os.environ["CHASSIS_STEREO_CHECK"] = "0"
    # 稍慢，停得更稳
    os.environ.setdefault("CHASSIS_X_VEL", "0.06")
    out = execute_plan(plan, execute=True)
    print(
        json.dumps({"chassis_result": out.get("chassis_result")}, ensure_ascii=False),
        flush=True,
    )
    # execute_plan 已关 lekiwi；再确认杀掉，避免占臂总线
    subprocess.run(
        ["pkill", "-f", "lerobot.robots.alohamini.lekiwi_host"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return {"ok": bool(out.get("ok")), "out": out}


def _approach() -> int:
    env = os.environ.copy()
    env.setdefault("ACT_STEREO_TARGET", TARGET)
    env.setdefault("ACT_REQUIRE_RANGE", "1")
    env.setdefault("ACT_STEREO_MAX_RESIDUAL_M", "0.12")
    env.setdefault("ACT_STEREO_SOFT_RESIDUAL_M", "0.12")
    env.setdefault("ACT_ARRIVE_AHEAD_M", "0.015")
    print("开始臂靠近 run_approach_from_here…", flush=True)
    return subprocess.run(
        [sys.executable, "-u", str(ROOT / "scripts" / "run_approach_from_here.py")],
        cwd=str(ROOT),
        env=env,
        check=False,
    ).returncode


def main() -> int:
    os.environ.setdefault("ACT_STEREO_MAX_RESIDUAL_M", "0.12")
    os.environ.setdefault("ACT_STEREO_SOFT_RESIDUAL_M", "0.12")
    os.environ.setdefault("ACT_PRESS_INTENT", "open")
    # 清旧缓存
    for p in (
        Path("/tmp/alohamini_target_range.json"),
        Path.home() / ".cache/lerobot/target_range.json",
    ):
        try:
            p.unlink()
        except FileNotFoundError:
            pass

    print("=== 1) 锁臂扭矩 ===", flush=True)
    q = _hold_arm()
    print("=== 2) 双目锁定 ===", flush=True)
    lock = _stereo_lock(q)
    if not lock.get("ok"):
        print(f"ABORT stereo: {lock.get('error')}", flush=True)
        return 2
    print("=== 3) 底盘前进+刷停 ===", flush=True)
    ch = _chassis(lock["q"], lock["report"]["target_id1_m"])
    if not ch.get("ok"):
        print("ABORT chassis", flush=True)
        return 3
    print("=== 4) 臂靠近 ===", flush=True)
    rc = _approach()
    print(f"approach_rc={rc}", flush=True)
    return 0 if rc == 0 else 4


if __name__ == "__main__":
    raise SystemExit(main())
