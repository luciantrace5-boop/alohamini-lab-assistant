#!/usr/bin/env python3
"""把腕相机平移 Z 从 70mm 改为 80mm，并写出本次姿态快照。不动手臂。"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from lerobot.cerebellum.robot_model import AlohaMiniRobotModel
from raise_and_wave_left_arm import LeftArmInterface
from target_range import HANDEYE_PATH, LEFT_K_PATH, _load_camera, _load_handeye

REPORT = Path("/tmp/approach_from_here/approach_report.json")
LOCK = Path("/tmp/approach_from_here/lock_meta.json")
OUT = Path("/tmp/wrist_pose_snapshot_20261012")


def _metrics(robot, q, target, T_cam2ee, K):
    tip, forward = robot.press_tip_pose(np.radians(q))
    T_ee = robot.forward_kinematics(np.radians(q))
    T_cam = T_ee @ T_cam2ee
    cam = T_cam[:3, 3]
    delta = np.asarray(target, dtype=float).reshape(3) - tip
    p_cam = (np.linalg.inv(T_cam) @ np.append(tip, 1.0))[:3]
    if float(p_cam[2]) > 1e-6:
        tip_uv = [
            float(K[0, 0] * p_cam[0] / p_cam[2] + K[0, 2]),
            float(K[1, 1] * p_cam[1] / p_cam[2] + K[1, 2]),
        ]
    else:
        tip_uv = None
    p_tgt = (np.linalg.inv(T_cam) @ np.append(target, 1.0))[:3]
    return {
        "ahead_mm": round(float(np.dot(delta, forward)) * 1000, 2),
        "height_mm": round(float(delta[2]) * 1000, 2),
        "tip_to_target_mm": round(float(np.linalg.norm(delta)) * 1000, 2),
        "camera_to_target_mm": round(float(np.linalg.norm(np.asarray(target) - cam)) * 1000, 2),
        "camera_depth_mm": round(float(p_tgt[2]) * 1000, 2),
        "tip_uv_px": None if tip_uv is None else [round(tip_uv[0], 2), round(tip_uv[1], 2)],
        "tip_in_camera_mm": [round(float(v) * 1000, 2) for v in p_cam],
        "translation_mm": [round(float(v) * 1000, 2) for v in T_cam2ee[:3, 3]],
    }


def main() -> int:
    raw = np.load(HANDEYE_PATH)
    keys = list(raw.files)
    store = {k: np.array(raw[k]) for k in keys}
    T = np.array(store["T_cam2ee"], dtype=float, copy=True)
    before_t = T[:3, 3].copy()
    if abs(float(before_t[0]) + 0.100) > 1e-4 or abs(float(before_t[1])) > 1e-4:
        raise RuntimeError(f"平移不是预期的 -100,0,* mm：{before_t}")
    if abs(float(before_t[2]) - 0.080) > 1e-4:
        if abs(float(before_t[2]) - 0.070) > 1e-3:
            raise RuntimeError(f"高度不是 70mm，拒绝改写：{before_t}")
        backup = HANDEYE_PATH.with_name("hand_eye_calibration_z70_backup.npz")
        if not backup.exists():
            shutil.copy2(HANDEYE_PATH, backup)
        T[2, 3] = 0.080
        store["T_cam2ee"] = T
        if "T_ee2cam" in store:
            store["T_ee2cam"] = np.linalg.inv(T)
        np.savez(HANDEYE_PATH, **store)
        print("updated_translation_mm", [round(float(v) * 1000, 2) for v in T[:3, 3]])
        print("backup", backup)
    else:
        print("translation_already_80mm", [round(float(v) * 1000, 2) for v in before_t])

    report = json.loads(REPORT.read_text(encoding="utf-8"))
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    latest = report.get("target_range") or {}
    target = np.asarray(latest["target_id1_m"], dtype=float)
    wrist_uv = latest.get("wrist_uv") or report.get("final_pixel") or lock["wrist_uv"]
    lift_uv = latest.get("lift_uv") or lock["lift_uv"]

    arm = LeftArmInterface(port="/dev/am_arm_follower_left")
    arm.connect()
    q = arm.get_joint_positions().astype(float)
    goals = arm.get_joint_goals().astype(float)
    arm.bus.disconnect(disable_torque=False)

    robot = AlohaMiniRobotModel()
    K, _dist = _load_camera(LEFT_K_PATH)
    T_now = _load_handeye()
    T_old = np.array(T_now, dtype=float, copy=True)
    T_old[2, 3] = 0.070
    names = ["ID1", "ID2", "ID3", "ID4", "ID5", "ID7", "ID6_gripper"]
    payload = {
        "note": "2026-10-12 贴合误停时的姿态。相机平移改为前-100/左0/上80 mm。图像是该姿态的腕相机画面。",
        "joint_names": names,
        "q_deg": [round(float(v), 3) for v in q],
        "goal_deg": [round(float(v), 3) for v in goals],
        "target_uv_wrist_px": [round(float(wrist_uv[0]), 2), round(float(wrist_uv[1]), 2)],
        "target_uv_lift_px": [round(float(lift_uv[0]), 2), round(float(lift_uv[1]), 2)],
        "final_pixel_px": report.get("final_pixel"),
        "target_id1_m": [round(float(v), 6) for v in target],
        "with_z70_mm": _metrics(robot, q, target, T_old, K),
        "with_z80_mm": _metrics(robot, q, target, T_now, K),
        "images": {
            "wrist_at_pose": "approach_final.jpg",
            "wrist_at_lock": "wrist_raw.jpg",
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "snapshot.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
