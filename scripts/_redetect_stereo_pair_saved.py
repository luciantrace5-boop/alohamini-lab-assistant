#!/usr/bin/env python3
"""用收紧后的双图 prompt + 绿色翘板质心，重标 /tmp/stereo_pair_now raw 图。"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from lerobot.cerebellum.robot_model import AlohaMiniRobotModel
from lift_target_observer import (
    _normalize_stereo_pair,
    _vision_request_stereo_pair,
    refine_stereo_pair_green,
)
from raise_and_wave_left_arm import LeftArmInterface
from target_range import triangulate_lift_wrist
from test_analytic_ibvs import CAMERA_HEIGHT, CAMERA_WIDTH, LEFT_ARM_PORT
from visual_approach import claw_to_target, tip_height_error_m, tip_lateral_error_m

IN = Path("/tmp/stereo_pair_now")
OUT = Path("/tmp/stereo_pair_now_v3")
TARGET = os.environ.get("ACT_STEREO_TARGET", "绿色POWER翘板电源开关")


def _ann(path: Path, jpeg: bytes, det: dict, title: str) -> None:
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return
    cv2.putText(img, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    if det.get("bbox_px"):
        x0, y0, x1, y1 = map(int, det["bbox_px"])
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 2)
    if det.get("pixel_center_vlm"):
        ou, ov = det["pixel_center_vlm"]
        cv2.drawMarker(img, (int(ou), int(ov)), (255, 128, 0), cv2.MARKER_TILTED_CROSS, 18, 2)
    if det.get("pixel_center"):
        cx, cy = det["pixel_center"]
        cv2.drawMarker(img, (int(cx), int(cy)), (0, 0, 255), cv2.MARKER_CROSS, 28, 2)
        src = det.get("point_source") or ""
        cv2.putText(
            img,
            f"{src} ({cx:.0f},{cy:.0f})",
            (int(cx) + 10, int(cy) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
        )
    cv2.imwrite(str(path), img)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    lift_jpeg = (IN / "lift_raw.jpg").read_bytes()
    wrist_jpeg = (IN / "wrist_raw.jpg").read_bytes()
    old = json.loads((IN / "report.json").read_text(encoding="utf-8"))
    q = np.asarray(old["q_deg"], float)

    try:
        arm = LeftArmInterface(port=LEFT_ARM_PORT)
        arm.connect()
        try:
            q = arm.get_joint_positions().astype(float)
        finally:
            try:
                arm.bus.disconnect(disable_torque=False)
            except Exception:
                arm.disconnect()
    except Exception as exc:
        print(f"keep old q ({exc})", flush=True)

    print("q_deg=", [round(float(x), 2) for x in q], flush=True)
    raw_path = Path("/tmp/stereo_pair_now_v2/raw.json")
    if raw_path.exists() and os.environ.get("ACT_REUSE_VLM", "1") == "1":
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        print("reuse VLM raw.json", flush=True)
    else:
        raw = _vision_request_stereo_pair(lift_jpeg, wrist_jpeg, TARGET)
    pair = _normalize_stereo_pair(raw, 640, 480, CAMERA_WIDTH, CAMERA_HEIGHT)
    pair = refine_stereo_pair_green(lift_jpeg, wrist_jpeg, pair)
    print(
        "pair",
        json.dumps(
            {
                "found": pair.get("found"),
                "landmark": pair.get("landmark"),
                "method": pair.get("method"),
                "lift_uv": (pair.get("lift") or {}).get("pixel_center"),
                "wrist_uv": (pair.get("wrist") or {}).get("pixel_center"),
                "lift_src": (pair.get("lift") or {}).get("point_source"),
                "wrist_src": (pair.get("wrist") or {}).get("point_source"),
                "lift_snap": (pair.get("lift") or {}).get("green_snap"),
                "wrist_snap": (pair.get("wrist") or {}).get("green_snap"),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    _ann(OUT / "lift_ann.jpg", lift_jpeg, pair["lift"], "lift/pair_v3")
    _ann(OUT / "wrist_ann.jpg", wrist_jpeg, pair["wrist"], "wrist/pair_v3")
    (OUT / "raw.json").write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")

    if not pair.get("found"):
        print("FAIL", flush=True)
        return 2

    tri = triangulate_lift_wrist(
        q, pair["lift"]["pixel_center"], pair["wrist"]["pixel_center"]
    )
    robot = AlohaMiniRobotModel()
    tid = np.asarray(tri["target_id1_m"], float)
    dist, ahead = claw_to_target(robot, q, tid)
    tip_dz = tip_height_error_m(robot, q, tid)
    tip_dy = tip_lateral_error_m(robot, q, tid)
    report = {
        "q_deg": [float(x) for x in q],
        "pair": pair,
        "triangulation": tri,
        "claw": {
            "distance_m": float(dist),
            "ahead_m": float(ahead),
            "tip_dy_m": float(tip_dy),
            "tip_dz_m": float(tip_dz),
        },
        "measured_tip_to_switch_mm_user": 55.0,
        "model_minus_user_ahead_mm": float(ahead) * 1000 - 55.0,
    }
    (OUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"Z={tri['wrist_depth_m']*1000:.1f}mm residual={tri['ray_residual_m']*1000:.1f}mm "
        f"claw_dist={dist*1000:.1f}mm ahead={ahead*1000:.1f}mm "
        f"(user55 → err={ahead*1000-55:+.1f}mm) "
        f"dy/dz={tip_dy*1000:+.1f}/{tip_dz*1000:+.1f}",
        flush=True,
    )
    print(f"ann: {OUT}/lift_ann.jpg {OUT}/wrist_ann.jpg", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
