#!/usr/bin/env python3
"""当前姿态：双图地标定位 + 交会 + 爪尖距离；写出标注图。"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from lerobot.cerebellum.robot_model import AlohaMiniRobotModel
from lift_target_observer import localize_stereo_correspondence, stereo_soft_gates
from raise_and_wave_left_arm import LeftArmInterface
from target_range import triangulate_lift_wrist
from test_analytic_ibvs import CAMERA_DEVICE, CAMERA_HEIGHT, CAMERA_WIDTH, LEFT_ARM_PORT
from vision_scene_analyzer import capture_jpeg
from visual_approach import claw_to_target, tip_height_error_m, tip_lateral_error_m

OUT = Path("/tmp/stereo_pair_now")
TARGET = os.environ.get(
    "ACT_STEREO_TARGET", "绿色POWER翘板塑料本体中心"
)
LIFT_DEV = os.environ.get(
    "LIFT_CAMERA_DEVICE",
    "/dev/v4l/by-id/usb-ZSKJ-260319-K_Integrated_Webcam_HD-video-index0",
)


def _read_q() -> np.ndarray:
    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    arm.connect()
    try:
        return arm.get_joint_positions().astype(float)
    finally:
        try:
            arm.bus.disconnect(disable_torque=False)
        except Exception:
            arm.disconnect()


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
            (min(int(cx) + 10, img.shape[1] - 220), max(24, int(cy) - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
        )
    cv2.imwrite(str(path), img)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    q = _read_q()
    print("q_deg=", [round(float(x), 2) for x in q], flush=True)
    print(f"target={TARGET!r} verify={os.environ.get('ACT_STEREO_VERIFY', '0')}", flush=True)

    lift_jpeg = capture_jpeg(LIFT_DEV, 640, 480)
    wrist_jpeg = capture_jpeg(CAMERA_DEVICE, CAMERA_WIDTH, CAMERA_HEIGHT)
    (OUT / "lift_raw.jpg").write_bytes(lift_jpeg)
    (OUT / "wrist_raw.jpg").write_bytes(wrist_jpeg)
    print(f"captured lift={len(lift_jpeg)}B wrist={len(wrist_jpeg)}B", flush=True)

    t0 = time.time()
    loc = localize_stereo_correspondence(
        lift_jpeg,
        wrist_jpeg,
        TARGET,
        lift_wh=(640, 480),
        wrist_wh=(CAMERA_WIDTH, CAMERA_HEIGHT),
    )
    print(f"localize {time.time()-t0:.1f}s accept={loc.get('accept')} found={loc.get('found')}", flush=True)
    pair = loc.get("pair") or {}
    _ann(OUT / "lift_ann.jpg", lift_jpeg, pair.get("lift") or {}, "lift")
    _ann(OUT / "wrist_ann.jpg", wrist_jpeg, pair.get("wrist") or {}, "wrist")

    report = {
        "tick": time.time(),
        "q_deg": [float(x) for x in q],
        "target": TARGET,
        "localize": {
            "found": loc.get("found"),
            "accept": loc.get("accept"),
            "landmark": loc.get("landmark"),
            "method": loc.get("method"),
            "lift_uv": loc.get("lift_uv"),
            "wrist_uv": loc.get("wrist_uv"),
            "verify": loc.get("verify"),
            "gates": loc.get("gates"),
            "on_feature": pair.get("on_feature"),
            "reason": pair.get("reason"),
        },
    }
    print(
        "pair",
        json.dumps(report["localize"], ensure_ascii=False),
        flush=True,
    )

    if not loc.get("found") or not loc.get("lift_uv") or not loc.get("wrist_uv"):
        (OUT / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("FAIL: no pair", flush=True)
        print(f"ann: {OUT}/lift_ann.jpg {OUT}/wrist_ann.jpg", flush=True)
        return 2

    try:
        tri = triangulate_lift_wrist(q, loc["lift_uv"], loc["wrist_uv"])
    except Exception as exc:
        report["triangulate_error"] = str(exc)
        (OUT / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("FAIL triangulate:", exc, flush=True)
        print(f"ann: {OUT}/lift_ann.jpg {OUT}/wrist_ann.jpg", flush=True)
        return 3

    gates2 = stereo_soft_gates(
        pair, residual_m=tri.get("ray_residual_m"), verify=loc.get("verify")
    )
    robot = AlohaMiniRobotModel()
    tid = np.asarray(tri["target_id1_m"], float)
    dist, ahead = claw_to_target(robot, q, tid)
    tip_dz = tip_height_error_m(robot, q, tid)
    tip_dy = tip_lateral_error_m(robot, q, tid)
    report["ok"] = bool(gates2.get("ok"))
    report["triangulation"] = tri
    report["gates_after_tri"] = gates2
    report["claw"] = {
        "distance_m": float(dist),
        "ahead_m": float(ahead),
        "tip_dy_m": float(tip_dy),
        "tip_dz_m": float(tip_dz),
    }
    (OUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== result ===", flush=True)
    print(f"landmark          : {loc.get('landmark')}", flush=True)
    print(f"lift_uv / wrist_uv: {loc.get('lift_uv')} / {loc.get('wrist_uv')}", flush=True)
    print(f"wrist_depth_m     : {tri.get('wrist_depth_m')*1000:.1f} mm", flush=True)
    print(f"ray_residual_mm   : {float(tri.get('ray_residual_m') or 0)*1000:.1f} mm", flush=True)
    print(f"soft_gates        : ok={gates2.get('ok')} failed={gates2.get('failed')}", flush=True)
    print(f"claw_dist_mm      : {dist*1000:.1f} mm", flush=True)
    print(f"claw_ahead_mm     : {ahead*1000:.1f} mm", flush=True)
    print(f"tip_dy/dz_mm      : {tip_dy*1000:+.1f} / {tip_dz*1000:+.1f} mm", flush=True)
    print(f"ann               : {OUT}/lift_ann.jpg , {OUT}/wrist_ann.jpg", flush=True)
    return 0 if gates2.get("ok") else 4


if __name__ == "__main__":
    raise SystemExit(main())
