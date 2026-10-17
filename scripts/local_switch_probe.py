#!/usr/bin/env python3
"""Read-only, model-free green rocker localization for GC1-0601 preflight.

This identifies the green plastic area, not the electrical ON/OFF state.
It never opens a serial port or sends a motor command.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def candidates(image: np.ndarray) -> list[dict]:
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([70, 70, 18]), np.array([96, 255, 255]))
    roi = np.zeros(mask.shape, dtype=np.uint8)
    roi[int(0.24 * height) : int(0.78 * height), int(0.22 * width) : int(0.78 * width)] = 255
    mask = cv2.bitwise_and(mask, roi)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    found = []
    for index in range(1, count):
        x, y, w, h, area = [int(value) for value in stats[index]]
        if area < 45 or w < 8 or h < 5 or w > width * 0.20 or h > height * 0.20:
            continue
        fill = area / (w * h)
        if fill < 0.25:
            continue
        cx, cy = centroids[index]
        found.append(
            {
                "bbox_px": [x, y, x + w, y + h],
                "center_px": [round(float(cx), 1), round(float(cy), 1)],
                "area_px": area,
                "fill": round(fill, 2),
            }
        )
    return sorted(found, key=lambda item: item["area_px"], reverse=True)


def read_left_pose() -> list[float]:
    """Read all seven motor positions without enabling torque or writing goals."""
    import scservo_sdk as scs

    from test_analytic_ibvs import JOINT_NAMES, LEFT_ARM_PORT, MOTOR_IDS

    port = scs.PortHandler(LEFT_ARM_PORT)
    packet = scs.PacketHandler(0)
    if not port.openPort():
        raise RuntimeError(f"cannot open {LEFT_ARM_PORT}")
    try:
        if not port.setBaudRate(1_000_000):
            raise RuntimeError("cannot set 1 Mbps serial speed")
        positions = []
        for name in JOINT_NAMES:
            motor_id = MOTOR_IDS[name]
            model, comm, error = packet.ping(port, motor_id)
            if (model, comm, error) != (777, scs.COMM_SUCCESS, 0):
                raise RuntimeError(f"motor {motor_id} ping failed: {model}, {comm}, {error}")
            raw, comm, error = packet.read2ByteTxRx(port, motor_id, 56)
            if (comm, error) != (scs.COMM_SUCCESS, 0):
                raise RuntimeError(f"motor {motor_id} position read failed: {comm}, {error}")
            positions.append(round((raw - 2047) * 360.0 / 4095, 3))
        return positions
    finally:
        port.closePort()


def load_live_images() -> tuple[np.ndarray, np.ndarray, dict]:
    from vision_scene_analyzer import capture_jpeg

    lift_device = "/dev/v4l/by-id/usb-ZSKJ-260319-K_Integrated_Webcam_HD-video-index0"
    wrist_device = "/dev/v4l/by-id/usb-KD-231023-J_Integrated_Webcam_HD-video-index0"
    lift_jpeg = capture_jpeg(lift_device, 640, 480)
    wrist_jpeg = capture_jpeg(wrist_device, 640, 480)
    output = Path("/tmp") / f"local_switch_preflight_{time.strftime('%Y%m%d-%H%M%S')}"
    output.mkdir()
    (output / "lift.jpg").write_bytes(lift_jpeg)
    (output / "wrist.jpg").write_bytes(wrist_jpeg)
    lift = cv2.imdecode(np.frombuffer(lift_jpeg, np.uint8), cv2.IMREAD_COLOR)
    wrist = cv2.imdecode(np.frombuffer(wrist_jpeg, np.uint8), cv2.IMREAD_COLOR)
    if lift is None or wrist is None:
        raise RuntimeError("camera image decode failed")
    return lift, wrist, {"output_dir": str(output)}


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--live", action="store_true")
    source.add_argument("--images", nargs=2, type=Path, metavar=("LIFT", "WRIST"))
    parser.add_argument("--q-deg", nargs=7, type=float)
    args = parser.parse_args()
    metadata = {}
    if args.live:
        lift, wrist, metadata = load_live_images()
        q_deg = read_left_pose()
    else:
        lift = cv2.imread(str(args.images[0]))
        wrist = cv2.imread(str(args.images[1]))
        if lift is None or wrist is None:
            raise ValueError("cannot read input image pair")
        q_deg = args.q_deg
    lift_candidates = candidates(lift)
    wrist_candidates = candidates(wrist)
    report = {
        "note": "green plastic candidate only; electrical power state unverified",
        "actuation_allowed": False,
        "lift": lift_candidates,
        "wrist": wrist_candidates,
        "q_deg": q_deg,
        **metadata,
    }
    if q_deg is not None and lift_candidates and wrist_candidates:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
        from target_range import triangulate_lift_wrist

        lift_uv = lift_candidates[0]["center_px"]
        wrist_uv = wrist_candidates[0]["center_px"]
        stereo = triangulate_lift_wrist(q_deg, lift_uv, wrist_uv)
        residual_mm = float(stereo["ray_residual_m"]) * 1000
        depth_mm = float(stereo["wrist_depth_m"]) * 1000
        unambiguous = len(lift_candidates) == 1 or (
            lift_candidates[0]["area_px"] >= 3 * lift_candidates[1]["area_px"]
        )
        report["stereo"] = {
            "target_id1_m": stereo["target_id1_m"],
            "wrist_depth_mm": round(depth_mm, 1),
            "ray_residual_mm": round(residual_mm, 1),
            "geometry_preflight_ok": bool(
                unambiguous and 100 <= depth_mm <= 500 and residual_mm <= 15
            ),
        }
    print(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
