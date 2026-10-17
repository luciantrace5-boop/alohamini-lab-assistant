#!/usr/bin/env python3
"""看两路现在有没有完整棋盘。不锁臂、不写标定。"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "calib"))
sys.path.insert(0, str(ROOT))

import calibrate_lift_dual_camera as m  # noqa: E402

LEFT = "/dev/v4l/by-id/usb-KD-231023-J_Integrated_Webcam_HD-video-index0"
LIFT = "/dev/v4l/by-id/usb-ZSKJ-260319-K_Integrated_Webcam_HD-video-index0"
OUT = Path("/tmp/lift_board_probe")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    caps = m.DualCapture(LEFT, LIFT, 640, 480)
    try:
        left, lift = caps.grab()
    finally:
        caps.close()
    cv2.imwrite(str(OUT / "wrist.jpg"), left)
    cv2.imwrite(str(OUT / "lift.jpg"), lift)
    cl = m.detect_corners(left)
    cg = m.detect_corners(lift)
    print("wrist_board", cl is not None, "lift_board", cg is not None)
    print("size", left.shape, lift.shape)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
