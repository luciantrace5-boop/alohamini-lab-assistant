#!/usr/bin/env python3
"""树莓派：检查臂口 / 相机 by-id 与抓帧。"""
from __future__ import annotations

import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
import sys

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from raise_and_wave_left_arm import LeftArmInterface


def main() -> int:
    print("===== arms =====", flush=True)
    for name, port in [
        ("left_symlink", "/dev/am_arm_follower_left"),
        ("right_symlink", "/dev/am_arm_follower_right"),
        ("acm0", "/dev/ttyACM0"),
        ("acm1", "/dev/ttyACM1"),
    ]:
        print(f"-- {name} {port}", flush=True)
        try:
            arm = LeftArmInterface(port=port)
            arm.connect()
            q = arm.get_joint_positions()
            print("OK Present", [round(float(x), 2) for x in q], flush=True)
            try:
                arm.bus.disconnect(disable_torque=False)
            except Exception:
                arm.disconnect()
        except Exception as exc:
            msg = str(exc).splitlines()[0][:200]
            print("FAIL", type(exc).__name__, msg, flush=True)

    print("===== cams =====", flush=True)
    out = Path("/tmp/pi_port_probe")
    out.mkdir(exist_ok=True)
    cams = [
        "/dev/video0",
        "/dev/video2",
        "/dev/v4l/by-id/usb-KD-231023-J_Integrated_Webcam_HD-video-index0",
        "/dev/v4l/by-id/usb-ZSKJ-260319-K_Integrated_Webcam_HD-video-index0",
    ]
    for dev in cams:
        p = Path(dev)
        print(f"-- {dev} exists={p.exists()}", flush=True)
        if not p.exists():
            continue
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if not cap.isOpened():
            print("OPEN_FAIL", flush=True)
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        fr = None
        for _ in range(15):
            ok, frame = cap.read()
            if ok and frame is not None:
                fr = frame
                break
            time.sleep(0.03)
        cap.release()
        if fr is None:
            print("READ_FAIL", flush=True)
            continue
        path = out / (dev.replace("/", "_").strip("_") + ".jpg")
        cv2.imwrite(str(path), fr)
        print(
            f"OK shape={fr.shape} mean={float(fr.mean()):.1f} saved={path}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
