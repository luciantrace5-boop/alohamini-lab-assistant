#!/usr/bin/env python3
"""抓腕相机一张，不碰臂（臂应已扭矩保持）。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from vision_scene_analyzer import capture_jpeg  # noqa: E402

OUT = Path("/tmp/nudge_wrist.jpg")
OUT.write_bytes(
    capture_jpeg(
        "/dev/v4l/by-id/usb-KD-231023-J_Integrated_Webcam_HD-video-index0",
        640,
        480,
    )
)
print(f"saved {OUT} bytes={OUT.stat().st_size}", flush=True)
