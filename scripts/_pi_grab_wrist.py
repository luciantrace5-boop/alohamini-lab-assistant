#!/usr/bin/env python3
from pathlib import Path
from vision_scene_analyzer import capture_jpeg

Path("/tmp/press_after_wrist.jpg").write_bytes(
    capture_jpeg(
        "/dev/v4l/by-id/usb-KD-231023-J_Integrated_Webcam_HD-video-index0",
        640,
        480,
    )
)
print("saved")
