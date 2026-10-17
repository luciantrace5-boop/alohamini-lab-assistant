#!/usr/bin/env python3
from pathlib import Path
from vision_scene_analyzer import capture_jpeg

out = Path("/tmp/tip_uv_calib")
out.mkdir(parents=True, exist_ok=True)
jpeg = capture_jpeg(
    "/dev/v4l/by-id/usb-KD-231023-J_Integrated_Webcam_HD-video-index0", 640, 480
)
path = out / "wrist_raw.jpg"
path.write_bytes(jpeg)
print(f"wrote {path} bytes={len(jpeg)}")
