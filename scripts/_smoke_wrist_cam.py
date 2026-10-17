#!/usr/bin/env python3
from pathlib import Path
from vision_scene_analyzer import capture_jpeg

WRIST = "/dev/v4l/by-id/usb-KD-231023-J_Integrated_Webcam_HD-video-index0"
LIFT = "/dev/v4l/by-id/usb-ZSKJ-260319-K_Integrated_Webcam_HD-video-index0"
for name, dev in (("wrist", WRIST), ("lift", LIFT)):
    exists = Path(dev).exists()
    print(name, "path_ok" if exists else "MISSING", dev)
    if not exists:
        continue
    jpeg = capture_jpeg(dev, 640, 480)
    out = Path(f"/tmp/{name}_probe.jpg")
    out.write_bytes(jpeg)
    print(name, "capture_ok", len(jpeg), "->", out)
