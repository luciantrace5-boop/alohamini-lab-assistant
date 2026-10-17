#!/usr/bin/env python3
"""预检：升降/腕画面能否看到光纤光源开关。"""
from __future__ import annotations

from pathlib import Path

from lift_target_observer import _normalize_detection, _vision_request
from vision_scene_analyzer import capture_jpeg

OUT = Path("/tmp")
QUERIES = ["光纤光源", "光纤光源开关", "开关"]


def main() -> int:
    frames = {
        "lift": capture_jpeg(
            "/dev/v4l/by-id/usb-ZSKJ-260319-K_Integrated_Webcam_HD-video-index0", 640, 480
        ),
        "wrist": capture_jpeg(
            "/dev/v4l/by-id/usb-KD-231023-J_Integrated_Webcam_HD-video-index0", 640, 480
        ),
    }
    for name, jpeg in frames.items():
        path = OUT / f"pre_fiber_{name}.jpg"
        path.write_bytes(jpeg)
        print(f"saved {path} bytes={len(jpeg)}")
        for q in QUERIES:
            d = _normalize_detection(_vision_request(jpeg, q), 640, 480)
            print(
                f"{name} query={q!r} found={d.get('found')} "
                f"conf={d.get('confidence')} bbox={d.get('bbox_px')} "
                f"reason={d.get('reason')}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
