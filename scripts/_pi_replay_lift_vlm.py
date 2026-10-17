#!/usr/bin/env python3
"""对已保存的升降台原图再问一次视觉模型，只打印模型和返回的坐标。"""
from __future__ import annotations

import os
from pathlib import Path

from lift_target_observer import _compress_jpeg_for_vlm, _vision_request_lift_landmark

raw = Path("/tmp/approach_from_here/lift_raw.jpg").read_bytes()
max_side = int(os.environ.get("VISION_STEREO_MAX_SIDE", "512"))
quality = int(os.environ.get("VISION_STEREO_JPEG_QUALITY", "70"))
small = _compress_jpeg_for_vlm(raw, max_side=max_side, quality=quality)
print("model", os.environ.get("VISION_STEREO_MODEL") or os.environ.get("VISION_MODEL"))
print("detail", os.environ.get("VISION_STEREO_DETAIL", "low"))
print("jpeg_bytes", len(raw), "->", len(small), "max_side", max_side, "quality", quality)
ans = _vision_request_lift_landmark(raw, "绿色POWER翘板靠近ON可按区")
keep = (
    "found",
    "label",
    "landmark",
    "confidence",
    "bbox_norm",
    "uv_norm",
    "on_side",
    "on_feature",
    "reason",
)
print({k: ans.get(k) for k in keep})
