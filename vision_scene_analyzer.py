#!/usr/bin/env python3
"""Read-only AlohaMini lab-scene analysis scaffold.

The first version intentionally supports camera capture and dry-run output only.
API calls are added behind the same interface after the user supplies credentials.
It never emits motor commands or starts robot-control services.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


DEFAULT_CATEGORIES = (
    "epoxy_resin_glue_box",
    "computer",
    "multimeter",
    "data_cable",
    "person",
    "obstacle",
)


@dataclass
class DetectedObject:
    category: str
    count: int = 0
    locations: list[str] = field(default_factory=list)
    confidence: float = 0.0
    notes: str = ""


@dataclass
class SceneAnalysis:
    scene_id: str
    camera: str
    timestamp: float
    objects: list[DetectedObject] = field(default_factory=list)
    data_cables: dict[str, Any] = field(default_factory=dict)
    safe_for_arm_motion: bool = False
    reason: str = "No API analysis has been performed."
    requires_human_confirmation: bool = True
    dry_run: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def jpeg_brightness(jpeg: bytes) -> dict[str, Any]:
    """Return mean brightness for a captured JPEG. Does not touch the robot."""
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for camera capture (pip install opencv-python-headless)") from exc

    frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return {"mean": -1.0, "std": -1.0, "too_dark": True, "too_bright": False}
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean = float(gray.mean())
    return {
        "mean": round(mean, 1),
        "std": round(float(gray.std()), 1),
        "too_dark": bool(mean < 25),
        "too_bright": bool(mean > 230),
    }


def capture_jpeg(device: str, width: int, height: int, quality: int = 85, warmup: int = 5) -> bytes:
    """Capture one JPEG frame without touching robot controls."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for camera capture (pip install opencv-python-headless)") from exc

    capture = cv2.VideoCapture(device, cv2.CAP_V4L2)
    try:
        if not capture.isOpened():
            raise RuntimeError(f"无法打开摄像头 {device}")
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        frame = None
        for _ in range(max(1, warmup + 1)):
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError(f"无法读取摄像头 {device}")
        encoded, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not encoded:
            raise RuntimeError("无法将摄像头帧编码为 JPEG")
        return data.tobytes()
    finally:
        capture.release()


def dry_run_analysis(camera: str, categories: tuple[str, ...]) -> SceneAnalysis:
    """Return a safe, explicit placeholder until a vision API is configured."""
    return SceneAnalysis(
        scene_id=f"dry-run-{int(time.time())}",
        camera=camera,
        timestamp=time.time(),
        objects=[DetectedObject(category=name) for name in categories],
        data_cables={"visible": False, "count_estimate": 0, "entanglement_risk": "unknown"},
        safe_for_arm_motion=False,
        reason="dry-run 模式：未调用视觉 API，因此禁止机械臂运动。",
        requires_human_confirmation=True,
        dry_run=True,
    )


def analyze_scene(*, devices: list[str], cameras: list[str], width: int, height: int, output: Path | None, use_api: bool = False) -> SceneAnalysis:
    """Capture a frame and produce a dry-run result.

    The captured frame is intentionally not sent anywhere yet. The API adapter
    will consume the returned base64 payload once credentials are configured.
    """
    if len(devices) != len(cameras):
        raise ValueError("--device 与 --camera 的数量必须一致")
    frames = []
    for device, camera in zip(devices, cameras):
        jpeg = capture_jpeg(device, width, height)
        print(f"camera-ok name={camera} device={device} bytes={len(jpeg)}", file=sys.stderr)
        frames.append((camera, jpeg))
    if use_api:
        from vision_api_client import call_vision_api_images

        result = call_vision_api_images(frames, target=os.environ.get("VISION_TARGET", "epoxy_resin_glue_box"), categories=DEFAULT_CATEGORIES)
    else:
        # Keep this payload local in dry-run mode; it is not sent anywhere.
        _ = [base64.b64encode(jpeg).decode("ascii") for _, jpeg in frames]
        result = dry_run_analysis("+".join(cameras), DEFAULT_CATEGORIES)
    if output:
        output.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="AlohaMini 只读实验室场景分析（dry-run）")
    parser.add_argument("--device", action="append", default=None, help="可重复指定多个摄像头设备")
    parser.add_argument("--camera", action="append", default=None, help="与 --device 一一对应，可重复指定")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--api", action="store_true", help="调用硅基流动等 OpenAI 兼容视觉 API")
    args = parser.parse_args()

    devices = args.device or ["/dev/video0", "/dev/video2", "/dev/video4"]
    cameras = args.camera or ["left_arm", "lift", "right_arm"]
    try:
        result = analyze_scene(
            devices=devices,
            cameras=cameras,
            width=args.width,
            height=args.height,
            output=args.output,
            use_api=args.api,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
