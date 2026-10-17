#!/usr/bin/env python3
"""对比双目定位模型耗时（用已保存 raw 图）。"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lift_target_observer import _vision_request_stereo_pair, _normalize_stereo_pair

IN = Path("/tmp/stereo_pair_now")
TARGET = "绿色POWER翘板塑料本体中心"
MODELS = [
    "Qwen/Qwen3-VL-8B-Instruct",
    "Qwen/Qwen3.5-35B-A3B",
    "Qwen/Qwen3-VL-30B-A3B-Instruct",
]


def main() -> int:
    lift = (IN / "lift_raw.jpg").read_bytes()
    wrist = (IN / "wrist_raw.jpg").read_bytes()
    for model in MODELS:
        os.environ["VISION_STEREO_MODEL"] = model
        os.environ["VISION_STEREO_DETAIL"] = os.environ.get("BENCH_DETAIL", "low")
        os.environ["VISION_STEREO_TIMEOUT"] = "90"
        print(f"\n=== {model} detail={os.environ['VISION_STEREO_DETAIL']} ===", flush=True)
        t0 = time.time()
        try:
            raw = _vision_request_stereo_pair(lift, wrist, TARGET)
            pair = _normalize_stereo_pair(raw, 640, 480, 640, 480)
            dt = time.time() - t0
            print(
                f"OK {dt:.1f}s found={pair.get('found')} "
                f"landmark={pair.get('landmark')!r} "
                f"lift={pair['lift'].get('pixel_center')} wrist={pair['wrist'].get('pixel_center')}",
                flush=True,
            )
        except Exception as exc:
            dt = time.time() - t0
            print(f"FAIL {dt:.1f}s {exc}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
