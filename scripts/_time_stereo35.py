#!/usr/bin/env python3
import time
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lift_target_observer import (
    _compress_jpeg_for_vlm,
    _normalize_stereo_pair,
    _vision_request_stereo_pair,
)

IN = Path("/tmp/stereo_pair_now")
TARGET = "绿色POWER翘板塑料本体中心"


def main() -> int:
    lift = (IN / "lift_raw.jpg").read_bytes()
    wrist = (IN / "wrist_raw.jpg").read_bytes()
    ls = _compress_jpeg_for_vlm(lift)
    ws = _compress_jpeg_for_vlm(wrist)
    print(f"bytes raw={len(lift)}/{len(wrist)} compressed={len(ls)}/{len(ws)}")
    t0 = time.time()
    raw = _vision_request_stereo_pair(lift, wrist, TARGET)
    pair = _normalize_stereo_pair(raw, 640, 480, 640, 480)
    dt = time.time() - t0
    print(
        f"{dt:.1f}s found={pair.get('found')} landmark={pair.get('landmark')!r}"
    )
    print("uv", pair["lift"].get("pixel_center"), pair["wrist"].get("pixel_center"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
