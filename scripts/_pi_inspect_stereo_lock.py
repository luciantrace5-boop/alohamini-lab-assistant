#!/usr/bin/env python3
"""打印当前双目锁定点与距离，不发运动。"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from target_range import CACHE_PATH, TMP_PATH, load_latest


def main() -> int:
    subprocess.run(
        [
            "pkill",
            "-f",
            "run_approach_from_here|approach_touch|lab_qa_agent|_pi_stereo_then_reach",
        ],
        check=False,
    )
    out = Path("/tmp/approach_from_here")
    print("files:")
    for p in sorted(out.glob("*"), key=lambda x: x.stat().st_mtime, reverse=True)[:20]:
        print(f"  {p.name} {p.stat().st_mtime:.0f} {p.stat().st_size}")
    for path in (CACHE_PATH, TMP_PATH):
        print(f"\ncache {path} exists={path.exists()}")
    data = load_latest(max_age_s=None) or {}
    keys = (
        "method",
        "stereo_landmark",
        "wrist_depth_m",
        "wrist_distance_m",
        "ray_residual_m",
        "lift_uv",
        "wrist_uv",
        "target_id1_m",
        "q_deg",
        "updated_at",
        "quality",
    )
    print("\nrange_cache:")
    print(json.dumps({k: data.get(k) for k in keys}, ensure_ascii=False, indent=2))
    meta = out / "lock_meta.json"
    if meta.exists():
        print("\nlock_meta:")
        print(meta.read_text(encoding="utf-8")[:2000])
    # annotate summary from last successful lock print if report exists
    rep = out / "approach_report.json"
    if rep.exists():
        print("\napproach_report head:")
        print(rep.read_text(encoding="utf-8")[:1500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
