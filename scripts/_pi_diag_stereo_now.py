#!/usr/bin/env python3
"""用刚抓的 lift/wrist raw 做一次双目锁定诊断（不动臂）。"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from lift_target_observer import localize_stereo_correspondence
from raise_and_wave_left_arm import LeftArmInterface
from target_range import triangulate_lift_wrist
from test_analytic_ibvs import LEFT_ARM_PORT

OUT = Path("/tmp/approach_from_here")
TARGET = os.environ.get("ACT_STEREO_TARGET", "绿色POWER翘板靠近ON可按区")


def main() -> int:
    lift = (OUT / "lift_raw.jpg").read_bytes()
    wrist = (OUT / "wrist_raw.jpg").read_bytes()
    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    arm.connect()
    try:
        q = arm.get_joint_positions().astype(float)
    finally:
        try:
            arm.bus.disconnect(disable_torque=False)
        except Exception:
            pass
    print("q", [round(float(x), 2) for x in q], flush=True)
    loc = localize_stereo_correspondence(
        lift, wrist, TARGET, lift_wh=(640, 480), wrist_wh=(640, 480)
    )
    pair = loc.get("pair") or {}
    print(
        json.dumps(
            {
                "accept": loc.get("accept"),
                "found": loc.get("found"),
                "lift_uv": loc.get("lift_uv"),
                "wrist_uv": loc.get("wrist_uv"),
                "aim_policy": loc.get("aim_policy") or pair.get("aim_policy"),
                "gates": loc.get("gates"),
                "lift": {
                    k: (pair.get("lift") or {}).get(k)
                    for k in ("found", "pixel_center", "bbox_px", "point_source", "reason")
                },
                "wrist": {
                    k: (pair.get("wrist") or {}).get(k)
                    for k in ("found", "pixel_center", "bbox_px", "point_source", "reason")
                },
                "match": pair.get("lift_to_wrist_match"),
                "green": pair.get("wrist_green_align") or pair.get("green_snap"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    if loc.get("lift_uv") and loc.get("wrist_uv"):
        try:
            tri = triangulate_lift_wrist(q, loc["lift_uv"], loc["wrist_uv"])
            print("TRI_OK", json.dumps({k: tri.get(k) for k in (
                "wrist_depth_m", "ray_residual_m", "target_id1_m", "t_lift_m", "t_wrist_m"
            )}, ensure_ascii=False), flush=True)
        except Exception as exc:
            print(f"TRI_FAIL {exc}", flush=True)
            # 也打印无门禁的裸交会若有内部函数
    return 0 if loc.get("accept") else 2


if __name__ == "__main__":
    raise SystemExit(main())
