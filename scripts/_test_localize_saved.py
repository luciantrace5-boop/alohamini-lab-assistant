#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lift_target_observer import localize_stereo_correspondence
from target_range import triangulate_lift_wrist
from visual_approach import claw_to_target
from lerobot.cerebellum.robot_model import AlohaMiniRobotModel
import numpy as np

IN = Path("/tmp/stereo_pair_now")
TARGET = "绿色POWER翘板塑料本体中心"


def main() -> int:
    lift = (IN / "lift_raw.jpg").read_bytes()
    wrist = (IN / "wrist_raw.jpg").read_bytes()
    q = np.asarray(json.loads((IN / "report.json").read_text())["q_deg"], float)
    loc = localize_stereo_correspondence(lift, wrist, TARGET)
    print(json.dumps({
        "found": loc.get("found"),
        "accept": loc.get("accept"),
        "landmark": loc.get("landmark"),
        "lift_uv": loc.get("lift_uv"),
        "wrist_uv": loc.get("wrist_uv"),
        "method": loc.get("method"),
        "verify": {
            k: (loc.get("verify") or {}).get(k)
            for k in ("ok", "skipped", "model", "reason", "on_feature", "elapsed_s")
        },
        "gates": loc.get("gates"),
    }, ensure_ascii=False, indent=2))
    if not loc.get("accept"):
        return 2
    tri = triangulate_lift_wrist(q, loc["lift_uv"], loc["wrist_uv"])
    robot = AlohaMiniRobotModel()
    dist, ahead = claw_to_target(robot, q, tri["target_id1_m"])
    from lift_target_observer import stereo_soft_gates
    g2 = stereo_soft_gates(loc["pair"], residual_m=tri["ray_residual_m"], verify=loc["verify"])
    print(
        f"Z={tri['wrist_depth_m']*1000:.1f} residual={tri['ray_residual_m']*1000:.1f} "
        f"ahead={ahead*1000:.1f} gates2={g2}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
