#!/usr/bin/env python3
import json
from pathlib import Path

import numpy as np

from lerobot.cerebellum.robot_model import AlohaMiniRobotModel
from visual_approach import claw_to_target

rep = json.loads(Path("/tmp/stereo_diag/report.json").read_text(encoding="utf-8"))
geom = rep.get("geometry") or {}
off = rep.get("official") or {}
print("ok", rep.get("ok"))
print("official_error", off.get("error"))
print("t_lift_mm", round(geom["t_lift_m"] * 1000))
print("t_wrist_mm", round(geom["t_wrist_m"] * 1000))
print("residual_mm", round(geom["residual_mm"], 1))
print("geom_wrist_depth_mm", round(geom["wrist_depth_m"] * 1000))
print("geom_wrist_distance_mm", round(geom["wrist_distance_m"] * 1000))
print("failed_gates", geom.get("failed_gates"))
print("lift_ext", (rep.get("lift_extrinsic") or {}).get("source"))
q = np.asarray(rep["q_deg"], float)
tid = geom["point_id1_m"]
robot = AlohaMiniRobotModel()
dist, ahead = claw_to_target(robot, q, tid)
print("claw_distance_mm", round(dist * 1000))
print("claw_ahead_mm", round(ahead * 1000))
print("target_id1_m", [round(x, 4) for x in tid])
print("wrist_pos_mm", (rep.get("wrist_pose") or {}).get("origin_id1_mm"))
print("q_id1_4", [round(float(x), 2) for x in q[:4]])
print("lift_uv", (rep.get("lift_detection") or {}).get("pixel_center"))
print("wrist_uv", (rep.get("wrist_detection") or {}).get("pixel_center"))
