#!/usr/bin/env python3
from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

mods = [
    "lab_qa_agent",
    "visual_approach",
    "target_range",
    "approach_touch",
    "lift_camera_to_left_view",
    "lift_target_observer",
    "lift_axis_nudge",
    "lab.lift_axis_nudge",
    "lab.verbs",
    "calib_tip_contact",
    "calibrate_lift_dual_camera",
    "calibrate_lift_workspace",
]
failed = 0
for m in mods:
    try:
        importlib.import_module(m)
        print("OK", m)
    except Exception as e:
        failed += 1
        print("FAIL", m, type(e).__name__, str(e)[:160])

for rel in [
    "lab/lift_axis_nudge.py",
    "scripts/calib_tip_contact.py",
    "calib/calibrate_lift_dual_camera.py",
    "calib/calibrate_lift_workspace.py",
    "scripts/_pi_patch_scheduler_vl.py",
    "scripts/lift_to_left_handoff.sh",
    "left_arm_safe_limits.json",
]:
    print(("OK" if (ROOT / rel).is_file() else "MISS"), rel)

text = (ROOT / "scripts/lift_to_left_handoff.sh").read_text(encoding="utf-8")
print("handoff_has_parent_root", 'SCRIPT_DIR="$(cd "${_HERE}/.." && pwd)"' in text)
raise SystemExit(1 if failed else 0)
