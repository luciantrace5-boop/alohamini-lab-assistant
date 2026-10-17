#!/usr/bin/env bash
set -euo pipefail
CACHE="$HOME/.cache/lerobot"
CFG="$HOME/.config/alohamini"

cp -a "$CACHE/hand_eye_calibration.npz" "$CACHE/hand_eye_calibration_z80_undone_20261013.npz"
cp -a "$CACHE/hand_eye_calibration_z70_backup.npz" "$CACHE/hand_eye_calibration.npz"
cp -a "$CACHE/lift_camera_intrinsics_backup_20261013.npz" "$CACHE/lift_camera_intrinsics.npz"
cp -a "$HOME/calib_bak_run_20261012_201748/lift_camera_base_calibration.json" \
  "$CFG/lift_camera_base_calibration.json"

cd "$HOME/lerobot_alohamini_lite"
export PYTHONPATH=.:src
.venv/bin/python - <<'PY'
import json
from pathlib import Path

import numpy as np

home = Path.home()
hand = np.load(home / ".cache/lerobot/hand_eye_calibration.npz")
T = np.asarray(hand["T_cam2ee"], float)
print("handeye_t_mm", (T[:3, 3] * 1000).round(2).tolist())
if "T_ee2cam" in hand.files:
    Te = np.asarray(hand["T_ee2cam"], float)
    print("T_ee2cam_t_mm", (Te[:3, 3] * 1000).round(2).tolist())
    print("inv_match", np.allclose(np.linalg.inv(T), Te, atol=1e-9))
K = np.asarray(np.load(home / ".cache/lerobot/lift_camera_intrinsics.npz")["K"], float)
print("lift_K", [round(float(x), 1) for x in (K[0, 0], K[1, 1], K[0, 2], K[1, 2])])
base = json.loads((home / ".config/alohamini/lift_camera_base_calibration.json").read_text())
Tb = np.asarray(base["T_base_lift_camera"], float)
print("lift_base_t_mm", (Tb[:3, 3] * 1000).round(1).tolist(), "rms", base.get("stereo_rms_px"))
assert abs(float(T[2, 3]) - 0.070) < 1e-9, T[:3, 3]
assert abs(float(K[0, 0]) - 405.1) < 1.0
assert abs(float(Tb[0, 3]) - 0.1014) < 0.002
print("OK reverted")
PY
