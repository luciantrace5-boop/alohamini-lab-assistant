#!/usr/bin/env bash
# 从当前位置继续靠近（忽略 tip_dz；多步、爪尖相）
set -euo pipefail
cd ~/lerobot_alohamini_lite
set -a
# shellcheck disable=SC1090
. ~/.config/alohamini/vision.env
set +a
export PYTHONPATH=.:src
export ACT_STEREO_TARGET="${ACT_STEREO_TARGET:-绿色POWER翘板靠近ON可按区}"
export ACT_PRESS_INTENT=open
export ACT_REQUIRE_RANGE=1
export ACT_STEREO_MAX_RESIDUAL_M=0.12
export ACT_STEREO_SOFT_RESIDUAL_M=0.12
export ACT_FORCE_TIP_PHASE=1
export ACT_TIP_GEOM_ID2=0
export ACT_TIP_ID2_BIAS_DEG=0
export ACT_CLAW_CLEARANCE_M=0
export ACT_ARRIVE_AHEAD_M=0.008
export ACT_APPROACH_MAX_STEPS=50
export ACT_APPROACH_MIN_STEP_DEG=2.0

pkill -f 'lerobot.robots.alohamini.lekiwi_host' 2>/dev/null || true
pkill -f 'run_approach_from_here' 2>/dev/null || true
sleep 1
echo "=== continue approach $(date +%H:%M:%S) ==="
.venv/bin/python -u scripts/run_approach_from_here.py
echo "EXIT:$?"
