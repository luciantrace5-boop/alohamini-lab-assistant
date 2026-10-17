#!/usr/bin/env bash
set -eu
source ~/miniconda3/etc/profile.d/conda.sh
conda activate alohamini
cd ~/lerobot_alohamini_lite
set -a
. ~/.config/alohamini/vision.env
set +a
export PYTHONPATH=.:src
export CAMERA_DEVICE=/dev/video2
export LIFT_CAMERA_DEVICE=/dev/video0
export ALOHA_LEFT_ARM_PORT=/dev/am_arm_follower_left
export VISION_API_TIMEOUT=120
export VISION_STEREO_TIMEOUT=150
export ACT_REQUIRE_RANGE=1
export ACT_STEREO_VERIFY=0
export ACT_TIP_UV_ABOVE_PX=35
export ACT_PRESS_UP_M=0.025
export ACT_NUDGE_M=0.015
export ACT_APPROACH_MAX_STEPS=28
export ACT_FORCE_TIP_PHASE=1
export ACT_PAUSE_ON_TIP_PHASE=0
export ACT_WRIST_MOTION_STEREO=0
export ACT_RANGE_PROBE_ID1_DEG=0
export ACT_PRESS_INTENT=open
export ACT_STEREO_TARGET=绿色POWER翘板靠近ON可按区

pkill -f '[c]amera_mjpeg' 2>/dev/null || true
pkill -f '[l]ab_qa_agent' 2>/dev/null || true
pkill -f '[l]ekiwi_host' 2>/dev/null || true
sleep 1

echo === APPROACH open/ON ===
python -u scripts/run_approach_from_here.py 2>&1 | tee /tmp/press_open_approach.log
ap_rc=${PIPESTATUS[0]}
echo APPROACH_EXIT:$ap_rc
if [ $ap_rc -ne 0 ]; then exit $ap_rc; fi

echo === PRESS open/ON ===
python -u scripts/_press_forward_up_now.py 2>&1 | tee /tmp/press_open_nudge.log
echo PRESS_EXIT:${PIPESTATUS[0]}
