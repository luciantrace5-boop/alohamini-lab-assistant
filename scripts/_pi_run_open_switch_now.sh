#!/usr/bin/env bash
set -euo pipefail
cd ~/lerobot_alohamini_lite
set -a
# shellcheck disable=SC1090
. ~/.config/alohamini/vision.env
set +a
export PYTHONPATH=.:src
export CAMERA_DEVICE=/dev/v4l/by-id/usb-KD-231023-J_Integrated_Webcam_HD-video-index0
export LIFT_CAMERA_DEVICE=/dev/v4l/by-id/usb-ZSKJ-260319-K_Integrated_Webcam_HD-video-index0
export ALOHA_LEFT_ARM_PORT=/dev/am_arm_follower_left
export LEFT_ARM_PORT=/dev/am_arm_follower_left
export ACT_PRESS_INTENT=open
export ACT_STEREO_MODE=lift_geom
export ACT_STEREO_GREEN_SNAP=auto
export ACT_STEREO_ORB_FALLBACK=1
export ACT_WRIST_MOTION_STEREO=0
export ACT_RANGE_PROBE_ID1_DEG=0
export ACT_STEREO_TARGET='绿色POWER翘板靠近ON可按区'
export ACT_REQUIRE_RANGE=1
export ACT_FORCE_TIP_PHASE=1
export ACT_PAUSE_ON_TIP_PHASE=0
export ACT_TIP_UV_ABOVE_PX=35
export ACT_PRESS_UP_M=0
export ACT_NUDGE_M=0.015
export ACT_SEAT_M=0.010
export ACT_FREEZE_LOCKED_TARGET=0
export ACT_CLAW_CLEARANCE_M=0
export ACT_ARRIVE_AHEAD_M=0.015
export ACT_APPROACH_MAX_STEPS=40
export VISION_STEREO_TIMEOUT=120

pkill -f '[c]amera_mjpeg' 2>/dev/null || true
sleep 0.4

echo "=== APPROACH $(date +%H:%M:%S) ==="
if [[ "${ACT_LOCK_ONLY:-0}" == "1" ]]; then
  export ACT_LOCK_ONLY=1
fi
.venv/bin/python -u scripts/run_approach_from_here.py 2>&1 | tee /tmp/press_open_approach.log
ap=${PIPESTATUS[0]}
echo "APPROACH_EXIT:$ap"
if [[ "${ACT_LOCK_ONLY:-0}" == "1" || "${ACT_NO_PRESS:-0}" == "1" ]]; then
  exit "$ap"
fi
if [[ "$ap" -ne 0 ]]; then
  exit "$ap"
fi
echo "=== PRESS $(date +%H:%M:%S) ==="
.venv/bin/python -u scripts/_press_forward_up_now.py 2>&1 | tee /tmp/press_open_nudge.log
echo "PRESS_EXIT:${PIPESTATUS[0]}"
