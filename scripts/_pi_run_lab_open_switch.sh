#!/usr/bin/env bash
# 全流程：问答调度打开光纤开关；底盘前进时对比命令距离与双目 ahead。
set -euo pipefail
cd ~/lerobot_alohamini_lite
set -a
# shellcheck disable=SC1090
. ~/.config/alohamini/vision.env
set +a
export PYTHONPATH=.:src
export LAB_QA_AUTO_POINT=1
export VISION_API_TIMEOUT=120
export ACT_OBSERVE_MODE=level
export ACT_ARRIVE_AHEAD_M=0.015
export ACT_SEAT_M=0.010
export ACT_NUDGE_M=0.015
export ACT_PRESS_UP_M=0
export ACT_USE_STEREO_APPROACH=1
export CHASSIS_STEREO_CHECK=1
export APPROACH_TOUCH_CONFIRM=DRIVE_FORWARD
export ACT_STEREO_TARGET='绿色POWER翘板靠近ON可按区'
export CAMERA_DEVICE=/dev/v4l/by-id/usb-KD-231023-J_Integrated_Webcam_HD-video-index0
export LIFT_CAMERA_DEVICE=/dev/v4l/by-id/usb-ZSKJ-260319-K_Integrated_Webcam_HD-video-index0
export LEFT_ARM_PORT=/dev/am_arm_follower_left
export ALOHA_LEFT_ARM_PORT=/dev/am_arm_follower_left

STAMP=$(date +%Y%m%d_%H%M%S)
OUT=/tmp/lab_open_switch_${STAMP}
mkdir -p "$OUT"
LOG="$OUT/full.log"

bash scripts/_pi_start_lekiwi.sh 2>&1 | tee "$OUT/lekiwi_boot.log"

echo "=== LAB_ASK $(date +%H:%M:%S) ===" | tee "$LOG"
set +e
bash scripts/lab_ask.sh --execute --scan '你能帮我找一下光纤光源的开关并帮我打开它吗？' 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
set -e
echo "LAB_ASK_EXIT:$rc" | tee -a "$LOG"

cp -a /tmp/chassis_stereo_compare.json "$OUT/" 2>/dev/null || true
cp -a /tmp/approach_touch_plan.json "$OUT/" 2>/dev/null || true
cp -a /tmp/lab_verb_plan.json "$OUT/" 2>/dev/null || true
cp -a /tmp/approach_from_here "$OUT/approach_from_here" 2>/dev/null || true
cp -a /tmp/press_from_here "$OUT/press_from_here" 2>/dev/null || true

if [[ -f /tmp/chassis_stereo_compare.json ]]; then
  echo "=== chassis_stereo_compare ===" | tee -a "$LOG"
  cat /tmp/chassis_stereo_compare.json | tee -a "$LOG"
else
  echo "=== 本次未产生底盘双目对比（可能未前进或复测失败）===" | tee -a "$LOG"
fi
echo "OUT=$OUT"
exit "$rc"
