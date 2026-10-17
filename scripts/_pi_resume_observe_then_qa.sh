#!/usr/bin/env bash
# 从当前位置：水平观察位（腕相机看到目标）→ 交回 AI 调度继续打开开关。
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
export ACT_ARRIVE_AHEAD_M="${ACT_ARRIVE_AHEAD_M:-0.015}"
export ACT_SEAT_M="${ACT_SEAT_M:-0.010}"
export ACT_NUDGE_M="${ACT_NUDGE_M:-0.015}"
export ACT_PRESS_UP_M="${ACT_PRESS_UP_M:-0}"
export ACT_USE_STEREO_APPROACH=1
export CHASSIS_STEREO_CHECK=1
export APPROACH_TOUCH_CONFIRM=DRIVE_FORWARD
export ACT_STEREO_TARGET="${ACT_STEREO_TARGET:-绿色POWER翘板靠近ON可按区}"
export CAMERA_DEVICE="${CAMERA_DEVICE:-/dev/v4l/by-id/usb-KD-231023-J_Integrated_Webcam_HD-video-index0}"
export LIFT_CAMERA_DEVICE="${LIFT_CAMERA_DEVICE:-/dev/v4l/by-id/usb-ZSKJ-260319-K_Integrated_Webcam_HD-video-index0}"
export LEFT_ARM_PORT="${LEFT_ARM_PORT:-/dev/am_arm_follower_left}"
export ALOHA_LEFT_ARM_PORT="${ALOHA_LEFT_ARM_PORT:-/dev/am_arm_follower_left}"

PARENT="${1:-光纤光源}"
ASK="${2:-帮我打开光纤光源的POWER开关}"

STAMP=$(date +%Y%m%d_%H%M%S)
OUT=/tmp/lab_resume_observe_${STAMP}
mkdir -p "$OUT"
LOG="$OUT/resume.log"

# 释放可能占串口的旧进程；观察段会自己停 lekiwi，act 前 verbs 可能再起底盘
pgrep -f 'lab_qa_agent[.]py' | xargs -r kill 2>/dev/null || true
pgrep -f 'lift_camera_to_left_view[.]py' | xargs -r kill 2>/dev/null || true
pgrep -f 'lekiwi_host' | xargs -r kill 2>/dev/null || true
sleep 1.0

echo "=== RESUME cool→(optional clear)→observe→QA parent=$PARENT ask=$ASK $(date +%H:%M:%S) ===" | tee "$LOG"
set +e
# ID2 过热时先冷却，再动臂（否则 move_coordinated 会直接拒动）
.venv/bin/python -u scripts/_pi_wait_id2_cool.py 2>&1 | tee -a "$LOG"
cool_rc=${PIPESTATUS[0]}
if [[ "$cool_rc" -ne 0 ]]; then
  echo "COOL_EXIT:$cool_rc" | tee -a "$LOG"
  exit "$cool_rc"
fi
# 清臂失败不阻断：高温后姿态可能已让开升降台，直接观察
.venv/bin/python -u scripts/_pi_clear_arm_home.py 2>&1 | tee -a "$LOG"
clear_rc=${PIPESTATUS[0]}
echo "CLEAR_ARM_EXIT:$clear_rc" | tee -a "$LOG"
sleep 0.8
.venv/bin/python -u lab_qa_agent.py --execute \
  --run-observe-then-resume "$PARENT" \
  "$ASK" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
set -e
echo "RESUME_EXIT:$rc" | tee -a "$LOG"

cp -a /tmp/lift_to_left_view_debug "$OUT/lift_to_left_view_debug" 2>/dev/null || true
cp -a /tmp/chassis_stereo_compare.json "$OUT/" 2>/dev/null || true
cp -a /tmp/approach_touch_plan.json "$OUT/" 2>/dev/null || true
cp -a /tmp/lab_verb_plan.json "$OUT/" 2>/dev/null || true
echo "OUT=$OUT"
exit "$rc"
