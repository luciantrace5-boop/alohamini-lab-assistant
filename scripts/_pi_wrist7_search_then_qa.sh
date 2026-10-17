#!/usr/bin/env bash
# 当前位置：抬 ID4 → 扫 ID7（招手）→ 看到即停轻饲进 → 交回 AI
set -euo pipefail
cd ~/lerobot_alohamini_lite
set -a
# shellcheck disable=SC1090
. ~/.config/alohamini/vision.env
set +a
export PYTHONPATH=.:src
export LAB_QA_AUTO_POINT=1
export VISION_API_TIMEOUT=120
export ACT_OBSERVE_MODE=wrist7
export ACT_SKIP_LIFT_DETECT=1
export ACT_ARRIVE_AHEAD_M="${ACT_ARRIVE_AHEAD_M:-0.015}"
export ACT_SEAT_M="${ACT_SEAT_M:-0.010}"
export ACT_NUDGE_M="${ACT_NUDGE_M:-0.015}"
export ACT_PRESS_UP_M="${ACT_PRESS_UP_M:-0}"
export ACT_USE_STEREO_APPROACH=1
export CHASSIS_STEREO_CHECK=1
export APPROACH_TOUCH_CONFIRM=DRIVE_FORWARD
export ACT_STEREO_TARGET="${ACT_STEREO_TARGET:-绿色POWER翘板靠近ON可按区}"

PARENT="${1:-光纤光源}"
ASK="${2:-帮我打开光纤光源的POWER开关}"
STAMP=$(date +%Y%m%d_%H%M%S)
OUT=/tmp/lab_wrist7_${STAMP}
mkdir -p "$OUT"
LOG="$OUT/run.log"

pgrep -f 'lab_qa_agent[.]py' | xargs -r kill 2>/dev/null || true
pgrep -f 'lift_camera_to_left_view[.]py' | xargs -r kill 2>/dev/null || true
sleep 0.8

echo "=== WRIST7 observe→QA parent=$PARENT $(date +%H:%M:%S) ===" | tee "$LOG"
set +e
.venv/bin/python -u lab_qa_agent.py --execute \
  --run-observe-then-resume "$PARENT" \
  "$ASK" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
set -e
echo "EXIT:$rc" | tee -a "$LOG"
cp -a /tmp/lift_to_left_view_debug "$OUT/" 2>/dev/null || true
echo "OUT=$OUT"
exit "$rc"
