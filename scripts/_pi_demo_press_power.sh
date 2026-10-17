#!/usr/bin/env bash
# Demo：先底盘+升降 search 找到光纤光源 → 居中/偏置 → 腕观察 → 靠近短按 POWER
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
export ACT_SKIP_LIFT_DETECT=0
export ACT_ARRIVE_AHEAD_M="${ACT_ARRIVE_AHEAD_M:-0.012}"
export ACT_SEAT_M="${ACT_SEAT_M:-0.010}"
export ACT_NUDGE_M="${ACT_NUDGE_M:-0.015}"
export ACT_PRESS_UP_M="${ACT_PRESS_UP_M:-0}"
export ACT_USE_STEREO_APPROACH=1
export ACT_STEREO_MAX_RESIDUAL_M="${ACT_STEREO_MAX_RESIDUAL_M:-0.12}"
export ACT_STEREO_SOFT_RESIDUAL_M="${ACT_STEREO_SOFT_RESIDUAL_M:-0.12}"
export ACT_FORCE_TIP_PHASE=1
export ACT_TIP_GEOM_ID2=0
export ACT_TIP_ID2_BIAS_DEG=0
export ACT_CHASSIS_EXTRA_M="${ACT_CHASSIS_EXTRA_M:-0.05}"
export CHASSIS_STEREO_CHECK=1
export APPROACH_TOUCH_CONFIRM=DRIVE_FORWARD
export ACT_STEREO_TARGET="${ACT_STEREO_TARGET:-绿色POWER翘板靠近ON可按区}"
export ACT_PRESS_INTENT=open
export CHASSIS_YAW_BIAS_DEG="${CHASSIS_YAW_BIAS_DEG:-0}"
export SEARCH_AUTO_CENTER=1

ASK="${1:-帮我打开光纤光源的POWER开关}"
STAMP=$(date +%Y%m%d_%H%M%S)
OUT=/tmp/lab_demo_press_${STAMP}
mkdir -p "$OUT"
LOG="$OUT/demo.log"

pgrep -f 'lab_qa_agent[.]py' | xargs -r kill 2>/dev/null || true
pgrep -f 'lift_camera_to_left_view[.]py' | xargs -r kill 2>/dev/null || true
pgrep -f 'identify_gravity' | xargs -r kill 2>/dev/null || true
pgrep -f 'lekiwi_host' | xargs -r kill 2>/dev/null || true
sleep 1.0

echo "=== DEMO press POWER (search-first) $(date +%H:%M:%S) ===" | tee "$LOG"
echo "顺序：清臂 → 底盘+升降 search → 居中/偏置 → 观察 → 靠近短按" | tee -a "$LOG"
echo "录制：3 秒后开始" | tee -a "$LOG"
sleep 3

set +e
.venv/bin/python -u scripts/_pi_wait_id2_cool.py 2>&1 | tee -a "$LOG"
.venv/bin/python -u scripts/_pi_clear_arm_home.py 2>&1 | tee -a "$LOG"
echo "CLEAR_DONE $(date +%H:%M:%S)" | tee -a "$LOG"
sleep 0.8

# 关键：不要 --run-observe-then-resume（那会跳过底盘、先腕扫）
# --scan 允许 search；「帮我打开…」触发先找再开
.venv/bin/python -u lab_qa_agent.py --execute --scan \
  "$ASK" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
set -e
echo "DEMO_EXIT:$rc $(date +%H:%M:%S)" | tee -a "$LOG"

cp -a /tmp/lift_to_left_view_debug "$OUT/" 2>/dev/null || true
cp -a /tmp/approach_from_here "$OUT/approach_from_here" 2>/dev/null || true
cp -a /tmp/chassis_stereo_compare.json "$OUT/" 2>/dev/null || true
cp -a /tmp/lab_verb_plan.json "$OUT/" 2>/dev/null || true
echo "OUT=$OUT" | tee -a "$LOG"
exit "$rc"
