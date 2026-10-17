#!/usr/bin/env bash
# 纯调度 AI demo：只起 lab_qa_agent，技能顺序由模型决定（非脚本硬编排）。
# 录屏请盯 stdout 里的【AI决策·第N轮】与「回答：」。
set -euo pipefail
cd ~/lerobot_alohamini_lite
set -a
# shellcheck disable=SC1090
. ~/.config/alohamini/vision.env
if [[ -f ~/.config/alohamini/knowledge_v2.env ]]; then
  # shellcheck disable=SC1090
  . ~/.config/alohamini/knowledge_v2.env
fi
set +a
export PYTHONPATH=.:src
export LAB_QA_AUTO_POINT=1
export VISION_API_TIMEOUT=120
export ACT_OBSERVE_MODE=wrist7
export ACT_USE_STEREO_APPROACH=1
export ACT_STEREO_MAX_RESIDUAL_M=0.12
export ACT_STEREO_SOFT_RESIDUAL_M=0.12
export ACT_FORCE_TIP_PHASE=1
export ACT_TIP_GEOM_ID2=0
export ACT_CHASSIS_EXTRA_M=0.05
export ACT_ARRIVE_AHEAD_M=0.012
export ACT_SEAT_M=0.010
export ACT_NUDGE_M=0.015
export ACT_PRESS_UP_M=0
export CHASSIS_STEREO_CHECK=1
export APPROACH_TOUCH_CONFIRM=DRIVE_FORWARD
export ACT_STEREO_TARGET=绿色POWER翘板靠近ON可按区
export ACT_PRESS_INTENT=open
export CHASSIS_YAW_BIAS_DEG=0
export SEARCH_AUTO_CENTER=1

ASK="${1:-帮我打开光纤光源的POWER开关}"
STAMP=$(date +%Y%m%d_%H%M%S)
OUT=/tmp/lab_qa_ai_demo_${STAMP}
mkdir -p "$OUT"
LOG="$OUT/ai.log"

pgrep -f 'lab_qa_agent[.]py' | xargs -r kill 2>/dev/null || true
pgrep -f 'lekiwi_host' | xargs -r kill 2>/dev/null || true
sleep 0.8

echo "=== 纯 AI 调度 demo $(date +%H:%M:%S) ===" | tee "$LOG"
echo "用户原话：$ASK" | tee -a "$LOG"
echo "请录屏；关键看【AI决策·第N轮】与「回答：」" | tee -a "$LOG"
echo "3 秒后交给模型…" | tee -a "$LOG"
sleep 3

set +e
.venv/bin/python -u lab_qa_agent.py --execute --scan "$ASK" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
set -e
echo "EXIT:$rc OUT=$OUT" | tee -a "$LOG"
exit "$rc"
