#!/usr/bin/env bash
# 当前观察位：双目锁定测距 → 判断/执行底盘 → 双目靠近（不重跑 observe）
set -euo pipefail
cd ~/lerobot_alohamini_lite
set -a
# shellcheck disable=SC1090
. ~/.config/alohamini/vision.env
set +a
export PYTHONPATH=.:src
export ACT_STEREO_TARGET="${ACT_STEREO_TARGET:-绿色POWER翘板靠近ON可按区}"
export ACT_PRESS_INTENT="${ACT_PRESS_INTENT:-open}"
export ACT_TOUCH_STAGE=approach
export ACT_USE_STEREO_APPROACH=1
export ACT_ARRIVE_AHEAD_M="${ACT_ARRIVE_AHEAD_M:-0.015}"
export ACT_SEAT_M="${ACT_SEAT_M:-0.010}"
export ACT_NUDGE_M="${ACT_NUDGE_M:-0.015}"
export ACT_PRESS_UP_M="${ACT_PRESS_UP_M:-0}"
export CHASSIS_STEREO_CHECK=1
export APPROACH_TOUCH_CONFIRM=DRIVE_FORWARD
export ACT_REQUIRE_RANGE=1
export CHASSIS_YAW_BIAS_DEG="${CHASSIS_YAW_BIAS_DEG:-0}"
# 外参仍偏时 80mm 过紧；双目同看绿翘板时允许到 120mm（可用环境覆盖）
export ACT_STEREO_MAX_RESIDUAL_M="${ACT_STEREO_MAX_RESIDUAL_M:-0.12}"
# 软门禁默认 25mm，外参偏时与硬门禁对齐
export ACT_STEREO_SOFT_RESIDUAL_M="${ACT_STEREO_SOFT_RESIDUAL_M:-0.12}"
# 无新鲜双目缓存时 skip reach，避免旧 target_range 误判底盘；锁定成功后再由靠近段处理距离
export ACT_SKIP_REACH="${ACT_SKIP_REACH:-1}"
# 强制本轮重测
rm -f /tmp/alohamini_target_range.json \
  "$HOME/.cache/lerobot/target_range.json" 2>/dev/null || true

STAMP=$(date +%Y%m%d_%H%M%S)
OUT=/tmp/lab_stereo_reach_${STAMP}
mkdir -p "$OUT"
LOG="$OUT/run.log"

pgrep -f 'lab_qa_agent[.]py' | xargs -r kill 2>/dev/null || true
pgrep -f 'run_approach_from_here[.]py' | xargs -r kill 2>/dev/null || true
# 底盘 ZMQ 需要 lekiwi（不占 follower 臂）
bash scripts/_pi_start_lekiwi.sh >>"$LOG" 2>&1 || true
sleep 1.0

echo "=== stereo→reach→approach target=$ACT_STEREO_TARGET bias=${CHASSIS_YAW_BIAS_DEG}° $(date +%H:%M:%S) ===" | tee -a "$LOG"
set +e
.venv/bin/python -u - <<'PY' 2>&1 | tee -a "$LOG"
import json
import os
from lab.verbs import run_verb

report = run_verb(
    "打开",
    target=os.environ.get("ACT_STEREO_TARGET", "绿色POWER翘板靠近ON可按区"),
    dry_run=False,
    touch_stage="approach",
    intent="open",
    user_text="帮我打开光纤光源的POWER开关",
)
print("REPORT_JSON=" + json.dumps(report, ensure_ascii=False)[:12000])
raise SystemExit(0 if report.get("ok") else 2)
PY
rc=${PIPESTATUS[0]}
set -e
echo "EXIT:$rc" | tee -a "$LOG"
cp -a /tmp/approach_from_here "$OUT/" 2>/dev/null || true
cp -a /tmp/lift_to_left_view_debug "$OUT/" 2>/dev/null || true
echo "OUT=$OUT"
exit "$rc"
