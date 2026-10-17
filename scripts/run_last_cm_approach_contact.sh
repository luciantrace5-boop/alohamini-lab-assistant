#!/usr/bin/env bash
# 只测最后几厘米：视觉饲进(approach) + 电流贴合 + 短按。不做观察扫视/底盘。
# ID3 单步后撤 > ACT_ID3_BACK_ABORT_DEG 会急停并打印诊断。
set -euo pipefail
ROOT=/mnt/sda2/embodied_intelligence/AlohaMini_7-20_deployable_project/lerobot_alohamini_lite
cd "$ROOT"
source ~/.config/alohamini/vision.env
export PYTHONPATH=.:src
export ACT_SKIP_REACH=1
# 不要跳过 touch：就是要测饲进
unset ACT_SKIP_TOUCH || true
export ACT_TOUCH_STAGE=approach
export ACT_OBSERVE_MODE=project
export ACT_APPROACH_MAX_STEPS=28
export ACT_APPROACH_MIN_STEP_DEG=1.5
# 爪尖相：饲进跟光轴；短按前会 close_gripper
unset ACT_TIP_AIM_FROM_MODEL || true
export ACT_TIP_UV_BIAS_PX=50
export ACT_TIP_LOCK_ID1=1
export ACT_TIP_ALIGN_TOL_M=0.008
export ACT_PRESS_UP_M=0.002
export ACT_ID3_BACK_ABORT_DEG=3.0
export ACT_CONTACT_MAX_STEPS=40
export VISION_API_TIMEOUT=120

pkill -f '[c]amera_mjpeg_server' 2>/dev/null || true
pkill -f '[l]ab_qa_agent.py' 2>/dev/null || true
pkill -f '[l]ift_camera_to_left_view.py' 2>/dev/null || true
pkill -f '[l]erobot.robots.alohamini.lekiwi_host' 2>/dev/null || true
sleep 1

TARGET="${1:-光纤光源开关}"
echo "=== last-cm approach+contact target=$TARGET $(date +%H:%M:%S) ==="
echo "min_step=${ACT_APPROACH_MIN_STEP_DEG}° max_steps=${ACT_APPROACH_MAX_STEPS} ID3_back_abort=${ACT_ID3_BACK_ABORT_DEG}°"
.venv/bin/python -u -c "
import os, json
from lab.verbs import run_verb
r = run_verb('按', target='$TARGET', dry_run=False, touch_stage=os.environ.get('ACT_TOUCH_STAGE') or 'both')
print(json.dumps(r, ensure_ascii=False, indent=2))
raise SystemExit(0 if r.get('ok') else 2)
" 2>&1 | tee /tmp/lab_last_cm.log
echo "EXIT:${PIPESTATUS[0]}"
