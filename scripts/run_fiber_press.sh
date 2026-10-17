#!/bin/bash
# 真机：打开光纤光源开关（底盘已就位，跳过 reach）
set -euo pipefail
ROOT=/mnt/sda2/embodied_intelligence/AlohaMini_7-20_deployable_project/lerobot_alohamini_lite
cd "$ROOT"
source ~/.config/alohamini/vision.env
export PYTHONPATH=.:src
export LAB_QA_AUTO_POINT=1
export ACT_SKIP_REACH=1
export ACT_AUTO_LIFT=0
export ACT_TOUCH_STAGE=both
export ACT_OBSERVE_MODE=level
export VISION_API_TIMEOUT=120
pkill -f 'lab_qa_agent.py' 2>/dev/null || true
pkill -f 'lift_camera_to_left_view.py' 2>/dev/null || true
pkill -f 'lerobot.robots.alohamini.lekiwi_host' 2>/dev/null || true
sleep 1.5
.venv/bin/python -u lab_qa_agent.py --execute '帮我打开一下光纤光源的开关' 2>&1 | tee /tmp/lab_qa_fiber_press.log
echo EXIT:$?
