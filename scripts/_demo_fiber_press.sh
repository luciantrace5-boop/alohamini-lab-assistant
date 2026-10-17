#!/usr/bin/env bash
set -euo pipefail
# 停掉可能抢相机/臂的进程（保留 GUI）
pkill -f '[l]ab_qa_agent.py' 2>/dev/null || true
pkill -f '[l]ift_camera_to_left_view.py' 2>/dev/null || true
pkill -f '[l]erobot.robots.alohamini.lekiwi_host' 2>/dev/null || true
sleep 1.5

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

echo "=== START fiber press demo $(date +%H:%M:%S) ==="
.venv/bin/python -u lab_qa_agent.py --execute '帮我打开一下光纤光源的开关' 2>&1 | tee /tmp/lab_qa_fiber_press.log
echo "EXIT:$?"
echo "=== END $(date +%H:%M:%S) ==="
