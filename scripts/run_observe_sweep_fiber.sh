#!/bin/bash
# 单独测靠后扫视观察：找光纤光源（或开关）
set -euo pipefail
ROOT=/mnt/sda2/embodied_intelligence/AlohaMini_7-20_deployable_project/lerobot_alohamini_lite
cd "$ROOT"
source ~/.config/alohamini/vision.env
export PYTHONPATH=.:src
export VISION_API_TIMEOUT=120
# 停掉可能占串口的进程（用精确模式，避免误杀本脚本）
pgrep -f 'lab_qa_agent[.]py' | xargs -r kill 2>/dev/null || true
pgrep -f 'lift_camera_to_left_view[.]py' | xargs -r kill 2>/dev/null || true
pgrep -f 'lekiwi_host' | xargs -r kill 2>/dev/null || true
sleep 1.2
TARGET="${1:-光纤光源}"
echo "TEST observe sweep target=$TARGET"
.venv/bin/python -u lift_camera_to_left_view.py "$TARGET" \
  --execute --auto-confirm \
  --stage observe \
  --observe-mode level \
  --observe-sweep-step-deg 8 \
  --return-holding \
  2>&1 | tee /tmp/observe_sweep_fiber.log
echo EXIT:$?
