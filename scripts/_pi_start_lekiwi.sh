#!/usr/bin/env bash
set -euo pipefail
cd ~/lerobot_alohamini_lite
export PYTHONPATH=.:src
# 底盘用 lekiwi：禁止启动时把升降柱撞底归零（高度只由 adjust_view 相对挪）
export LEKIWI_HOME_LIFT="${LEKIWI_HOME_LIFT:-0}"
pkill -f 'lerobot.robots.alohamini.lekiwi_host' 2>/dev/null || true
sleep 1
nohup bash -c "export LEKIWI_HOME_LIFT=${LEKIWI_HOME_LIFT}; printf '\n' | .venv/bin/python -u -m lerobot.robots.alohamini.lekiwi_host --robot_model alohamini2lite --no_follower" \
  > /tmp/lekiwi_host_search.log 2>&1 &
echo "PID=$!"
sleep 7
tail -n 30 /tmp/lekiwi_host_search.log
pgrep -af lekiwi_host | head || true
