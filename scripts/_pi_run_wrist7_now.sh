#!/usr/bin/env bash
set -euo pipefail
cd ~/lerobot_alohamini_lite
sed -i 's/\r$//' scripts/_pi_wrist7_search_then_qa.sh 2>/dev/null || true
chmod +x scripts/_pi_wrist7_search_then_qa.sh
.venv/bin/python -m py_compile lift_camera_to_left_view.py lab_qa_agent.py
export ACT_SKIP_LIFT_DETECT=1
export ACT_OBSERVE_MODE=wrist7
bash scripts/_pi_wrist7_search_then_qa.sh "光纤光源" "帮我打开光纤光源的POWER开关"
