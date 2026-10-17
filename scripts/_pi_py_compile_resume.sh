#!/usr/bin/env bash
set -euo pipefail
cd ~/lerobot_alohamini_lite
.venv/bin/python -m py_compile lab_qa_agent.py scripts/_pi_clear_arm_home.py
echo COMPILE_OK
