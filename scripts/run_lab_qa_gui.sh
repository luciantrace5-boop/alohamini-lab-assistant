#!/usr/bin/env bash
# 启动实验台问答 Web 控制台
# 用法：
#   bash scripts/run_lab_qa_gui.sh
#   bash scripts/run_lab_qa_gui.sh --port 8765
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if [[ -f "${HOME}/.config/alohamini/vision.env" ]]; then
  # shellcheck disable=SC1090
  source "${HOME}/.config/alohamini/vision.env"
fi
if [[ -f "${HOME}/.config/alohamini/knowledge_v2.env" ]]; then
  # shellcheck disable=SC1090
  source "${HOME}/.config/alohamini/knowledge_v2.env"
fi
export PYTHONPATH=.:src
export LAB_QA_AUTO_POINT="${LAB_QA_AUTO_POINT:-1}"
export VISION_API_TIMEOUT="${VISION_API_TIMEOUT:-120}"
exec .venv/bin/python -u lab_qa_gui.py "$@"
