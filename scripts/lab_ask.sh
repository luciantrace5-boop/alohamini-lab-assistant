#!/usr/bin/env bash
# 命令行一问一答（日志打到终端）
# 用法：
#   bash scripts/lab_ask.sh '画面里有没有光纤光源？'
#   bash scripts/lab_ask.sh --execute --scan '打开光纤光源开关'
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
exec .venv/bin/python -u lab_qa_agent.py "$@"
