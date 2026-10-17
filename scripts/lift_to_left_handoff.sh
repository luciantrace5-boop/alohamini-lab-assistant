#!/usr/bin/env bash
# 一键：升降台识别 -> 观察位运动 -> 左腕复核（扭矩保持，复核后选 NEXT/RELEASE）。
# 需要靠近位时在提示处输入 NEXT，或启动时追加 --stage both
set -euo pipefail
_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_DIR="$(cd "${_HERE}/.." && pwd)"
source "$HOME/.config/alohamini/vision.env"
cd "$SCRIPT_DIR"
PYTHONPATH=src .venv/bin/python lift_camera_to_left_view.py "$@" --execute --auto-confirm --stage observe
