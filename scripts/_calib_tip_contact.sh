#!/usr/bin/env bash
# Keep tip near contact; calibrate ahead bias.
# Usage: bash scripts/_calib_tip_contact.sh [true_ahead_mm]
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
TRUE_MM="${1:-1.5}"
exec .venv/bin/python scripts/calib_tip_contact.py --true-ahead-mm "$TRUE_MM"
