#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PI_PYTHON="${HOME}/miniconda3/envs/alohamini/bin/python"
if [[ ! -x "${PI_PYTHON}" ]]; then
  printf 'Python environment not found: %s\n' "${PI_PYTHON}" >&2
  exit 1
fi

cd "${PROJECT_DIR}"
export PYTHONPATH="${PROJECT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "${PI_PYTHON}" "${PROJECT_DIR}/examples/alohamini/robot_gui.py" "$@"
