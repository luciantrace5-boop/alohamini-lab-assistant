#!/usr/bin/env bash
# Shim → scripts/lift_to_left_handoff.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$ROOT/scripts/lift_to_left_handoff.sh" "$@"
