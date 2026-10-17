#!/usr/bin/env bash
# Shim → scripts/_pi_run_open_switch_now.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$ROOT/scripts/_pi_run_open_switch_now.sh" "$@"
