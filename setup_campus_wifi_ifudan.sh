#!/usr/bin/env bash
# Shim → scripts/setup_campus_wifi_ifudan.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$ROOT/scripts/setup_campus_wifi_ifudan.sh" "$@"
