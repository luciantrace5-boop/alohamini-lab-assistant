#!/usr/bin/env bash
# Shim → scripts/_calib_tip_contact.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$ROOT/scripts/_calib_tip_contact.sh" "$@"
