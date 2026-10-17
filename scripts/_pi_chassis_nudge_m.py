#!/usr/bin/env python3
"""底盘开环前进/后退固定距离（米）。默认 manage_lekiwi=开前关后。"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chassis_forward import chassis_forward  # noqa: E402


def main() -> int:
    delta = float(os.environ.get("CHASSIS_NUDGE_M", "0.030"))
    print(f"chassis_nudge delta={delta*1000:.1f}mm", flush=True)
    out = chassis_forward(delta, manage_lekiwi=True)
    print(json.dumps(out, ensure_ascii=False), flush=True)
    return 0 if out.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
