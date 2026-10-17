#!/usr/bin/env python3
from pathlib import Path

p = Path(__file__).resolve().parent.parent / "test_analytic_ibvs.py"
t = p.read_text(encoding="utf-8")
old = 'LEFT_ARM_PORT = "/dev/ttyACM0"'
new = (
    "LEFT_ARM_PORT = __import__('os').environ.get(\n"
    "    'LEFT_ARM_PORT',\n"
    "    __import__('os').environ.get('ALOHA_LEFT_ARM_PORT', '/dev/ttyACM0'),\n"
    ")"
)
if "environ.get('LEFT_ARM_PORT'" in t or 'environ.get("LEFT_ARM_PORT"' in t:
    print("already_env")
elif old in t:
    p.write_text(t.replace(old, new, 1), encoding="utf-8")
    print("patched")
else:
    raise SystemExit("LEFT_ARM_PORT assignment not found")
