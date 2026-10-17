#!/usr/bin/env python3
"""Shim → tools/diag/validate_analytic_jacobian.py（importlib 加载，不会当 __main__ 跑）。"""
from __future__ import annotations

import sys
from importlib import util
from pathlib import Path

_TARGET = Path(__file__).resolve().parent / "tools/diag/validate_analytic_jacobian.py"
_spec = util.spec_from_file_location(__name__, _TARGET)
if _spec is None or _spec.loader is None:
    raise ImportError(f"无法加载 shim 目标: {_TARGET}")
_mod = util.module_from_spec(_spec)
sys.modules[__name__] = _mod
_spec.loader.exec_module(_mod)
globals().update({k: v for k, v in vars(_mod).items() if k == "__all__" or not k.startswith("_")})
