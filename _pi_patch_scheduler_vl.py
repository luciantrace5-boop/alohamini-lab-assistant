#!/usr/bin/env python3
"""Shim → scripts/_pi_patch_scheduler_vl.py（importlib，不当 __main__）。"""
from __future__ import annotations
import sys
from importlib import util
from pathlib import Path
_TARGET = Path(__file__).resolve().parent / 'scripts/_pi_patch_scheduler_vl.py'
_spec = util.spec_from_file_location(__name__, _TARGET)
if _spec is None or _spec.loader is None:
    raise ImportError(f'无法加载 shim 目标: {_TARGET}')
_mod = util.module_from_spec(_spec)
sys.modules[__name__] = _mod
_spec.loader.exec_module(_mod)
globals().update({k: v for k, v in vars(_mod).items() if k == '__all__' or not k.startswith('_')})
