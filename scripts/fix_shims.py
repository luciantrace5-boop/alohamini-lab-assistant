#!/usr/bin/env python3
"""修复危险 shim，并把被 import 的演示模块移回根目录。"""
from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path("/mnt/sda2/embodied_intelligence/AlohaMini_7-20_deployable_project/lerobot_alohamini_lite")

# 这些被其它模块 import，必须留在根目录（或提供 importlib 安全 shim）
MUST_ROOT = [
    "wave_left_arm_humanlike.py",
    "wave_left_arm.py",
]

SAFE_SHIM_TEMPLATE = r'''#!/usr/bin/env python3
"""Shim → RELPATH（importlib 加载，不会当 __main__ 跑）。"""
from __future__ import annotations

import sys
from importlib import util
from pathlib import Path

_TARGET = Path(__file__).resolve().parent / "RELPATH"
_spec = util.spec_from_file_location(__name__, _TARGET)
if _spec is None or _spec.loader is None:
    raise ImportError(f"无法加载 shim 目标: {_TARGET}")
_mod = util.module_from_spec(_spec)
sys.modules[__name__] = _mod
_spec.loader.exec_module(_mod)
globals().update({k: v for k, v in vars(_mod).items() if k == "__all__" or not k.startswith("_")})
'''


def restore_must_root() -> None:
    for name in MUST_ROOT:
        dest = ROOT / name
        candidates = [
            ROOT / "tools" / "demos" / name,
            ROOT / "tools" / "diag" / name,
            ROOT / "calib" / name,
        ]
        src = next((p for p in candidates if p.exists()), None)
        if src is None:
            print("missing", name)
            continue
        if dest.exists() and "Shim" in dest.read_text(encoding="utf-8", errors="ignore")[:80]:
            dest.unlink()
        if not dest.exists():
            shutil.move(str(src), str(dest))
            print("restore", name)
        else:
            print("keep root", name)


def rewrite_shims() -> None:
    for shim in ROOT.glob("*.py"):
        text = shim.read_text(encoding="utf-8", errors="ignore")
        if "runpy.run_path" not in text and "importlib" not in text[:300]:
            if "Shim →" not in text[:120]:
                continue
        if "runpy.run_path" not in text:
            continue
        marker = "parent / "
        if marker not in text:
            continue
        try:
            rel = text.split(marker, 1)[1].split("\n", 1)[0].strip()
            if rel[0] in "'\"":
                rel = rel[1:]
            if rel[-1] in "'\"":
                rel = rel[:-1]
            if rel.endswith(")"):
                rel = rel[:-1]
        except Exception as exc:
            print("skip parse", shim.name, exc)
            continue
        if shim.name in MUST_ROOT:
            print("skip must-root shim", shim.name)
            continue
        target = ROOT / rel
        if not target.exists():
            print("missing target for", shim.name, rel)
            continue
        shim.write_text(SAFE_SHIM_TEMPLATE.replace("RELPATH", rel), encoding="utf-8")
        print("fixed shim", shim.name, "->", rel)


def main() -> None:
    restore_must_root()
    rewrite_shims()
    print("done")


if __name__ == "__main__":
    main()
