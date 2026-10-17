#!/usr/bin/env python3
"""整理仓库根目录杂项：归档备份/重复件，脚本与文档归类，原路径留 shim 保兼容。

不移动被大量 import 的核心模块与入口（见 KEEP_REAL）。
可重复执行。
"""
from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
ARCHIVE = ROOT / "backups" / f"root_tidy_{STAMP}"

# 根目录必须保留的真实模块 / 工程元数据
KEEP_REAL = {
    "lab_qa_agent.py",
    "lab_qa_gui.py",
    "visual_approach.py",
    "target_range.py",
    "approach_touch.py",
    "chassis_forward.py",
    "chassis_yaw.py",
    "lift_camera_to_left_view.py",
    "lift_target_observer.py",
    "lift_guided_left_camera_acquisition.py",
    "vision_scene_analyzer.py",
    "vision_api_client.py",
    "gravity_compensation.py",
    "raise_and_wave_left_arm.py",
    "wave_left_arm.py",
    "wave_left_arm_humanlike.py",
    "test_analytic_ibvs.py",
    "setup.py",
    "left_arm_safe_limits.json",  # 路径写死在 lift_camera / handoff
    "README.md",
    "LICENSE",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "CODE_OF_CONDUCT.md",
    "AGENTS.md",
    "pyproject.toml",
    "Makefile",
    "MANIFEST.in",
    "requirements.in",
    "requirements-ubuntu.txt",
    "requirements-macos.txt",
    "docs-requirements.txt",
    "uv.lock",
    "run_gui.sh",
    "start_gui.sh",
}

# 根目录重复真实文件 → 归档后改成指向规范位置的 shim
# (root_name, canonical_relpath)
DEDUP_TO_CANONICAL: list[tuple[str, str]] = [
    ("lift_axis_nudge.py", "lab/lift_axis_nudge.py"),
    ("calib_tip_contact.py", "scripts/calib_tip_contact.py"),
    ("calibrate_lift_dual_camera.py", "calib/calibrate_lift_dual_camera.py"),
    ("_calib_tip_contact.sh", "scripts/_calib_tip_contact.sh"),
    ("_pi_run_open_switch_now.sh", "scripts/_pi_run_open_switch_now.sh"),
]

# 根目录真实文件搬进目录，原处留 shim
MOVE_WITH_SHIM: list[tuple[str, str]] = [
    ("calibrate_lift_workspace.py", "calib/calibrate_lift_workspace.py"),
    ("_pi_patch_scheduler_vl.py", "scripts/_pi_patch_scheduler_vl.py"),
    ("lift_to_left_handoff.sh", "scripts/lift_to_left_handoff.sh"),
    ("setup_campus_wifi_ifudan.sh", "scripts/setup_campus_wifi_ifudan.sh"),
]

# 文档归类（根目录留 README 等标准文件）
DOC_MOVES: list[tuple[str, str]] = [
    ("AGENT_GUIDE.md", "docs/lab/AGENT_GUIDE.md"),
    ("AI_POLICY.md", "docs/lab/AI_POLICY.md"),
    ("LLM_ROBOT_SETUP.md", "docs/lab/LLM_ROBOT_SETUP.md"),
    ("README_GUI.md", "docs/lab/README_GUI.md"),
    ("README_完整开机指南.md", "docs/lab/README_完整开机指南.md"),
    ("VOICE_CONTROL_GUIDE.md", "docs/lab/VOICE_CONTROL_GUIDE.md"),
    ("CLAUDE.md", "docs/lab/CLAUDE.md"),
]


def _is_shim(path: Path) -> bool:
    if not path.is_file():
        return False
    head = path.read_text(encoding="utf-8", errors="ignore")[:600]
    return "Shim" in head and "spec_from_file_location" in head


def _write_py_shim(shim_path: Path, target_rel: str) -> None:
    shim_path.write_text(
        (
            "#!/usr/bin/env python3\n"
            f'"""Shim → {target_rel}（importlib，不当 __main__）。"""\n'
            "from __future__ import annotations\n"
            "import sys\n"
            "from importlib import util\n"
            "from pathlib import Path\n"
            f"_TARGET = Path(__file__).resolve().parent / {target_rel!r}\n"
            "_spec = util.spec_from_file_location(__name__, _TARGET)\n"
            "if _spec is None or _spec.loader is None:\n"
            "    raise ImportError(f'无法加载 shim 目标: {_TARGET}')\n"
            "_mod = util.module_from_spec(_spec)\n"
            "sys.modules[__name__] = _mod\n"
            "_spec.loader.exec_module(_mod)\n"
            "globals().update({k: v for k, v in vars(_mod).items() "
            "if k == '__all__' or not k.startswith('_')})\n"
        ),
        encoding="utf-8",
    )


def _write_sh_shim(shim_path: Path, target_rel: str) -> None:
    shim_path.write_text(
        (
            "#!/usr/bin/env bash\n"
            f"# Shim → {target_rel}\n"
            "set -euo pipefail\n"
            'ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
            f'exec bash "$ROOT/{target_rel}" "$@"\n'
        ),
        encoding="utf-8",
    )
    shim_path.chmod(shim_path.stat().st_mode | 0o111)


def _archive(src: Path) -> Path:
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    dest = ARCHIVE / src.name
    if dest.exists():
        dest = ARCHIVE / f"{src.stem}_{STAMP}{src.suffix}"
    shutil.move(str(src), str(dest))
    return dest


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def main() -> int:
    actions: list[str] = []

    # 1) 历史备份 / before 文件
    for src in sorted(ROOT.iterdir()):
        if not src.is_file():
            continue
        name = src.name
        if ".bak" in name or ".before_" in name:
            _archive(src)
            actions.append(f"archive {name}")

    # 2) 根目录垃圾
    for junk in ("du=+1.2,",):
        p = ROOT / junk
        if p.exists():
            _archive(p)
            actions.append(f"archive junk {junk}")
    for pyc in ROOT.glob("*.pyc"):
        pyc.unlink(missing_ok=True)
        actions.append(f"rm {pyc.name}")
    junk_media = ROOT / "v4l2_test.mjpg"
    if junk_media.exists():
        dest = ROOT / "media" / "captures" / "v4l2_test.mjpg"
        _ensure_parent(dest)
        if dest.exists():
            _archive(junk_media)
        else:
            shutil.move(str(junk_media), str(dest))
        actions.append("media/captures ← v4l2_test.mjpg")

    # 3) 重复真实文件：归档根副本，改 shim → 规范路径
    for root_name, canonical in DEDUP_TO_CANONICAL:
        src = ROOT / root_name
        canon = ROOT / canonical
        if not src.exists() or not src.is_file():
            continue
        if _is_shim(src):
            continue
        if not canon.exists():
            # 规范位置没有：先搬过去再 shim
            _ensure_parent(canon)
            shutil.move(str(src), str(canon))
            actions.append(f"move {root_name} -> {canonical}")
        else:
            _archive(src)
            actions.append(f"archive dup {root_name} (keep {canonical})")
        if root_name.endswith(".py"):
            _write_py_shim(src, canonical)
        else:
            _write_sh_shim(src, canonical)
        actions.append(f"shim {root_name} -> {canonical}")

    # 4) 搬家并留 shim
    for root_name, dest_rel in MOVE_WITH_SHIM:
        src = ROOT / root_name
        dest = ROOT / dest_rel
        if not src.exists() or not src.is_file():
            continue
        if root_name in KEEP_REAL:
            continue
        if _is_shim(src):
            continue
        if dest.exists():
            _archive(src)
            actions.append(f"archive {root_name} (dest exists)")
        else:
            _ensure_parent(dest)
            shutil.move(str(src), str(dest))
            actions.append(f"move {root_name} -> {dest_rel}")
            # lift_to_left_handoff 若 SCRIPT_DIR 当工程根，改成上一级
            if dest.name == "lift_to_left_handoff.sh":
                text = dest.read_text(encoding="utf-8")
                old = 'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"'
                new = (
                    '_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
                    'SCRIPT_DIR="$(cd "${_HERE}/.." && pwd)"'
                )
                if old in text and "SCRIPT_DIR=\"$(cd \"${_HERE}/..\"" not in text:
                    dest.write_text(text.replace(old, new, 1), encoding="utf-8")
                    actions.append("fix SCRIPT_DIR in lift_to_left_handoff.sh")
        if root_name.endswith(".py"):
            _write_py_shim(src, dest_rel)
        elif root_name.endswith(".sh"):
            _write_sh_shim(src, dest_rel)
        actions.append(f"shim {root_name}")

    # 5) 文档
    for root_name, dest_rel in DOC_MOVES:
        src = ROOT / root_name
        dest = ROOT / dest_rel
        if not src.exists() or not src.is_file():
            continue
        if dest.exists():
            _archive(src)
            actions.append(f"archive doc {root_name}")
            continue
        _ensure_parent(dest)
        shutil.move(str(src), str(dest))
        actions.append(f"move doc {root_name} -> {dest_rel}")

    # 6) 写一份布局说明（短）
    layout = ROOT / "docs" / "lab" / "ROOT_LAYOUT.md"
    _ensure_parent(layout)
    layout.write_text(
        (
            "# 仓库根目录布局约定\n\n"
            "- **核心运行模块**留在根目录：`lab_qa_agent.py`、`lift_*`、`visual_approach.py`、"
            "`target_range.py`、`approach_touch.py`、`chassis_*.py`、`test_analytic_ibvs.py` 等"
            "（被大量 `import`，勿随意挪走）。\n"
            "- **标定**：`calib/`；根路径若仍见同名 `.py`，多为兼容 shim。\n"
            "- **诊断/演示**：`tools/diag/`、`tools/demos/`（根 shim）。\n"
            "- **脚本入口**：`scripts/`（含 `_pi_*`、对话、部署）。\n"
            "- **问答技能包**：`lab/`。\n"
            "- **历史备份**：`backups/`（含根目录 tidy 归档）。\n"
            "- **安全限位 JSON**：根目录 `left_arm_safe_limits.json`（路径写死，勿挪）。\n"
        ),
        encoding="utf-8",
    )
    actions.append("write docs/lab/ROOT_LAYOUT.md")

    print(f"archive_dir={ARCHIVE}")
    for line in actions:
        print(line)
    print(f"done actions={len(actions)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
