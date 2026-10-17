#!/usr/bin/env python3
"""把仓库根目录杂项收进 tools/ / calib/ / docs/lab/，并在原路径留薄 shim。

不移动被大量 import 的核心模块（visual_approach、target_range、test_analytic_ibvs 等）。
可重复执行：已在目标处则跳过。
"""
from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# 绝对不能动（被 import / 入口）
KEEP = {
    "lab_qa_agent.py",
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
    "robot_model.py",
    "setup.py",
}

MOVES: list[tuple[str, str]] = [
    # calib
    ("calibrate_*.py", "calib"),
    ("set_manual_handeye*.py", "calib"),
    ("collect_gravity_workspace.py", "calib"),
    ("fit_gravity_*.py", "calib"),
    ("identify_*.py", "calib"),
    ("teach_left_arm_safe_limits.py", "calib"),
    ("sweep_shoulder_lift.py", "calib"),
    # tools/diag
    ("_diag_*.py", "tools/diag"),
    ("_test_*.py", "tools/diag"),
    ("_audit_*.py", "tools/diag"),
    ("diagnose_*.py", "tools/diag"),
    ("check_*.py", "tools/diag"),
    ("verify_*.py", "tools/diag"),
    ("validate_*.py", "tools/diag"),
    ("visualize_*.py", "tools/diag"),
    ("simulate_*.py", "tools/diag"),
    ("active_search_*.py", "tools/diag"),
    ("analyze_lab_scene.py", "tools/diag"),
    ("test_*.py", "tools/diag"),  # after KEEP filter
    # tools/demos
    ("move_*.py", "tools/demos"),
    ("arm_control_gui.py", "tools/demos"),
    ("simple_arm_gui.py", "tools/demos"),
    ("camera_preview.py", "tools/demos"),
    ("camera_mjpeg_server.py", "tools/demos"),
    # docs
    ("工作日志_*.md", "docs/lab"),
]


def _expand(pattern: str) -> list[Path]:
    if "*" in pattern:
        return sorted(ROOT.glob(pattern))
    path = ROOT / pattern
    return [path] if path.exists() else []


def main() -> int:
    moved = 0
    for pattern, dest_rel in MOVES:
        dest_dir = ROOT / dest_rel
        dest_dir.mkdir(parents=True, exist_ok=True)
        for src in _expand(pattern):
            if not src.is_file():
                continue
            if src.name in KEEP:
                continue
            if src.parent.resolve() != ROOT.resolve():
                continue
            dest = dest_dir / src.name
            if dest.exists() and not src.exists():
                continue
            if dest.exists() and src.resolve() == dest.resolve():
                continue
            if dest.exists():
                # 已整理过：确保 shim
                pass
            else:
                shutil.move(str(src), str(dest))
                moved += 1
                print(f"move {src.name} -> {dest_rel}/")
            # shim at old root path
            rel = Path(dest_rel) / src.name
            shim_path = ROOT / src.name
            need_shim = True
            if shim_path.exists():
                head = shim_path.read_text(encoding="utf-8", errors="ignore")[:40]
                if head.startswith('"""Shim') or "runpy.run_path" in head:
                    need_shim = False
            if need_shim and not shim_path.exists():
                shim_path.write_text(
                    (
                        "#!/usr/bin/env python3\n"
                        f'"""Shim → {rel.as_posix()}（importlib，不当 __main__）。"""\n'
                        "from __future__ import annotations\n"
                        "import sys\n"
                        "from importlib import util\n"
                        "from pathlib import Path\n"
                        f"_TARGET = Path(__file__).resolve().parent / {rel.as_posix()!r}\n"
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
                print(f"shim {src.name}")
    print(f"done, moved={moved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
