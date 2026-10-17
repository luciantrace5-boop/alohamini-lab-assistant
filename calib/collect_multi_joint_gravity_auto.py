#!/usr/bin/env python3
"""无人值守：在观察工作区姿态网上，依次对 ID1–ID4 做 factorial 重力/回差采集并拟合。

前提（硬性）：
  1) 工作台前方清空，20 个计划姿态路径不会撞仪器/桌面；
  2) 臂已扭矩锁定在可安全起步的姿态（不要贴着面板跑）；
  3) 设置 GRAVITY_AUTO_CONFIRM=1 或传 --yes。

不替代视觉闭环；模型只把「期望实测位移 → Goal 增量」估准，闭环仍看 Present。

用法示例：
  GRAVITY_AUTO_CONFIRM=1 \\
  .venv/bin/python -u calib/collect_multi_joint_gravity_auto.py \\
    --yes --joints elbow_flex,wrist_flex,shoulder_lift \\
    --max-poses 8 --deltas 1,2,4 --baseline-offsets -3,3
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IDENTIFY = ROOT / "calib" / "identify_gravity_mapping.py"
FIT = ROOT / "calib" / "fit_multi_joint_gravity.py"
DEFAULT_PLAN = ROOT / "gravity_identification" / "left_observation_workspace_plan.json"
DATA_DIR = ROOT / "gravity_identification"

# 靠近相关优先；ID5/6 重力弱可后采
DEFAULT_JOINTS = ("elbow_flex", "wrist_flex", "shoulder_lift", "shoulder_pan")


def _write_pose_subset(plan_path: Path, max_poses: int | None) -> Path:
    import json

    doc = json.loads(plan_path.read_text(encoding="utf-8"))
    poses = list(doc.get("poses") or [])
    if max_poses is not None:
        poses = poses[: max(1, int(max_poses))]
        doc["poses"] = poses
        doc["coverage_note"] = (
            doc.get("coverage_note", "") + f" | auto subset first {len(poses)}"
        )
    out = DATA_DIR / f"_auto_pose_plan_{len(poses)}.json"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="多关节自动重力标定编排")
    p.add_argument("--yes", action="store_true", help="无人值守（等同 GRAVITY_AUTO_CONFIRM=1）")
    p.add_argument(
        "--joints",
        default=",".join(DEFAULT_JOINTS),
        help="逗号分隔短名，默认 elbow_flex,wrist_flex,shoulder_lift,shoulder_pan",
    )
    p.add_argument("--pose-plan", type=Path, default=DEFAULT_PLAN)
    p.add_argument("--max-poses", type=int, default=None, help="只跑计划前 N 个姿态（试跑用）")
    p.add_argument("--baseline-offsets", default="-3,3")
    p.add_argument("--deltas", default="1,2,4")
    p.add_argument("--pose-tolerance-deg", type=float, default=7.0)
    p.add_argument("--auto-step-deg", type=float, default=2.0)
    p.add_argument("--skip-fit", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="只打印将要执行的命令")
    args = p.parse_args()

    if args.yes:
        os.environ["GRAVITY_AUTO_CONFIRM"] = "1"
    if os.environ.get("GRAVITY_AUTO_CONFIRM", "").strip() not in {
        "1",
        "true",
        "yes",
        "AUTO",
    }:
        print(
            "拒绝启动：无人值守标定必须 --yes 或 GRAVITY_AUTO_CONFIRM=1。\n"
            "并确认台面清空、臂不在仪器贴面姿态。",
            flush=True,
        )
        return 2

    if not IDENTIFY.is_file():
        print(f"缺少 {IDENTIFY}", flush=True)
        return 2
    plan = _write_pose_subset(args.pose_plan.expanduser().resolve(), args.max_poses)
    joints = [j.strip() for j in args.joints.split(",") if j.strip()]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(
        f"多关节自动标定：joints={joints} poses={plan.name} "
        f"deltas={args.deltas} baselines={args.baseline_offsets}",
        flush=True,
    )
    print(
        "安全提醒：程序会在工作区姿态间自动挪臂；请守在急停旁。结束扭矩保持。",
        flush=True,
    )

    for joint in joints:
        out_csv = DATA_DIR / f"{joint}_factorial_auto_{stamp}.csv"
        cmd = [
            sys.executable,
            "-u",
            str(IDENTIFY),
            "--mode",
            "factorial",
            "--joint",
            joint,
            "--pose-plan",
            str(plan),
            "--auto-position",
            "--yes",
            f"--baseline-offsets={args.baseline_offsets}",
            f"--deltas={args.deltas}",
            "--pose-tolerance-deg",
            str(args.pose_tolerance_deg),
            "--auto-step-deg",
            str(args.auto_step_deg),
            "--output",
            str(out_csv),
        ]
        print("\n>>>", " ".join(cmd), flush=True)
        if args.dry_run:
            continue
        rc = subprocess.run(cmd, cwd=str(ROOT)).returncode
        if rc != 0:
            print(f"关节 {joint} 采集失败 rc={rc}，停止后续关节。", flush=True)
            return rc
        if args.skip_fit:
            continue
        model = DATA_DIR / f"{joint}_compensation_model_auto_{stamp}.npz"
        fit_cmd = [
            sys.executable,
            "-u",
            str(FIT),
            str(out_csv),
            "--joint",
            joint,
            "--output",
            str(model),
        ]
        print(">>>", " ".join(fit_cmd), flush=True)
        frc = subprocess.run(fit_cmd, cwd=str(ROOT)).returncode
        if frc != 0:
            print(f"关节 {joint} 拟合失败 rc={frc}", flush=True)
            return frc
        print(f"候选模型（未覆盖运行时）：{model}", flush=True)

    print(
        "\n完成。验收交叉验证 JSON 后，再手动把合格 npz 安装为运行时模型"
        "（勿直接覆盖 shoulder_lift_compensation_model.npz 除非 CV 过关）。",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
