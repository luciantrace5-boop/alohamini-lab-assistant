#!/usr/bin/env python3
"""把 factorial 重力 CSV 拟合成单关节补偿模型（与 ID2 同结构，可换关节名）。

产物：
  gravity_identification/<joint>_compensation_model.npz
运行时由 MultiJointCompensator / ShoulderLiftCompensator 加载。
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

JOINT_SHORT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "wrist_yaw",
    "gripper",
]

# 不同关节：上下文关节（重力/耦合相关）与尺度
CONTEXT_BY_JOINT = {
    "shoulder_pan": (np.array([0, 1, 2], dtype=int), np.array([25.0, 20.0, 25.0])),
    "shoulder_lift": (np.array([1, 2, 3], dtype=int), np.array([20.0, 25.0, 25.0])),
    "elbow_flex": (np.array([1, 2, 3], dtype=int), np.array([20.0, 25.0, 25.0])),
    "wrist_flex": (np.array([1, 2, 3], dtype=int), np.array([20.0, 25.0, 25.0])),
    "wrist_roll": (np.array([2, 3, 4], dtype=int), np.array([25.0, 25.0, 30.0])),
    "wrist_yaw": (np.array([3, 4, 5], dtype=int), np.array([25.0, 30.0, 30.0])),
}
K_NEIGHBORS = 4


def load_rows(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def infer_joint(rows: list[dict], override: str | None) -> str:
    if override:
        return override
    joints = {str(r.get("joint") or "").strip() for r in rows}
    joints.discard("")
    if len(joints) != 1:
        raise RuntimeError(f"CSV 关节不唯一：{joints}；请用 --joint 指定")
    return next(iter(joints))


def build_curves(rows: list[dict], included_poses=None):
    groups = defaultdict(list)
    for row in rows:
        pose = int(row["pose_index"])
        if included_poses is not None and pose not in included_poses:
            continue
        sign = 1 if float(row["command_delta_goal_deg"]) > 0 else -1
        key = (pose, float(row["baseline_offset_deg"]), sign)
        groups[key].append(row)

    curves = []
    for (pose, baseline_offset, sign), group in sorted(groups.items()):
        group = sorted(group, key=lambda row: abs(float(row["command_delta_goal_deg"])))
        goal_mag = np.array(
            [abs(float(row["command_delta_goal_deg"])) for row in group], dtype=float
        )
        signed_actual = np.array(
            [sign * float(row["actual_delta_deg"]) for row in group], dtype=float
        )
        actual_mag = np.maximum.accumulate(np.maximum(signed_actual, 0.0))
        context_all = np.array(
            [
                [float(row[f"initial_actual_{name}_deg"]) for name in JOINT_SHORT_NAMES]
                for row in group
            ]
        )
        curves.append(
            {
                "pose": pose,
                "baseline_offset": baseline_offset,
                "sign": sign,
                "context_all": np.median(context_all, axis=0),
                "goal_mag": goal_mag,
                "actual_mag": actual_mag,
            }
        )
    return curves


def curve_distance(curve, q_all: np.ndarray, ctx_idx, ctx_scales) -> float:
    delta = (curve["context_all"][ctx_idx] - q_all[ctx_idx]) / ctx_scales
    return float(np.linalg.norm(delta))


def predict_forward(curves, q_all, goal_delta, ctx_idx, ctx_scales):
    sign = 1 if goal_delta >= 0 else -1
    candidates = [c for c in curves if c["sign"] == sign]
    if not candidates:
        return 0.0, float("inf")
    distances = np.array(
        [curve_distance(c, q_all, ctx_idx, ctx_scales) for c in candidates]
    )
    order = np.argsort(distances)[: min(K_NEIGHBORS, len(candidates))]
    distances = distances[order]
    selected = [candidates[i] for i in order]
    weights = np.exp(-0.5 * distances**2)
    weights /= max(float(np.sum(weights)), 1e-12)
    goal_mag = abs(goal_delta)
    preds = []
    for curve in selected:
        x = np.concatenate(([0.0], curve["goal_mag"]))
        y = np.concatenate(([0.0], curve["actual_mag"]))
        preds.append(float(np.interp(goal_mag, x, y)))
    return sign * float(np.dot(weights, preds)), float(distances[0])


def cross_validate(rows, ctx_idx, ctx_scales):
    poses = sorted({int(r["pose_index"]) for r in rows})
    reports = []
    for held_out in poses:
        curves = build_curves(rows, included_poses=set(poses) - {held_out})
        test_rows = [r for r in rows if int(r["pose_index"]) == held_out]
        errors, sign_ok, dists = [], [], []
        for row in test_rows:
            q_all = np.array(
                [float(row[f"initial_actual_{n}_deg"]) for n in JOINT_SHORT_NAMES]
            )
            command = float(row["command_delta_goal_deg"])
            actual = float(row["actual_delta_deg"])
            pred, d = predict_forward(curves, q_all, command, ctx_idx, ctx_scales)
            errors.append(abs(pred - actual))
            sign_ok.append(
                abs(actual) < 0.1 or abs(pred) < 0.1 or np.sign(pred) == np.sign(actual)
            )
            dists.append(d)
        reports.append(
            {
                "held_out_pose": held_out,
                "samples": len(test_rows),
                "mae_deg": float(np.mean(errors)),
                "p90_abs_error_deg": float(np.percentile(errors, 90)),
                "sign_accuracy": float(np.mean(sign_ok)),
                "nearest_context_distance_median": float(np.median(dists)),
            }
        )
    return reports


def save_model(curves, joint: str, output: Path, source: Path, cv, ctx_idx, ctx_scales):
    if not curves:
        raise RuntimeError("没有可保存的响应曲线")
    # pad goal/actual grids to same width
    max_n = max(len(c["goal_mag"]) for c in curves)
    goal_grid = np.zeros((len(curves), max_n), dtype=float)
    actual_grid = np.zeros((len(curves), max_n), dtype=float)
    for i, c in enumerate(curves):
        n = len(c["goal_mag"])
        goal_grid[i, :n] = c["goal_mag"]
        actual_grid[i, :n] = c["actual_mag"]
        if n < max_n:
            goal_grid[i, n:] = c["goal_mag"][-1]
            actual_grid[i, n:] = c["actual_mag"][-1]

    np.savez(
        output,
        version=np.array(1, dtype=int),
        joint=np.array(joint),
        context_all_deg=np.stack([c["context_all"] for c in curves]),
        context_indices=ctx_idx,
        context_scales_deg=ctx_scales,
        direction_sign=np.array([c["sign"] for c in curves], dtype=int),
        pose_index=np.array([c["pose"] for c in curves], dtype=int),
        baseline_offset_deg=np.array([c["baseline_offset"] for c in curves], dtype=float),
        goal_magnitude_deg=goal_grid,
        actual_magnitude_deg=actual_grid,
        k_neighbors=np.array(K_NEIGHBORS, dtype=int),
    )
    meta = {
        "version": 1,
        "joint": joint,
        "source_csv": str(source),
        "curves": len(curves),
        "context_joint_indices": ctx_idx.tolist(),
        "context_scales_deg": ctx_scales.tolist(),
        "cross_validation": cv,
    }
    output.with_suffix(".json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> int:
    p = argparse.ArgumentParser(description="多关节重力 factorial CSV → 补偿模型")
    p.add_argument("csv", type=Path)
    p.add_argument("--joint", default=None, help="覆盖 CSV 内 joint 字段")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--min-samples", type=int, default=24)
    args = p.parse_args()
    source = args.csv.expanduser().resolve()
    rows = load_rows(source)
    if len(rows) < args.min_samples:
        raise SystemExit(f"样本不足 {args.min_samples}：只有 {len(rows)}")
    joint = infer_joint(rows, args.joint)
    if joint not in CONTEXT_BY_JOINT:
        raise SystemExit(f"不支持的关节 {joint}")
    ctx_idx, ctx_scales = CONTEXT_BY_JOINT[joint]
    out = args.output or source.with_name(f"{joint}_compensation_model.npz")
    cv = cross_validate(rows, ctx_idx, ctx_scales)
    curves = build_curves(rows)
    save_model(curves, joint, out, source, cv, ctx_idx, ctx_scales)
    print(f"关节={joint} 曲线={len(curves)}")
    for r in cv:
        print(
            "留出姿态{held_out_pose}: MAE={mae_deg:.3f}° P90={p90_abs_error_deg:.3f}° "
            "方向={sign_accuracy:.1%} 距中位={nearest_context_distance_median:.2f}".format(
                **r
            )
        )
    print(f"模型: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
