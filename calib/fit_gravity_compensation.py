#!/usr/bin/env python3
"""把factorial重力数据拟合为方向相关、姿态加权的单调响应曲线。"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


JOINT_SHORT_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex",
    "wrist_roll", "wrist_yaw", "gripper",
]
CONTEXT_INDICES = np.array([1, 2, 3], dtype=int)  # q2/q3/q4决定主要重力力臂
CONTEXT_SCALES_DEG = np.array([20.0, 25.0, 25.0], dtype=float)
K_NEIGHBORS = 4


def load_rows(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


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
        # 反向微动视为0；随后用累计最大值强制物理上合理的单调响应。
        actual_mag = np.maximum.accumulate(np.maximum(signed_actual, 0.0))
        context_all = np.array([
            [float(row[f"initial_actual_{name}_deg"]) for name in JOINT_SHORT_NAMES]
            for row in group
        ])
        curves.append({
            "pose": pose,
            "baseline_offset": baseline_offset,
            "sign": sign,
            "context_all": np.median(context_all, axis=0),
            "goal_mag": goal_mag,
            "actual_mag": actual_mag,
        })
    return curves


def curve_distance(curve, q_all: np.ndarray) -> float:
    delta = (
        curve["context_all"][CONTEXT_INDICES] - q_all[CONTEXT_INDICES]
    ) / CONTEXT_SCALES_DEG
    return float(np.linalg.norm(delta))


def predict_forward(curves, q_all: np.ndarray, goal_delta: float):
    sign = 1 if goal_delta >= 0 else -1
    candidates = [curve for curve in curves if curve["sign"] == sign]
    if not candidates:
        return 0.0, float("inf")
    distances = np.array([curve_distance(curve, q_all) for curve in candidates])
    order = np.argsort(distances)[: min(K_NEIGHBORS, len(candidates))]
    distances = distances[order]
    selected = [candidates[index] for index in order]
    weights = np.exp(-0.5 * distances**2)
    weights /= max(float(np.sum(weights)), 1e-12)
    goal_mag = abs(goal_delta)
    predictions = []
    for curve in selected:
        x = np.concatenate(([0.0], curve["goal_mag"]))
        y = np.concatenate(([0.0], curve["actual_mag"]))
        predictions.append(float(np.interp(goal_mag, x, y)))
    prediction = float(np.dot(weights, predictions))
    return sign * prediction, float(distances[0])


def cross_validate(rows: list[dict]):
    poses = sorted({int(row["pose_index"]) for row in rows})
    reports = []
    for held_out in poses:
        curves = build_curves(rows, included_poses=set(poses) - {held_out})
        test_rows = [row for row in rows if int(row["pose_index"]) == held_out]
        errors = []
        sign_correct = []
        confidences = []
        for row in test_rows:
            q_all = np.array(
                [float(row[f"initial_actual_{name}_deg"]) for name in JOINT_SHORT_NAMES]
            )
            command = float(row["command_delta_goal_deg"])
            actual = float(row["actual_delta_deg"])
            predicted, confidence_distance = predict_forward(curves, q_all, command)
            errors.append(abs(predicted - actual))
            sign_correct.append(
                abs(actual) < 0.1 or abs(predicted) < 0.1 or np.sign(predicted) == np.sign(actual)
            )
            confidences.append(confidence_distance)
        reports.append({
            "held_out_pose": held_out,
            "samples": len(test_rows),
            "mae_deg": float(np.mean(errors)),
            "p90_abs_error_deg": float(np.percentile(errors, 90)),
            "sign_accuracy": float(np.mean(sign_correct)),
            "nearest_context_distance_median": float(np.median(confidences)),
        })
    return reports


def save_model(curves, output_path: Path, source_csv: Path, cross_validation):
    if not curves:
        raise RuntimeError("没有可保存的响应曲线")
    goal_grid = np.stack([curve["goal_mag"] for curve in curves])
    actual_grid = np.stack([curve["actual_mag"] for curve in curves])
    np.savez(
        output_path,
        version=np.array(1, dtype=int),
        joint=np.array("shoulder_lift"),
        context_all_deg=np.stack([curve["context_all"] for curve in curves]),
        context_indices=CONTEXT_INDICES,
        context_scales_deg=CONTEXT_SCALES_DEG,
        direction_sign=np.array([curve["sign"] for curve in curves], dtype=int),
        pose_index=np.array([curve["pose"] for curve in curves], dtype=int),
        baseline_offset_deg=np.array(
            [curve["baseline_offset"] for curve in curves], dtype=float
        ),
        goal_magnitude_deg=goal_grid,
        actual_magnitude_deg=actual_grid,
        k_neighbors=np.array(K_NEIGHBORS, dtype=int),
    )
    metadata = {
        "version": 1,
        "joint": "shoulder_lift",
        "source_csv": str(source_csv),
        "curves": len(curves),
        "context_joint_indices": CONTEXT_INDICES.tolist(),
        "context_scales_deg": CONTEXT_SCALES_DEG.tolist(),
        "cross_validation": cross_validation,
    }
    output_path.with_suffix(".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    source = args.csv.expanduser().resolve()
    output = args.output or source.with_name("shoulder_lift_compensation_model.npz")
    rows = load_rows(source)
    if len(rows) < 30:
        raise RuntimeError("多因素样本不足30条")
    reports = cross_validate(rows)
    curves = build_curves(rows)
    save_model(curves, output, source, reports)
    print(f"曲线数: {len(curves)}")
    for report in reports:
        print(
            "留出姿态{held_out_pose}: MAE={mae_deg:.3f}°, P90={p90_abs_error_deg:.3f}°, "
            "方向正确率={sign_accuracy:.1%}, 姿态距离中位数={nearest_context_distance_median:.2f}"
            .format(**report)
        )
    print(f"模型: {output}")
    print(f"元数据: {output.with_suffix('.json')}")


if __name__ == "__main__":
    main()
