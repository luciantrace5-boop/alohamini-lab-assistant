#!/usr/bin/env python3
"""关节重力/回差补偿：运行时前向预测与安全逆搜索。

历史名 ShoulderLiftCompensator 专指 ID2；同结构模型可用于 ID1/3/4。
MultiJointCompensator 按关节索引加载多个 npz，供大步前探时把期望实测位移换成 Goal。
"""

from pathlib import Path

import numpy as np


class ShoulderLiftCompensator:
    def __init__(
        self,
        model_path: Path,
        max_context_distance: float = 2.5,
        min_action_actual_deg: float = 0.15,
        candidate_step_deg: float = 0.05,
    ):
        data = np.load(Path(model_path))
        self.context_all = np.asarray(data["context_all_deg"], dtype=float)
        self.context_indices = np.asarray(data["context_indices"], dtype=int)
        self.context_scales = np.asarray(data["context_scales_deg"], dtype=float)
        self.signs = np.asarray(data["direction_sign"], dtype=int)
        self.goal_grid = np.asarray(data["goal_magnitude_deg"], dtype=float)
        self.actual_grid = np.asarray(data["actual_magnitude_deg"], dtype=float)
        self.k = int(data["k_neighbors"])
        self.max_context_distance = float(max_context_distance)
        self.min_action_actual_deg = float(min_action_actual_deg)
        self.candidate_step_deg = float(candidate_step_deg)

    def _neighbors(self, q_deg: np.ndarray, sign: int):
        q_deg = np.asarray(q_deg, dtype=float)
        mask = self.signs == int(np.sign(sign) or 1)
        indices = np.flatnonzero(mask)
        delta = (
            self.context_all[indices][:, self.context_indices]
            - q_deg[self.context_indices]
        ) / self.context_scales
        distances = np.linalg.norm(delta, axis=1)
        order = np.argsort(distances)[: min(self.k, len(indices))]
        selected = indices[order]
        distances = distances[order]
        weights = np.exp(-0.5 * distances**2)
        weights /= max(float(np.sum(weights)), 1e-12)
        return selected, distances, weights

    def predict_actual_delta(self, q_deg: np.ndarray, goal_delta_deg: float):
        sign = 1 if goal_delta_deg >= 0 else -1
        selected, distances, weights = self._neighbors(q_deg, sign)
        magnitude = abs(float(goal_delta_deg))
        predictions = []
        for index in selected:
            x = np.concatenate(([0.0], self.goal_grid[index]))
            y = np.concatenate(([0.0], self.actual_grid[index]))
            predictions.append(float(np.interp(magnitude, x, y)))
        predicted = sign * float(np.dot(weights, predictions))
        return {
            "actual_delta_deg": predicted,
            "context_distance": float(distances[0]),
            "confidence": float(np.exp(-0.5 * distances[0] ** 2)),
        }

    def inverse_goal_delta(self, q_deg: np.ndarray, desired_actual_deg: float):
        desired_actual_deg = float(desired_actual_deg)
        if abs(desired_actual_deg) < 1e-9:
            return {
                "action": False,
                "reason": "desired_zero",
                "goal_delta_deg": 0.0,
                "predicted_actual_deg": 0.0,
                "context_distance": 0.0,
                "action_threshold_deg": self.min_action_actual_deg,
            }
        sign = 1 if desired_actual_deg > 0 else -1
        selected, distances, weights = self._neighbors(q_deg, sign)
        nearest_distance = float(distances[0])
        if nearest_distance > self.max_context_distance:
            return {
                "action": False,
                "reason": "context_out_of_range",
                "goal_delta_deg": 0.0,
                "predicted_actual_deg": 0.0,
                "context_distance": nearest_distance,
                "action_threshold_deg": None,
            }

        maximum_goal = float(np.min(np.max(self.goal_grid[selected], axis=1)))
        candidates = np.arange(
            0.0, maximum_goal + 0.5 * self.candidate_step_deg,
            self.candidate_step_deg,
        )
        predicted_magnitudes = np.zeros_like(candidates)
        for weight, index in zip(weights, selected):
            x = np.concatenate(([0.0], self.goal_grid[index]))
            y = np.concatenate(([0.0], self.actual_grid[index]))
            predicted_magnitudes += weight * np.interp(candidates, x, y)

        actionable = np.flatnonzero(predicted_magnitudes >= self.min_action_actual_deg)
        if actionable.size == 0:
            return {
                "action": False,
                "reason": "no_actionable_response",
                "goal_delta_deg": 0.0,
                "predicted_actual_deg": 0.0,
                "context_distance": nearest_distance,
                "action_threshold_deg": None,
            }
        first_action = int(actionable[0])
        action_threshold = float(predicted_magnitudes[first_action])
        if abs(desired_actual_deg) < action_threshold:
            return {
                "action": False,
                "reason": "accumulate_deadzone_residual",
                "goal_delta_deg": 0.0,
                "predicted_actual_deg": 0.0,
                "context_distance": nearest_distance,
                "action_threshold_deg": action_threshold,
            }

        search_indices = np.arange(first_action, len(candidates))
        best = int(
            search_indices[
                np.argmin(
                    np.abs(
                        predicted_magnitudes[search_indices]
                        - abs(desired_actual_deg)
                    )
                )
            ]
        )
        return {
            "action": True,
            "reason": "model_inverse",
            "goal_delta_deg": sign * float(candidates[best]),
            "predicted_actual_deg": sign * float(predicted_magnitudes[best]),
            "context_distance": nearest_distance,
            "confidence": float(np.exp(-0.5 * nearest_distance**2)),
            "action_threshold_deg": action_threshold,
        }


# 同结构模型可用于任意单关节（npz 内 joint 字段区分）
JointCompensator = ShoulderLiftCompensator

# 短名 → 关节索引（与 JOINT_NAMES / Present 向量一致）
JOINT_INDEX_BY_SHORT = {
    "shoulder_pan": 0,
    "shoulder_lift": 1,
    "elbow_flex": 2,
    "wrist_flex": 3,
    "wrist_roll": 4,
    "wrist_yaw": 5,
    "gripper": 6,
}


class MultiJointCompensator:
    """按关节加载多个补偿模型；缺模型的关节原样透传 desired→goal。"""

    def __init__(self, model_paths: dict[str | int, Path | str]):
        self.by_index: dict[int, JointCompensator] = {}
        for key, path in model_paths.items():
            if isinstance(key, str):
                idx = JOINT_INDEX_BY_SHORT[key]
            else:
                idx = int(key)
            self.by_index[idx] = JointCompensator(Path(path))

    def inverse_goal_deltas(
        self,
        q_deg: np.ndarray,
        desired_actual_deltas: np.ndarray | dict[int, float],
    ) -> dict:
        """期望各关节实测增量 → Goal 增量（仅对已加载模型的关节做逆映射）。"""
        q_deg = np.asarray(q_deg, dtype=float)
        if isinstance(desired_actual_deltas, dict):
            desired = {int(k): float(v) for k, v in desired_actual_deltas.items()}
        else:
            arr = np.asarray(desired_actual_deltas, dtype=float).reshape(-1)
            desired = {i: float(arr[i]) for i in range(len(arr)) if abs(arr[i]) > 1e-12}

        goal_delta = np.zeros(max(7, q_deg.size), dtype=float)
        details: dict[int, dict] = {}
        for idx, des in desired.items():
            comp = self.by_index.get(idx)
            if comp is None:
                goal_delta[idx] = des
                details[idx] = {
                    "action": abs(des) > 1e-9,
                    "reason": "no_model_passthrough",
                    "goal_delta_deg": des,
                    "predicted_actual_deg": des,
                }
                continue
            corr = comp.inverse_goal_delta(q_deg, des)
            details[idx] = corr
            if corr.get("action"):
                goal_delta[idx] = float(corr["goal_delta_deg"])
        return {
            "goal_delta_deg": goal_delta,
            "joints": details,
            "action": any(d.get("action") for d in details.values()),
        }

