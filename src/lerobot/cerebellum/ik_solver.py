#!/usr/bin/env python3
"""
数值逆运动学 (Numerical Inverse Kinematics) 求解器

使用Jacobian伪逆法迭代优化，支持：
- 多初始姿态尝试（避免局部最优）
- 关节限位保护
- 奇异点规避（阻尼最小二乘法）
- 姿态优先级控制（位置优先，朝向次要）
"""

import logging

import numpy as np

from .robot_model import AlohaMiniRobotModel

logger = logging.getLogger(__name__)


class IKSolver:
    """基于Jacobian伪逆的数值IK求解器"""

    def __init__(
        self,
        robot_model: AlohaMiniRobotModel,
        max_iters: int = 200,
        pos_tolerance: float = 1e-3,      # 位置误差容忍 (m)
        ori_tolerance: float = 1e-2,      # 朝向误差容忍 (rad)
        damping: float = 0.05,            # 阻尼系数（奇异点规避）
        step_size: float = 0.5,           # 迭代步长
    ):
        self.robot = robot_model
        self.max_iters = max_iters
        self.pos_tol = pos_tolerance
        self.ori_tol = ori_tolerance
        self.damping = damping
        self.step_size = step_size

        # 用于多初始尝试的预设姿态
        self._seed_poses = [
            np.array([0.0, 0.3, -0.6, 0.3, 0.0, 0.0, 0.02]),   # 前伸
            np.array([0.5, 0.3, -0.6, 0.3, 0.0, 0.0, 0.02]),   # 左偏
            np.array([-0.5, 0.3, -0.6, 0.3, 0.0, 0.0, 0.02]),  # 右偏
            np.array([0.0, 0.5, -0.3, 0.0, 0.0, 0.0, 0.02]),   # 高举
            np.array([0.0, -0.2, 0.3, 0.0, 0.0, 0.0, 0.02]),   # 低放
            np.array([np.pi / 2, 0.3, -0.6, 0.3, 0.0, 0.0, 0.02]),
            np.array([-np.pi / 2, 0.3, -0.6, 0.3, 0.0, 0.0, 0.02]),
        ]

    def solve(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray | None = None,
        initial_guess: np.ndarray | None = None,
        position_only: bool = True,  # 对于"指向"任务，只关心位置
        use_multiple_seeds: bool = True,
    ) -> tuple[np.ndarray, bool, dict]:
        """求解逆运动学

        Args:
            target_pos: 目标位置 (3,)
            target_rot: 目标旋转矩阵 (3, 3) — 可选
            initial_guess: 初始关节角猜测 (7,) — 可选
            position_only: 是否只优化位置（不约束朝向）
            use_multiple_seeds: 是否尝试多个初始姿态

        Returns:
            q_best: 最优关节角 (7,)
            success: 是否收敛
            info: 包含误差、迭代次数等信息的字典
        """
        target_pos = np.asarray(target_pos).flatten()

        candidates = []

        seeds = []
        if initial_guess is not None:
            seeds.append(initial_guess)
        if use_multiple_seeds:
            seeds.extend(self._seed_poses)
        if not seeds:
            seeds = [np.zeros(7)]

        for seed in seeds:
            q, success, info = self._solve_single(
                target_pos, target_rot, seed, position_only
            )
            if success:
                candidates.append((q, info["final_error"], info))

        if candidates:
            # 选误差最小的
            candidates.sort(key=lambda x: x[1])
            q_best = candidates[0][0]
            info_best = candidates[0][2]
            return q_best, True, info_best

        # 都没有收敛，返回误差最小的那个
        best_info = None
        best_q = None
        best_err = float("inf")
        for seed in seeds:
            q, _, info = self._solve_single(
                target_pos, target_rot, seed, position_only
            )
            if info["final_error"] < best_err:
                best_err = info["final_error"]
                best_q = q
                best_info = info

        logger.warning(f"IK did not converge for target {target_pos}, best error={best_err:.4f}m")
        return best_q, False, best_info

    def _solve_single(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray | None,
        q0: np.ndarray,
        position_only: bool,
    ) -> tuple[np.ndarray, bool, dict]:
        """单次求解"""
        q = np.asarray(q0).flatten().copy()
        if len(q) < self.robot.num_joints:
            padded = np.zeros(self.robot.num_joints)
            padded[: len(q)] = q
            q = padded

        n_dofs = 6 if position_only else 6  # 前6个关节控制姿态，夹爪固定
        if position_only:
            # 固定夹爪，只优化前6个关节
            q[6] = 0.02  # 夹爪半开

        error_history = []

        for iter_idx in range(self.max_iters):
            # 当前末端位姿
            pos, rot = self.robot.get_end_effector_pose(q)

            # 计算误差
            pos_err = target_pos - pos

            if position_only:
                # 只考虑位置误差
                err = pos_err
                error_norm = np.linalg.norm(pos_err)
                if error_norm < self.pos_tol:
                    return q, True, {
                        "iterations": iter_idx,
                        "final_error": error_norm,
                        "error_history": error_history,
                    }
            else:
                # 位置和朝向误差
                if target_rot is None:
                    raise ValueError("target_rot must be provided when position_only=False")
                rot_err_mat = target_rot @ rot.T
                # 从旋转矩阵提取等效轴角
                trace = np.trace(rot_err_mat)
                if trace > 3 - 1e-6:
                    rot_err = np.zeros(3)
                else:
                    angle = np.arccos(np.clip((trace - 1) / 2, -1, 1))
                    axis = np.array([
                        rot_err_mat[2, 1] - rot_err_mat[1, 2],
                        rot_err_mat[0, 2] - rot_err_mat[2, 0],
                        rot_err_mat[1, 0] - rot_err_mat[0, 1],
                    ])
                    if np.linalg.norm(axis) > 1e-6:
                        rot_err = angle * axis / np.linalg.norm(axis)
                    else:
                        rot_err = np.zeros(3)

                err = np.concatenate([pos_err, rot_err])
                error_norm = np.linalg.norm(pos_err)
                if error_norm < self.pos_tol and np.linalg.norm(rot_err) < self.ori_tol:
                    return q, True, {
                        "iterations": iter_idx,
                        "final_error": error_norm,
                        "error_history": error_history,
                    }

            error_history.append(error_norm)

            # 计算Jacobian (6 x 7)
            J_full = self.robot.geometric_jacobian(q)

            if position_only:
                # 只使用前3行（线速度），前6列（前6个关节）
                J = J_full[:3, :6]
                err_vec = pos_err
            else:
                J = J_full[:, :6]
                err_vec = err

            # 阻尼最小二乘法 (Damped Least Squares) — 规避奇异点
            # dq = J^T (J J^T + λ²I)^{-1} err
            JJt = J @ J.T
            damping_matrix = self.damping ** 2 * np.eye(JJt.shape[0])
            inv_term = np.linalg.inv(JJt + damping_matrix)
            dq = J.T @ inv_term @ err_vec

            # 更新关节角
            if position_only:
                q[:6] += self.step_size * dq
            else:
                q[:6] += self.step_size * dq

            # 裁剪到限位
            q = self.robot.clip_to_limits(q)

        # 未收敛
        final_pos = self.robot.get_end_effector_pos(q)
        final_err = np.linalg.norm(target_pos - final_pos)
        return q, False, {
            "iterations": self.max_iters,
            "final_error": final_err,
            "error_history": error_history,
        }
