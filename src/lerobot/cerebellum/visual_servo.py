#!/usr/bin/env python3
"""
基于图像的视觉伺服 (Image-Based Visual Servoing, IBVS)

核心思想: 不依赖精确3D坐标，直接在图像平面做闭环控制。
通过比较"目标特征在画面中的位置"和"当前特征在画面中的位置"的像素误差，
计算机械臂应该朝哪个方向移动。

误差: e = [u_target - u_current, v_target - v_current]
控制律:  dq = -λ * L_e^+ * e
其中 L_e 是图像Jacobian (Interaction Matrix)，L_e^+ 是其伪逆。

对于"指向"任务:
- 目标特征: 旋钮在画面中的像素位置 (u_target, v_target)
- 当前特征: 机械臂指尖在画面中的像素位置 (u_tip, v_tip)
- 控制目标: 让指尖像素位置逼近旋钮像素位置
"""

import logging

import numpy as np

from .camera_model import HandEyeCalibration, PinholeCamera
from .ik_solver import IKSolver
from .robot_interface import RobotInterface
from .robot_model import AlohaMiniRobotModel

logger = logging.getLogger(__name__)


class IBVSController:
    """基于图像的视觉伺服控制器"""

    def __init__(
        self,
        robot_model: AlohaMiniRobotModel,
        ik_solver: IKSolver,
        camera: PinholeCamera,
        handeye: HandEyeCalibration,
        interface: RobotInterface,
        lambda_gain: float = 0.5,      # 控制增益
        depth_estimate: float = 0.3,   # 目标深度估计 (m)
        max_joint_speed: float = 0.5,  # 最大关节角速度 (rad/s)
        error_threshold: float = 15.0,  # 像素误差阈值，低于此认为成功
    ):
        self.robot = robot_model
        self.ik = ik_solver
        self.camera = camera
        self.handeye = handeye
        self.interface = interface
        self.lambda_gain = lambda_gain
        self.depth_estimate = depth_estimate
        self.max_joint_speed = max_joint_speed
        self.error_threshold = error_threshold

    def compute_interaction_matrix(
        self, uv: np.ndarray, depth: float
    ) -> np.ndarray:
        """计算图像Jacobian (Interaction Matrix) L_e

        对于点特征 (u, v)，图像Jacobian为 (2 x 6):
        L = [[-1/Z,   0,   u/Z,  u*v, -(1+u^2),  v],
             [   0,-1/Z,   v/Z, 1+v^2,    -u*v, -u]]
        其中 (u, v) 是归一化图像坐标 (x = (u - cx)/fx, y = (v - cy)/fy)

        注意: 这里只用到线速度部分的前3列，角速度部分在"指向"任务中次要。
        """
        u, v = uv
        x = (u - self.camera.cx) / self.camera.fx
        y = (v - self.camera.cy) / self.camera.fy
        Z = depth

        L = np.array([
            [-1.0 / Z, 0.0, x / Z, x * y, -(1 + x * x), y],
            [0.0, -1.0 / Z, y / Z, 1 + y * y, -x * y, -x],
        ])
        return L

    def compute_feature_error(
        self, target_uv: np.ndarray, current_uv: np.ndarray
    ) -> np.ndarray:
        """计算像素误差 e = target - current"""
        return np.asarray(target_uv) - np.asarray(current_uv)

    def control_step_pbvs(
        self,
        target_uv: np.ndarray,
        current_joint_angles: np.ndarray,
    ) -> np.ndarray:
        """位置基视觉伺服 (Position-Based Visual Servoing) 单步

        将像素坐标 → 3D坐标 → IK求解 → 关节角指令

        相比纯IBVS，PBVS更直观，但需要深度信息或深度估计。
        对于"指向"任务，使用固定深度估计即可。
        """
        # 像素 → 基座坐标系3D点（假设目标在固定深度平面）
        target_base = self.handeye.pixel_to_base(target_uv, self.depth_estimate)

        # 当前末端位置
        current_pos, _ = self.robot.get_end_effector_pose(current_joint_angles)

        # 使用IK求解目标关节角
        q_target, success, info = self.ik.solve(
            target_pos=target_base,
            initial_guess=current_joint_angles,
            position_only=True,
        )

        if not success:
            logger.warning(f"IK did not fully converge, best error={info['final_error']:.4f}m")

        # 计算关节角速度（简单的P控制）
        dq = q_target[:6] - current_joint_angles[:6]
        # 限制最大速度
        dq_norm = np.linalg.norm(dq)
        if dq_norm > self.max_joint_speed:
            dq = dq / dq_norm * self.max_joint_speed

        # 更新关节角
        new_q = current_joint_angles.copy()
        new_q[:6] += dq * self.lambda_gain
        new_q = self.robot.clip_to_limits(new_q)

        return new_q

    def control_step_ibvs(
        self,
        target_uv: np.ndarray,
        current_tip_uv: np.ndarray,
        current_joint_angles: np.ndarray,
    ) -> np.ndarray:
        """纯图像基视觉伺服 (IBVS) 单步

        不经过3D坐标转换，直接在像素误差空间做闭环控制。
        通过机械臂Jacobian将图像空间的速度映射到关节空间。
        """
        # 1. 像素误差
        e = self.compute_feature_error(target_uv, current_tip_uv)
        if np.linalg.norm(e) < self.error_threshold:
            return current_joint_angles  # 已经够近了

        # 2. 图像Jacobian (2x6)
        L = self.compute_interaction_matrix(current_tip_uv, self.depth_estimate)

        # 3. 相机坐标系下的末端速度 (线速度 v, 角速度 ω)
        #  e_dot = L * [v; ω]   =>   [v; ω] = -λ * L^+ * e
        L_pinv = np.linalg.pinv(L)
        cam_vel = -self.lambda_gain * L_pinv @ e  # (6,)

        # 4. 将相机速度转换为基座坐标系速度
        # 假设相机固定在基座旁，相机坐标系与基座坐标系的关系由 handeye 给出
        R_cam2base = self.handeye.T_cam2base[:3, :3]
        v_base = R_cam2base @ cam_vel[:3]
        w_base = R_cam2base @ cam_vel[3:]
        base_vel = np.concatenate([v_base, w_base])  # (6,)

        # 5. 通过机械臂Jacobian映射到关节速度
        J = self.robot.geometric_jacobian(current_joint_angles)[:, :6]  # (6, 6)
        J_pinv = np.linalg.pinv(J)
        dq = J_pinv @ base_vel

        # 6. 限制速度并更新
        dq_norm = np.linalg.norm(dq)
        if dq_norm > self.max_joint_speed:
            dq = dq / dq_norm * self.max_joint_speed

        new_q = current_joint_angles.copy()
        new_q[:6] += dq
        new_q = self.robot.clip_to_limits(new_q)

        return new_q

    def run_servo_loop(
        self,
        target_uv: np.ndarray,
        get_current_tip_uv: callable,
        get_current_joints: callable,
        send_joints: callable,
        max_steps: int = 200,
        mode: str = "pbvs",
    ) -> dict:
        """运行视觉伺服闭环

        Args:
            target_uv: 目标像素坐标 (2,)
            get_current_tip_uv: 函数，返回当前指尖像素坐标 (2,)
            get_current_joints: 函数，返回当前关节角 (7,)
            send_joints: 函数，接收关节角并发送给机器人
            max_steps: 最大迭代步数
            mode: "pbvs" 或 "ibvs"

        Returns:
            info: 包含误差历史、是否成功等信息的字典
        """
        error_history = []

        for step in range(max_steps):
            current_tip_uv = get_current_tip_uv()
            current_joints = get_current_joints()

            e = self.compute_feature_error(target_uv, current_tip_uv)
            error_history.append(np.linalg.norm(e))

            if error_history[-1] < self.error_threshold:
                logger.info(f"Visual servo converged in {step} steps, final error={error_history[-1]:.1f}px")
                return {
                    "success": True,
                    "steps": step,
                    "final_error": error_history[-1],
                    "error_history": error_history,
                }

            if mode == "pbvs":
                new_q = self.control_step_pbvs(target_uv, current_joints)
            else:
                new_q = self.control_step_ibvs(target_uv, current_tip_uv, current_joints)

            send_joints(new_q)

        logger.warning(f"Visual servo did not converge in {max_steps} steps, final error={error_history[-1]:.1f}px")
        return {
            "success": False,
            "steps": max_steps,
            "final_error": error_history[-1],
            "error_history": error_history,
        }
