#!/usr/bin/env python3
"""AlohaMini 2 Lite 左臂几何模型。

本模型直接按实物中位结构建立，不再用难以核对的猜测 DH 表：

- 基座坐标：+X 向前，+Y 向左，+Z 向上。
- J2→J3 的刚性结构在草图局部坐标中是：沿大臂主体向前 110 mm，
  再在主体末端下方偏置 30 mm。J2 的角度以 110 mm 大臂主体方向为参考，
  不是以 J2/J3 两舵机轴心连线为参考。
- 因此中位时大臂主体沿 +Z 竖直向上，30 mm 的刚性垂直偏置旋转为
  世界坐标 +X 向前，J2→J3 的轴心位移为 [30, 0, 110] mm。
- 中位时 J3→J4 的小臂沿 +X 水平向前。
- 中位：J4、J7、J5 共线（沿 +X）；J4→J7=35mm，J5→爪末端=90mm（转轴到末端）。
- 腕相机外透镜中心在 J5 正上方 70mm；光轴相对手中线俯仰见手眼标定。
- 夹爪 ID6（2026-09-30）：
  · 左半爪内侧固定朝前；右半爪旋转，舵机 0° 时内侧也朝前（平行）。
  · 闭合时两内侧成直角三角形；闭合角实测约 −21.27°。
  · 0° 时左右末端间距 ≈ |θ_closed_rad|×90mm ≈ 33.4mm。
  · FK 末端 = 左半爪末端（固定侧）；右半爪末端在其右侧（ee −Y）。
  · 按压约定：先闭合再按，左右末端重叠，接触点=左半爪/重叠尖。
  · 饲进/IBVS 以腕相机光轴为准；按/指等爪尖动作再切到爪尖坐标。
- 相机与手绑定；ID6 开合不改变相机位姿。

控制向量和雅可比列顺序为物理 ID [1, 2, 3, 4, 5, 7]；实体串联顺序为
[1, 2, 3, 4, 7, 5]：

1. shoulder_pan：绕 -Z，角度增大时手臂向右。
2. shoulder_lift：绕局部 +Y，角度增大时大臂向下摆。
3. elbow_flex：绕局部 +Y，角度增大时小臂向下摆。
4. wrist_flex：绕局部 +Y，角度增大时手掌向下摆。
5. wrist_roll：绕局部 -X；实机雅可比验证确认物理ID5角度正方向与+X相反。
6. wrist_yaw（物理 ID7）：绕局部 -Z，角度增大时向右挥动。

对外仍保留第 7 项 gripper（物理 ID6）以兼容现有接口，但 FK 完全忽略
其数值，几何雅可比的第 7 列严格为零。
"""

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class DHLink:
    """旧接口兼容占位；新模型不再依靠 DH 表计算。"""

    theta: float = 0.0
    d: float = 0.0
    a: float = 0.0
    alpha: float = 0.0
    offset: float = 0.0
    name: str = ""


def _skew(v: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(v, dtype=float)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    """绕局部单位轴旋转的 4x4 齐次矩阵。"""
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    K = _skew(axis)
    R = np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)
    T = np.eye(4)
    T[:3, :3] = R
    return T


def _translation(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> np.ndarray:
    T = np.eye(4)
    T[:3, 3] = [x, y, z]
    return T


class AlohaMiniRobotModel:
    """左臂 6 个位姿关节 + 1 个非运动学夹爪执行器。"""

    JOINT_NAMES = [
        "shoulder_pan",       # physical ID1
        "shoulder_lift",      # physical ID2
        "elbow_flex",         # physical ID3
        "wrist_flex",         # physical ID4
        "wrist_roll",         # physical ID5
        "wrist_yaw",          # physical ID7
        "gripper",            # physical ID6; no camera-pose effect
    ]

    ACTIVE_JOINT_COUNT = 6
    num_joints = 7

    JOINT_LIMITS = np.array([
        [-np.pi, np.pi],
        [-np.pi / 2, np.pi / 2],
        [-2.0 * np.pi / 3.0, 2.0 * np.pi / 3.0],
        [-np.pi / 2, np.pi / 2],
        [-np.pi, np.pi],
        [-np.pi, np.pi],
        [0.0, np.radians(60.0)],
    ])

    # 2026-07-17 用户实测草图，单位均为米。
    # 实测草图局部几何：沿大臂主体 110 mm，J3 轴心在主体末端下方 30 mm。
    # 关节零角按大臂主体定义；主体中位竖直后，固定30 mm偏置指向世界+X。
    J1_TO_J2_FORWARD = 0.035
    J1_TO_J2_UP = 0.075
    UPPER_ARM_MAIN = 0.110
    UPPER_ARM_END_OFFSET = 0.030
    J2_TO_J3_CENTERLINE_LENGTH = np.hypot(UPPER_ARM_MAIN, UPPER_ARM_END_OFFSET)
    J2_TO_J3_CENTERLINE_OFFSET_RAD = np.arctan2(UPPER_ARM_END_OFFSET, UPPER_ARM_MAIN)
    J3_TO_J4 = 0.135
    # 用户实测：J4/J7/J5 中位共线；J4→J7=35mm；J5→爪末端=90mm。
    J4_TO_J7 = 0.035
    J7_TO_J5 = 0.055
    J5_TO_CLAW_TIP = 0.090
    CLAW_BODY_LENGTH = 0.090
    # 闭合角实测（爪合上读 Present_Position，2026-09-30）：约 −21.275°。
    # 0°（两内侧平行朝前）时左右末端间距 = |θ_rad| × 爪长。
    GRIPPER_CLOSED_DEG = -21.2747
    CLAW_ZERO_TIP_SEPARATION_M = abs(np.radians(GRIPPER_CLOSED_DEG)) * J5_TO_CLAW_TIP
    # FK 末端 = 左半爪末端（固定侧）。右半爪末端在 0° 时相对左尖偏 ee −Y。
    CLAW_LEFT_TIP_OFFSET_EE_M = np.array([0.0, 0.0, 0.0])
    CLAW_RIGHT_TIP_Y_EE_M = -CLAW_ZERO_TIP_SEPARATION_M
    CLAW_RIGHT_TIP_OFFSET_EE_M = np.array([0.0, CLAW_RIGHT_TIP_Y_EE_M, 0.0])
    # 腕相机外透镜中心相对 J5：正上方 70mm（中位时 ee +Z）；光轴俯仰见手眼标定。
    CAMERA_ABOVE_J5_M = 0.070

    # 升降台相机外透镜中心相对左臂 ID1 转轴中心，单位米。
    # 基座/ID1 坐标：+X向前、+Y向左、+Z向上。用户实测：(+30, -165, -100) mm。
    # 物理安装：光轴水平向前；按口述「画面上方=机器人上方」时，OpenCV 相机
    # +X(画面右)/+Y(画面下)/+Z(光轴前) 在 ID1 中应为 右/下/前。
    # 但 /dev/video2 实际缓冲相对该口述竖直相反（2026-09-23 用电源距升降
    # 镜头 500mm 真值反投腕画面：model_R 竖直误差~300px，Y 取反后~25px）。
    # 因此下列旋转按「图像缓冲」约定：列仍是 cam+X/+Y/+Z 在 ID1 中的方向。
    LIFT_CAMERA_POSITION_FROM_LEFT_ID1_M = np.array([0.030, -0.165, -0.100])
    LIFT_CAMERA_ROTATION_FROM_LEFT_ID1 = np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )

    # 旧名称兼容。数值含义以轴心间净位移为准。
    BASE_TO_SHOULDER_Z = J1_TO_J2_UP
    UPPER_ARM_LENGTH = UPPER_ARM_MAIN
    FOREARM_LENGTH = J3_TO_J4
    WRIST_TO_ROLL = J4_TO_J7 + J7_TO_J5
    ROLL_TO_YAW = 0.0
    YAW_TO_CLAW_TIP = J5_TO_CLAW_TIP

    # 各关节在进入该关节前坐标系中的物理正方向。
    # 外部角度/雅可比列仍按 [ID1, ID2, ID3, ID4, ID5, ID7] 排列；
    # 但实体串联顺序按草图是 1 -> 2 -> 3 -> 4 -> 7 -> 5。
    # 每项为 (外部 q/J 列索引, 局部转轴, 转动后的轴心间平移)。
    KINEMATIC_CHAIN = (
        (0, np.array([0.0, 0.0, -1.0]), np.array([J1_TO_J2_FORWARD, 0.0, J1_TO_J2_UP])),
        (1, np.array([0.0, 1.0, 0.0]), np.array([UPPER_ARM_END_OFFSET, 0.0, UPPER_ARM_MAIN])),
        (2, np.array([0.0, 1.0, 0.0]), np.array([J3_TO_J4, 0.0, 0.0])),
        (3, np.array([0.0, 1.0, 0.0]), np.array([J4_TO_J7, 0.0, 0.0])),
        (5, np.array([0.0, 0.0, -1.0]), np.array([J7_TO_J5, 0.0, 0.0])),
        # ID5实测：正角对应局部-X旋转；使用+X会使整列图像雅可比反号。
        (4, np.array([-1.0, 0.0, 0.0]), np.array([J5_TO_CLAW_TIP, 0.0, 0.0])),
    )

    def __init__(self):
        # 仅供旧可视化/调试代码读取名称；计算不依赖这些占位对象。
        self.links = [DHLink(name=name) for name in self.JOINT_NAMES]

    @classmethod
    def lift_camera_pose_from_left_id1(cls) -> np.ndarray:
        """返回 T_id1_lift_camera；仅依赖实测固定安装关系。"""
        T = np.eye(4)
        T[:3, :3] = cls.LIFT_CAMERA_ROTATION_FROM_LEFT_ID1
        T[:3, 3] = cls.LIFT_CAMERA_POSITION_FROM_LEFT_ID1_M
        return T

    def _normalize_q(self, joint_angles: np.ndarray) -> np.ndarray:
        q = np.asarray(joint_angles, dtype=float).flatten()
        if len(q) < self.num_joints:
            padded = np.zeros(self.num_joints)
            padded[:len(q)] = q
            q = padded
        elif len(q) > self.num_joints:
            q = q[:self.num_joints]
        return q

    def _kinematic_state(self, joint_angles: np.ndarray):
        q = self._normalize_q(joint_angles)
        T = np.eye(4)

        # origins/axes 按外部 q/J 列顺序存储，与实体串联遍历顺序解耦。
        joint_origins_base = np.zeros((self.ACTIVE_JOINT_COUNT, 3))
        joint_axes_base = np.zeros((self.ACTIVE_JOINT_COUNT, 3))
        frames = [T.copy()]

        for q_index, axis_local, translation in self.KINEMATIC_CHAIN:
            joint_origins_base[q_index] = T[:3, 3]
            joint_axes_base[q_index] = T[:3, :3] @ axis_local

            T = T @ _rotation(axis_local, q[q_index])
            dx, dy, dz = translation
            T = T @ _translation(dx, dy, dz)
            frames.append(T.copy())

        # ID6 只开合爪子，不改变相机或爪端刚体位姿。
        frames.append(T.copy())
        return T, joint_origins_base, joint_axes_base, frames

    def forward_kinematics(
        self, joint_angles: np.ndarray, return_all: bool = False
    ) -> np.ndarray | list[np.ndarray]:
        T_end, _, _, frames = self._kinematic_state(joint_angles)
        return frames if return_all else T_end

    def get_end_effector_pos(self, joint_angles: np.ndarray) -> np.ndarray:
        return self.forward_kinematics(joint_angles)[:3, 3]

    def get_end_effector_pose(
        self, joint_angles: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        T = self.forward_kinematics(joint_angles)
        return T[:3, 3].copy(), T[:3, :3].copy()

    def press_tip_pose(self, joint_angles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """按压爪尖：约定先闭合夹爪，接触点=左半爪末端（与右尖重叠）= FK 末端。

        返回 (位置 id1, 前向 = ee +X)。开合角不改此刚体点（闭合后左右重叠）。
        """
        T = self.forward_kinematics(joint_angles)
        R = T[:3, :3]
        mid = T[:3, 3]
        tip = mid + R @ np.asarray(self.CLAW_LEFT_TIP_OFFSET_EE_M, dtype=float)
        return tip, R[:, 0].copy()

    def right_tip_pose_at_gripper_zero(
        self, joint_angles: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """舵机 0° 几何下的右半爪末端（相对左尖偏 −Y 间距）。仅用于标定/诊断。"""
        T = self.forward_kinematics(joint_angles)
        R = T[:3, :3]
        left = T[:3, 3] + R @ np.asarray(self.CLAW_LEFT_TIP_OFFSET_EE_M, dtype=float)
        tip = left + R @ np.asarray(self.CLAW_RIGHT_TIP_OFFSET_EE_M, dtype=float)
        return tip, R[:, 0].copy()

    def geometric_jacobian(self, joint_angles: np.ndarray) -> np.ndarray:
        """返回 [线速度; 角速度] 排列的 base-frame 几何雅可比。"""
        T_end, origins, axes, _ = self._kinematic_state(joint_angles)
        p_end = T_end[:3, 3]
        J = np.zeros((6, self.num_joints))

        for i in range(self.ACTIVE_JOINT_COUNT):
            J[:3, i] = np.cross(axes[i], p_end - origins[i])
            J[3:, i] = axes[i]

        # J[:, 6] 保持全零：夹爪开合不改变绑定相机的位姿。
        return J

    def check_joint_limits(self, joint_angles: np.ndarray) -> bool:
        q = self._normalize_q(joint_angles)
        return bool(np.all((q >= self.JOINT_LIMITS[:, 0]) & (q <= self.JOINT_LIMITS[:, 1])))

    def clip_to_limits(self, joint_angles: np.ndarray) -> np.ndarray:
        q = self._normalize_q(joint_angles)
        return np.clip(q, self.JOINT_LIMITS[:, 0], self.JOINT_LIMITS[:, 1])

    def get_joint_positions(self, joint_angles: np.ndarray) -> list[np.ndarray]:
        return [T[:3, 3].copy() for T in self.forward_kinematics(joint_angles, return_all=True)]

    def midpoint_geometry(self) -> dict[str, np.ndarray]:
        """返回中位几何，供测试和可视化直接核对。"""
        frames = self.forward_kinematics(np.zeros(self.num_joints), return_all=True)
        return {
            "joint1": frames[0][:3, 3],
            "joint2": frames[1][:3, 3],
            "joint3": frames[2][:3, 3],
            "joint4": frames[3][:3, 3],
            "joint7": frames[4][:3, 3],
            "joint5": frames[5][:3, 3],
            "shoulder": frames[1][:3, 3],
            "elbow": frames[2][:3, 3],
            "wrist": frames[3][:3, 3],
            "claw_tip": frames[6][:3, 3],
            "claw_forward": frames[6][:3, 0],
            "claw_plane_normal": frames[6][:3, 2],
        }
