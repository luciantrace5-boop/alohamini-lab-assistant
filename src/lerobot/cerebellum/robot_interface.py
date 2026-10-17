#!/usr/bin/env python3
"""
机器人硬件抽象接口

提供统一的RobotInterface，屏蔽底层差异。
两种实现:
- SimRobotInterface: PyBullet仿真环境，用于无硬件测试和算法验证
- RealRobotInterface: 真实AlohaMini硬件接口，包装FeetechMotorsBus
"""

import logging
from abc import ABC, abstractmethod
from typing import Callable

import numpy as np

logger = logging.getLogger(__name__)


class RobotInterface(ABC):
    """机器人接口抽象基类"""

    @abstractmethod
    def connect(self):
        """连接机器人"""
        pass

    @abstractmethod
    def disconnect(self):
        """断开连接"""
        pass

    @abstractmethod
    def get_joint_positions(self) -> np.ndarray:
        """获取当前关节角 (7,) rad"""
        pass

    @abstractmethod
    def set_joint_positions(self, positions: np.ndarray, duration: float = 1.0):
        """设置目标关节角

        Args:
            positions: (7,) 目标关节角，rad
            duration: 运动时间，s（用于插值）
        """
        pass

    @abstractmethod
    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """获取末端位姿

        Returns:
            position: (3,) 位置，m
            rotation: (3, 3) 旋转矩阵
        """
        pass

    @abstractmethod
    def get_camera_image(self) -> np.ndarray:
        """获取摄像头画面

        Returns:
            image: (H, W, 3) uint8 RGB图像
        """
        pass


class SimRobotInterface(RobotInterface):
    """PyBullet仿真接口

    在仿真环境中创建简化版AlohaMini机械臂，用于：
    - 无硬件时测试IK和视觉伺服算法
    - 可视化机械臂运动过程
    - 快速迭代控制参数
    """

    def __init__(self, gui: bool = True):
        self.gui = gui
        self.physics_client = None
        self.robot_id = None
        self.camera_link = None
        self.tip_link = None
        self._joint_indices = []
        self._current_joints = np.zeros(7)

    def connect(self):
        import pybullet as p
        import pybullet_data

        if self.gui:
            self.physics_client = p.connect(p.GUI)
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 1)
        else:
            self.physics_client = p.connect(p.DIRECT)

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)

        # 加载地面
        p.loadURDF("plane.urdf")

        # 创建简化机械臂（用pybullet原生的createMultiBody）
        self._build_robot()

        logger.info("SimRobotInterface connected (PyBullet)")

    def _build_robot(self):
        """用pybullet的原生API构建一个简化串联机械臂"""
        import pybullet as p

        # 基座
        base_mass = 1.0
        base_collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.05, 0.05, 0.02])
        base_visual = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.05, 0.05, 0.02], rgbaColor=[0.3, 0.3, 0.3, 1])

        # 连杆几何参数（与robot_model.py中一致）
        link_masses = [0.1] * 7
        link_lengths = [0.093, 0.093, 0.050, 0.060, 0.010, 0.010, 0.050]
        link_radii = [0.015] * 7

        link_collision_shapes = []
        link_visual_shapes = []
        link_positions = []
        link_orientations = []
        joint_types = []
        joint_axes = []

        # DH-like joint axes for PyBullet
        axes = [
            [0, 0, 1],    # shoulder_pan (Z)
            [0, 1, 0],    # shoulder_lift (Y)
            [0, 1, 0],    # elbow_flex (Y)
            [0, 1, 0],    # wrist_flex (Y)
            [0, 0, 1],    # wrist_yaw (Z)
            [1, 0, 0],    # wrist_roll (X)
            [0, 0, 1],    # gripper (Z) - simplified
        ]

        # 构建连杆和关节
        parent_index = [0, 1, 2, 3, 4, 5, 6]  # 线性链

        for i in range(7):
            # 连杆形状（圆柱）
            col = p.createCollisionShape(p.GEOM_CYLINDER, radius=link_radii[i], height=link_lengths[i])
            vis = p.createVisualShape(p.GEOM_CYLINDER, radius=link_radii[i], length=link_lengths[i],
                                      rgbaColor=[0.8, 0.2, 0.2, 1] if i < 3 else [0.2, 0.6, 0.8, 1])
            link_collision_shapes.append(col)
            link_visual_shapes.append(vis)

            # 关节位置（简化: 沿Z轴堆叠）
            link_positions.append([0, 0, link_lengths[i] if i == 0 else 0.02])
            link_orientations.append([0, 0, 0, 1])
            joint_types.append(p.JOINT_REVOLUTE)
            joint_axes.append(axes[i])

        # 创建多体
        self.robot_id = p.createMultiBody(
            baseMass=base_mass,
            baseCollisionShapeIndex=base_collision,
            baseVisualShapeIndex=base_visual,
            basePosition=[0, 0, 0.02],
            baseOrientation=[0, 0, 0, 1],
            linkMasses=link_masses,
            linkCollisionShapeIndices=link_collision_shapes,
            linkVisualShapeIndices=link_visual_shapes,
            linkPositions=link_positions,
            linkOrientations=link_orientations,
            linkInertialFramePositions=[[0, 0, 0]] * 7,
            linkInertialFrameOrientations=[[0, 0, 0, 1]] * 7,
            linkParentIndices=[-1, 0, 1, 2, 3, 4, 5],  # 线性链
            linkJointTypes=joint_types,
            linkJointAxis=joint_axes,
        )

        # 保存关节索引
        self._joint_indices = list(range(p.getNumJoints(self.robot_id)))

        # 设置关节限位（与robot_model一致）
        limits = [
            [-3.14, 3.14],
            [-1.57, 1.57],
            [-1.57, 1.57],
            [-1.57, 1.57],
            [-3.14, 3.14],
            [-3.14, 3.14],
            [0, 0.04],
        ]
        for i, (lo, hi) in enumerate(limits):
            p.changeDynamics(self.robot_id, i, jointLowerLimit=lo, jointUpperLimit=hi)

        # 在末端添加一个"指尖"标记（小球）
        tip_col = p.createCollisionShape(p.GEOM_SPHERE, radius=0.01)
        tip_vis = p.createVisualShape(p.GEOM_SPHERE, radius=0.01, rgbaColor=[1, 1, 0, 1])
        self.tip_link = p.createMultiBody(
            baseMass=0.01,
            baseCollisionShapeIndex=tip_col,
            baseVisualShapeIndex=tip_vis,
            basePosition=[0, 0, 0],
        )

        # 添加固定约束：指尖跟随机械臂末端
        # 简化处理：在get_end_effector_pose中直接计算，不真加约束

        logger.info(f"Built simulated robot with {len(self._joint_indices)} joints")

    def disconnect(self):
        import pybullet as p
        if self.physics_client is not None:
            p.disconnect(self.physics_client)
            self.physics_client = None
        logger.info("SimRobotInterface disconnected")

    def get_joint_positions(self) -> np.ndarray:
        import pybullet as p
        states = p.getJointStates(self.robot_id, self._joint_indices)
        return np.array([s[0] for s in states])

    def set_joint_positions(self, positions: np.ndarray, duration: float = 1.0):
        import pybullet as p
        positions = np.asarray(positions).flatten()
        if len(positions) < len(self._joint_indices):
            padded = np.zeros(len(self._joint_indices))
            padded[:len(positions)] = positions
            positions = padded

        # 直接设置目标位置（PyBullet的位置控制）
        for i, pos in enumerate(positions[:len(self._joint_indices)]):
            p.setJointMotorControl2(
                self.robot_id, i, p.POSITION_CONTROL,
                targetPosition=pos, force=100, maxVelocity=2.0
            )

        # 步进仿真
        steps = int(duration * 240)  # PyBullet默认240Hz
        for _ in range(steps):
            p.stepSimulation()

        self._current_joints = self.get_joint_positions()

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """通过正向运动学计算末端位姿（比PyBullet的getLinkState更可控）"""
        from .robot_model import AlohaMiniRobotModel
        model = AlohaMiniRobotModel()
        q = self.get_joint_positions()
        return model.get_end_effector_pose(q)

    def get_camera_image(self, width: int = 640, height: int = 480) -> np.ndarray:
        """获取仿真相机画面"""
        import pybullet as p

        # 相机放在机械臂基座前方上方
        cam_pos = [0.0, -0.3, 0.4]
        cam_target = [0.2, 0.3, 0.1]
        cam_up = [0, 0, 1]

        view_matrix = p.computeViewMatrix(cam_pos, cam_target, cam_up)
        proj_matrix = p.computeProjectionMatrixFOV(
            fov=60, aspect=width / height, nearVal=0.01, farVal=1.0
        )

        _, _, rgb, _, _ = p.getCameraImage(
            width, height, view_matrix, proj_matrix,
            renderer=p.ER_BULLET_HARDWARE_OPENGL,
        )
        return rgb[:, :, :3]

    def add_target_sphere(self, position: np.ndarray, color: list = [0, 1, 0, 1]):
        """在仿真中添加一个目标球（用于标记"旋钮"位置）"""
        import pybullet as p
        col = p.createCollisionShape(p.GEOM_SPHERE, radius=0.015)
        vis = p.createVisualShape(p.GEOM_SPHERE, radius=0.015, rgbaColor=color)
        sphere_id = p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis, basePosition=position,
        )
        return sphere_id

    def add_oscilloscope(self, position: np.ndarray):
        """在仿真中添加一个简化示波器模型"""
        import pybullet as p
        # 主体盒子
        body_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.08, 0.04, 0.06])
        body_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.08, 0.04, 0.06], rgbaColor=[0.2, 0.2, 0.25, 1])
        body_id = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=body_col,
                                     baseVisualShapeIndex=body_vis, basePosition=position)

        # 屏幕（亮绿色）
        screen_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.06, 0.001, 0.04])
        screen_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.06, 0.001, 0.04], rgbaColor=[0.1, 0.9, 0.2, 1])
        screen_pos = [position[0], position[1] + 0.041, position[2]]
        screen_id = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=screen_col,
                                       baseVisualShapeIndex=screen_vis, basePosition=screen_pos)

        # 旋钮（红色标记）
        knob_pos = [position[0] + 0.05, position[1] + 0.041, position[2] - 0.03]
        knob_col = p.createCollisionShape(p.GEOM_CYLINDER, radius=0.008, height=0.01)
        knob_vis = p.createVisualShape(p.GEOM_CYLINDER, radius=0.008, length=0.01, rgbaColor=[1, 0, 0, 1])
        knob_id = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=knob_col,
                                     baseVisualShapeIndex=knob_vis, basePosition=knob_pos)

        return body_id, screen_id, knob_id, knob_pos


class RealRobotInterface(RobotInterface):
    """真实AlohaMini硬件接口

    包装现有的 FeetechMotorsBus，提供统一的控制接口。
    """

    def __init__(
        self,
        left_port: str = "/dev/am_arm_follower_left",
        right_port: str = "/dev/am_arm_follower_right",
    ):
        self.left_port = left_port
        self.right_port = right_port
        self.left_bus = None
        self.right_bus = None
        self.calibration = None

    def connect(self):
        from lerobot.robots.alohamini.lekiwi import LeKiwi
        from lerobot.robots.alohamini.config_lekiwi import LeKiwiConfig

        config = LeKiwiConfig(left_port=self.left_port, right_port=self.right_port)
        self.robot = LeKiwi(config)
        self.robot.connect()
        logger.info("RealRobotInterface connected to hardware")

    def disconnect(self):
        if hasattr(self, 'robot') and self.robot:
            self.robot.disconnect()
        logger.info("RealRobotInterface disconnected")

    def get_joint_positions(self) -> np.ndarray:
        # 从机器人读取当前关节角
        # 注意: AlohaMini是双臂，这里简化只返回一只臂的7个关节
        obs = self.robot.get_observation()
        # 根据实际观测数据结构解析
        # 这是一个占位实现，需要根据实际数据结构调整
        return np.zeros(7)  # TODO: 根据实际观测解析

    def set_joint_positions(self, positions: np.ndarray, duration: float = 1.0):
        # 发送目标关节角到机器人
        # 需要通过LeKiwi的action接口发送
        action = {
            "arm_left": positions[:7],  # 假设左臂
            # 其他维度...
        }
        self.robot.send_action(action)

    def get_end_effector_pose(self) -> tuple[np.ndarray, np.ndarray]:
        # 真实硬件通常没有直接读末端位姿的传感器，需通过FK计算
        from .robot_model import AlohaMiniRobotModel
        model = AlohaMiniRobotModel()
        q = self.get_joint_positions()
        return model.get_end_effector_pose(q)

    def get_camera_image(self) -> np.ndarray:
        # 从摄像头读取画面
        # 需要通过LeKiwi的observation或独立摄像头接口
        raise NotImplementedError("Camera read not yet implemented for real hardware")
