#!/usr/bin/env python3
"""
解析法 IBVS 测试 - 左臂单臂 + eye-in-hand 摄像头

基于DH参数、手眼标定、相机内参，解析计算图像雅可比。
无需在线抖动关节，启动即用。

核心公式：
    J_image = L_e(u,v,Z) · Ad(T_ee2cam) · J_robot(q)

其中：
    L_e      : 交互矩阵 (2x6)，只依赖像素坐标和深度Z
    Ad       : 伴随矩阵 (6x6)，从手眼标定得到
    J_robot  : 几何雅可比 (6x7)，从DH参数解析计算

使用方法：
1. 先完成相机内参标定 (calibrate_camera_intrinsics.py)
2. 完成手眼标定 (calibrate_hand_eye.py)
3. 运行本脚本: PYTHONPATH=src python test_analytic_ibvs.py

作者: Claude Code
日期: 2026-07-04
"""

import logging
import os
import atexit
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

# 导入项目模型
sys.path.insert(0, str(Path.home() / "lerobot_alohamini_lite/src"))
from lerobot.cerebellum.robot_model import AlohaMiniRobotModel
from gravity_compensation import ShoulderLiftCompensator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
LEFT_ARM_PORT = os.environ.get("ALOHA_LEFT_ARM_PORT", "/dev/am_arm_follower_left")
CAMERA_DEVICE = os.environ.get(
    "ALOHA_WRIST_CAMERA",
    "/dev/v4l/by-id/usb-KD-231023-J_Integrated_Webcam_HD-video-index0",
)
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

SERVO_GAIN = 0.2                # 首次实机验证使用保守增益
MAX_JOINT_VEL_DEG = 1.0         # 首次实机验证最大1度/步
PIXEL_TOLERANCE = 15            # 像素误差收敛阈值
MAX_ITERATIONS = 30             # 首次测试限制总步数
WAIT_AFTER_MOVE = 0.35          # 步进等待时间
ACTUATOR_WAIT_TIMEOUT = 1.5     # 等待实际舵机响应，不能只按固定时间假设到位
MIN_ACTUAL_PIXEL_RATIO = 0.25   # 实际关节运动至少实现计划像素效果的25%
MIN_ACTUAL_DIRECTION_COSINE = 0.60
# q_goal与实测角允许存在的最大偏置。ID2实测抗重力静差约5°，给6°上限；
# 其余关节更保守。ID5/ID6不参与视觉控制，因此对应值为0。
MAX_GOAL_TRACKING_OFFSET_DEG = np.array([3.0, 6.0, 5.0, 5.0, 0.0, 3.0, 0.0])
MAX_SATURATED_STALL_STEPS = 3
MAX_WRONG_MOTION_STEPS = 2
MAX_ID2_DESIRED_RESIDUAL_DEG = 2.0
MAX_ID2_TEMPERATURE_C = 60
GRAVITY_MODEL_PATH = (
    Path.home() / "lerobot_alohamini_lite" / "gravity_identification"
    / "shoulder_lift_compensation_model.npz"
)

# 深度估计：目标到摄像头的光轴距离（米）
DEFAULT_DEPTH = 0.20            # 默认光轴深度估计 20cm
MIN_DEPTH = 0.10                # 在线估深允许范围 10cm~80cm
MAX_DEPTH = 0.80
DEPTH_UPDATE_ALPHA = 0.25       # 每次只吸收25%，避免单帧噪声引起跳变
DEPTH_WINDOW_SIZE = 5           # 最近若干次有效运动联合最小二乘
MIN_TRANSLATION_SIGNAL_PX = 2.0 # 平移分量太小时不利用该步估深
MAX_DEPTH_RESIDUAL_PX = 6.0     # 二维观测无法被单一深度解释时拒绝
MAX_PIXEL_STEP = 100.0          # 单步像素突跳保护（防止跟错红色区域）

JOINT_NAMES = [
    "arm_left_shoulder_pan", "arm_left_shoulder_lift", "arm_left_elbow_flex",
    "arm_left_wrist_flex", "arm_left_wrist_roll", "arm_left_wrist_yaw",
    "arm_left_gripper",
]

# 唯一允许的硬件映射与运动学顺序：active=[1,2,3,4,5,7]，gripper=6。
MOTOR_IDS = {
    "arm_left_shoulder_pan": 1,
    "arm_left_shoulder_lift": 2,
    "arm_left_elbow_flex": 3,
    "arm_left_wrist_flex": 4,
    "arm_left_wrist_roll": 5,
    "arm_left_wrist_yaw": 7,
    "arm_left_gripper": 6,
}

# 解析饲进使用ID1、2、3、4、7。ID5虽已通过雅可比验证，但翻掌可以
# 通过旋转相机“让图像居中”而不保证爪子保持适合抓取的姿态，因此锁定；
# ID6始终只负责夹爪开合，也不参与相机位姿控制。
CONTROLLED_JOINT_INDICES = np.array([0, 1, 2, 3, 5], dtype=int)

# ---------------------------------------------------------------------------
# WSL2 摄像头兼容层
# ---------------------------------------------------------------------------
class V4L2Camera:
    def __init__(self, device: str, width: int = 640, height: int = 480):
        self.device = device
        self.width = width
        self.height = height
        self._connected = False

    def connect(self):
        if not os.path.exists(self.device):
            raise RuntimeError(f"摄像头设备不存在: {self.device}")
        self._connected = True
        logger.info(f"✅ V4L2Camera: {self.device}")

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._connected:
            return False, None
        tmp_path = f"/tmp/v4l2_frame_{os.getpid()}.mjpg"
        cmd = [
            "v4l2-ctl", "-d", self.device,
            "--set-fmt-video", f"width={self.width},height={self.height},pixelformat=MJPG",
            "--stream-mmap", "--stream-count=1", "--stream-to", tmp_path,
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, timeout=3)
            if result.returncode != 0 or not os.path.exists(tmp_path) or os.path.getsize(tmp_path) < 100:
                return False, None
            with open(tmp_path, "rb") as f:
                data = f.read()
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                return False, None
            return True, frame
        except Exception as e:
            logger.debug(f"v4l2 read error: {e}")
            return False, None

    def release(self):
        self._connected = False

# ---------------------------------------------------------------------------
# 左臂接口
# ---------------------------------------------------------------------------
class LeftArmInterface:
    def __init__(self, port: str = LEFT_ARM_PORT):
        self.port = port
        self.bus = None
        self._connected = False
        self.joint_limits = None
        self.max_res = None
        self.zero_raw = None
        self.torque_locked = False

    def connect(self):
        import json
        from lerobot.motors.feetech import FeetechMotorsBus, OperatingMode
        from lerobot.motors import Motor, MotorNormMode, MotorCalibration

        motors = {
            name: Motor(motor_id, "sts3215", MotorNormMode.DEGREES)
            for name, motor_id in MOTOR_IDS.items()
        }

        calib_path = Path.home() / ".cache/huggingface/lerobot/calibration/robots/alohamini/AlohaMiniRobot.json"
        calibration = None
        if calib_path.exists():
            with open(calib_path) as f:
                raw_calib = json.load(f)
            # 旧 JSON 的最后三个逻辑名称是错的，但每条记录中的物理 id 和
            # 该电机自己的 offset/range 是有效的。按物理 id 重新绑定，不能
            # 再按旧名称绑定，否则 ID5/6/7 会使用彼此的校准参数。
            raw_by_id = {
                int(data["id"]): data
                for raw_name, data in raw_calib.items()
                if raw_name.startswith("arm_left_")
            }
            calibration = {}
            for name, motor_id in MOTOR_IDS.items():
                if motor_id in raw_by_id:
                    data = raw_by_id[motor_id]
                    calibration[name] = MotorCalibration(
                        id=data["id"],
                        drive_mode=data["drive_mode"],
                        homing_offset=data["homing_offset"],
                        range_min=data["range_min"],
                        range_max=data["range_max"],
                    )
            logger.info("✅ 已按物理 ID 加载舵机校准: [1,2,3,4,5,7,6]")

        self.bus = FeetechMotorsBus(port=self.port, motors=motors, calibration=calibration)
        self.bus.connect()
        if calibration is None or any(name not in calibration for name in JOINT_NAMES):
            self.bus.disconnect()
            raise RuntimeError("缺少完整的ID1~7舵机校准，拒绝使用固定猜测范围")
        self.max_res = self.bus.model_resolution_table["sts3215"] - 1
        # set_half_turn_homings在用户摆好的物理中位写入int(4095/2)=2047。
        # range_min/max只用于限位，物理零位必须使用这个homing中心。
        self.zero_raw = int(self.max_res / 2)
        self.joint_limits = []
        for name in JOINT_NAMES:
            cal = calibration[name]
            self.joint_limits.append(
                (
                    (cal.range_min - self.zero_raw) * 360.0 / self.max_res,
                    (cal.range_max - self.zero_raw) * 360.0 / self.max_res,
                )
            )
        self._connected = True
        logger.info(f"✅ 左臂已连接: {self.port}")

        for name in JOINT_NAMES:
            self.bus.write("Operating_Mode", name, OperatingMode.POSITION.value)

    def lock_current_pose(self, q: np.ndarray):
        """把刚读取的姿态设为保持目标，然后开启并确认全部舵机扭矩。"""
        q = np.asarray(q, dtype=float).flatten()
        unsafe = [
            f"{JOINT_NAMES[i]}={q[i]:.1f}°"
            for i, (lo, hi) in enumerate(self.joint_limits)
            if not lo <= q[i] <= hi
        ]
        if unsafe:
            self.bus.disconnect()
            self._connected = False
            raise RuntimeError(
                "当前无扭矩姿态超出饲进安全范围，请扶稳机械臂并手动调整后重试: "
                + ", ".join(unsafe)
            )
        hold_raw = {
            name: int(round(self.zero_raw + float(pos) * self.max_res / 360.0))
            for name, pos in zip(JOINT_NAMES, q)
        }
        try:
            self.bus.sync_write("Goal_Position", hold_raw, normalize=False)
            # Feetech.enable_torque()还会逐个写Lock寄存器，任一无回包就会
            # 中断剩余ID。机械保持本身只依赖Torque_Enable，故直接同步写。
            self.torque_locked = True  # 从此处起按“可能已部分使能”进行清理
            self.bus.sync_write(
                "Torque_Enable", {name: 1 for name in JOINT_NAMES}, normalize=False
            )
            torque = self.bus.sync_read("Torque_Enable", normalize=False)
            if any(int(torque.get(name, 0)) != 1 for name in JOINT_NAMES):
                raise RuntimeError(f"扭矩使能读回不完整: {torque}")
        except BaseException:
            self.disconnect()
            raise
        logger.info("✅ 当前姿态已锁定，扭矩使能确认: ID1~7 = 1")

    def release_torque(self):
        """尽最大努力关闭全部舵机扭矩；单个ID失败不能阻止其他ID松开。"""
        if not self.bus:
            return
        values = {name: 0 for name in JOINT_NAMES}
        try:
            self.bus.sync_write("Torque_Enable", values, normalize=False)
        except Exception as exc:
            logger.warning(f"广播关闭扭矩失败，改为逐个重试: {exc}")
            for name in JOINT_NAMES:
                try:
                    self.bus.write("Torque_Enable", name, 0, num_retry=5)
                except Exception as motor_exc:
                    logger.error(f"{name}关闭扭矩失败: {motor_exc}")
        self.torque_locked = False

    def disconnect(self):
        if self.bus:
            try:
                self.release_torque()
                logger.info("已向ID1~7发送扭矩关闭命令，机械臂已松开")
            finally:
                # 已直接关闭Torque_Enable，避免disconnect再次逐个写Lock。
                self.bus.disconnect(disable_torque=False)
                self.torque_locked = False
                self._connected = False
                logger.info("左臂已断开")

    def get_joint_positions(self) -> np.ndarray:
        """读取以校准homing中位为0°的物理角度，直接给机器人模型。"""
        vals = []
        for name in JOINT_NAMES:
            raw = int(self.bus.read("Present_Position", name, normalize=False))
            vals.append((raw - self.zero_raw) * 360.0 / self.max_res)
        return np.array(vals, dtype=np.float32)

    def get_joint_goals(self) -> np.ndarray:
        """读取舵机当前保存的绝对Goal_Position，并转换为物理角度。"""
        vals = []
        for name in JOINT_NAMES:
            raw = int(self.bus.read("Goal_Position", name, normalize=False))
            vals.append((raw - self.zero_raw) * 360.0 / self.max_res)
        return np.array(vals, dtype=np.float64)

    def read_raw_register(self, register: str, joint_name: str) -> int:
        return int(self.bus.read(register, joint_name, normalize=False))

    def set_joint_positions(self, positions_deg: np.ndarray, duration: float = 0.5):
        """发送角度给硬件。"""
        positions_deg = np.asarray(positions_deg).flatten()
        assert len(positions_deg) == len(JOINT_NAMES)
        for i, (lo, hi) in enumerate(self.joint_limits):
            positions_deg[i] = np.clip(positions_deg[i], lo, hi)
        cmd_raw = {
            name: int(round(self.zero_raw + float(pos) * self.max_res / 360.0))
            for name, pos in zip(JOINT_NAMES, positions_deg)
        }
        self.bus.sync_write("Goal_Position", cmd_raw, normalize=False)

    def get_joint_position(self, joint_name: str) -> float:
        """只读单个舵机 Present_Position（度）。"""
        if joint_name not in JOINT_NAMES:
            raise ValueError(f"未知关节: {joint_name}")
        raw = int(self.bus.read("Present_Position", joint_name, normalize=False))
        return float((raw - self.zero_raw) * 360.0 / self.max_res)

    def set_joint_position(self, joint_name: str, position_deg: float) -> float:
        """只写单个舵机 Goal_Position，禁止为改夹爪而 sync_write 全臂。

        返回实际下发的限位后角度（度）。
        """
        if joint_name not in JOINT_NAMES:
            raise ValueError(f"未知关节: {joint_name}")
        idx = JOINT_NAMES.index(joint_name)
        lo, hi = self.joint_limits[idx]
        position_deg = float(np.clip(float(position_deg), lo, hi))
        raw = int(round(self.zero_raw + position_deg * self.max_res / 360.0))
        self.bus.write("Goal_Position", joint_name, raw, normalize=False)
        return position_deg

    def wait_for_command_response(
        self,
        start_deg: np.ndarray,
        goal_deg: np.ndarray,
        timeout: float = ACTUATOR_WAIT_TIMEOUT,
    ) -> tuple[np.ndarray, float]:
        """等待真实运动达到计划关节向量的主要部分，不假设固定0.35秒到位。"""
        start_deg = np.asarray(start_deg, dtype=float)
        goal_deg = np.asarray(goal_deg, dtype=float)
        requested = goal_deg - start_deg
        requested_control = requested[CONTROLLED_JOINT_INDICES]
        denominator = float(np.dot(requested_control, requested_control))
        begin = time.time()
        measured = self.get_joint_positions()
        while time.time() - begin < timeout:
            measured = self.get_joint_positions()
            actual_control = (measured - start_deg)[CONTROLLED_JOINT_INDICES]
            progress = (
                float(np.dot(actual_control, requested_control)) / denominator
                if denominator > 1e-12 else 1.0
            )
            remaining = np.max(
                np.abs((goal_deg - measured)[CONTROLLED_JOINT_INDICES])
            )
            if progress >= 0.70 or remaining <= 0.20:
                break
            time.sleep(0.08)
        return measured, time.time() - begin

# ---------------------------------------------------------------------------
# 目标检测（红色物品 + 黑色胶带）
# ---------------------------------------------------------------------------
def detect_red_object(
    frame: np.ndarray,
    reference: np.ndarray | None = None,
    save_debug: bool = True,
) -> np.ndarray | None:
    """检测红色物体。放宽阈值保证检出率，但排除典型误检（肤色/阴影）。"""
    if frame is None:
        return None
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # HSV 阈值：覆盖常见红色，同时排除低饱和/低亮度的肤色和阴影
    mask1 = cv2.inRange(hsv, np.array([0, 80, 50]), np.array([15, 255, 255]))
    mask2 = cv2.inRange(hsv, np.array([165, 80, 50]), np.array([180, 255, 255]))
    mask = cv2.bitwise_or(mask1, mask2)

    # 形态学：先开运算去小噪点，再闭运算填小洞
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # 调试：保存 mask 图（用于排查漏检）
    if save_debug:
        cv2.imwrite("/home/lenovo/lerobot_alohamini_lite/debug_red_mask.png", mask)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)

        # 面积过滤：排除极小噪点（<50），不排除远处的小目标
        if area < 50:
            continue

        M = cv2.moments(cnt)
        if M["m00"] <= 0:
            continue

        cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])

        # 简单形状过滤：排除过于细长的条状误检（比如红色电线/标签边缘）
        # 用外接矩形宽高比
        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = max(w, h) / (min(w, h) + 1e-6)
        if aspect_ratio > 8:  # 太细长的跳过
            continue

        candidates.append((area, np.array([cx, cy], dtype=np.float32)))

    if not candidates:
        return None
    if reference is None:
        area, point = max(candidates, key=lambda item: item[0])
    else:
        reference = np.asarray(reference, dtype=float)
        area, point = min(
            candidates, key=lambda item: np.linalg.norm(item[1] - reference)
        )
    print(f"  [红色检测] 面积={area:.0f}, 中心=({point[0]:.0f},{point[1]:.0f})")
    return point

def detect_black_tape(frame: np.ndarray, save_debug: bool = True) -> np.ndarray | None:
    """检测黑色胶带，带调试输出。"""
    if frame is None:
        return None
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # 黑色：低亮度，饱和度不限但不能太高（排除彩色阴影）
    mask = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 80, 60]))

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    if save_debug:
        cv2.imwrite("/home/lenovo/lerobot_alohamini_lite/debug_black_mask.png", mask)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 100 < area < 3000:  # 面积下限提高到 100
            M = cv2.moments(cnt)
            if M["m00"] > 0:
                cx, cy = int(M["m10"]/M["m00"]), int(M["m01"]/M["m00"])
                candidates.append((area, cx, cy))
                print(f"  [黑色检测] 面积={area:.0f}, 中心=({cx},{cy})")

    if not candidates:
        return None

    best = max(candidates, key=lambda x: x[0])
    return np.array([best[1], best[2]], dtype=np.float32)

def detect_target(
    frame: np.ndarray, reference: np.ndarray | None = None
) -> np.ndarray | None:
    """只检测红色目标，不回退到黑色胶带。"""
    return detect_red_object(frame, reference=reference)

# ---------------------------------------------------------------------------
# 伴随矩阵 Ad(T) (6x6)
# ---------------------------------------------------------------------------
def adjoint_matrix(T: np.ndarray) -> np.ndarray:
    """计算 [线速度, 角速度] 排列下的伴随矩阵。

    对 ``T_A2B = [R, p]``，它把 A 原点处、A 坐标表达的刚体
    twist 变换为 B 原点处、B 坐标表达的 twist：

        Ad = [[R, [p]x R],
              [0,       R]]
    """
    R = T[:3, :3]
    p = T[:3, 3]

    Ad = np.zeros((6, 6))
    Ad[:3, :3] = R
    Ad[3:, 3:] = R
    pxR = np.array([
        [0, -p[2], p[1]],
        [p[2], 0, -p[0]],
        [-p[1], p[0], 0]
    ]) @ R
    Ad[:3, 3:] = pxR

    return Ad

# ---------------------------------------------------------------------------
# 交互矩阵 L_e (2x6)
# ---------------------------------------------------------------------------
def interaction_matrix_components(
    uv: np.ndarray, fx: float, fy: float, cx: float, cy: float
) -> tuple[np.ndarray, np.ndarray]:
    """返回平移单位深度项和旋转项。

    对任意不在光轴中心的像素同样成立：
        pixel_velocity = (L_translation_unit / Z) @ v + L_rotation @ w
    """
    u, v = uv
    x = (u - cx) / fx
    y = (v - cy) / fy
    scale = np.diag([fx, fy])
    L_translation_unit = scale @ np.array([
        [-1.0, 0.0, x],
        [0.0, -1.0, y],
    ])
    L_rotation = scale @ np.array([
        [x * y,  -(1.0 + x * x),  y],
        [1.0 + y * y,  -x * y,   -x],
    ])
    return L_translation_unit, L_rotation


def interaction_matrix(uv: np.ndarray, Z: float, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """
    计算点特征的图像交互矩阵 L_e (2x6)，输出像素坐标速度。

    这里严格使用 OpenCV 相机坐标：+X 向图像右、+Y 向图像下、
    +Z 沿光轴向前。输出是像素速度 (du/dt, dv/dt)。
    """
    L_translation_unit, L_rotation = interaction_matrix_components(
        uv, fx, fy, cx, cy
    )
    return np.hstack([L_translation_unit / Z, L_rotation])

# ---------------------------------------------------------------------------
# 解析法 IBVS
# ---------------------------------------------------------------------------
class AnalyticIBVS:
    """基于解析法的图像雅可比IBVS控制器"""

    def __init__(
        self,
        arm: LeftArmInterface,
        cap: V4L2Camera,
        robot: AlohaMiniRobotModel,
        K: np.ndarray,
        T_ee2cam: np.ndarray,
        servo_gain: float = SERVO_GAIN,
        max_joint_vel: float = MAX_JOINT_VEL_DEG,
        depth_estimate: float = DEFAULT_DEPTH,
    ):
        self.arm = arm
        self.cap = cap
        self.robot = robot
        self.K = K
        self.fx, self.fy = K[0, 0], K[1, 1]
        self.cx, self.cy = K[0, 2], K[1, 2]
        self.T_ee2cam = T_ee2cam
        self.gain = servo_gain
        self.max_vel = max_joint_vel
        self.depth = depth_estimate
        self.depth_terms = deque(maxlen=DEPTH_WINDOW_SIZE)
        self.target_reference = None
        self.shoulder_lift_compensator = None
        if GRAVITY_MODEL_PATH.exists():
            try:
                self.shoulder_lift_compensator = ShoulderLiftCompensator(
                    GRAVITY_MODEL_PATH
                )
                logger.info(f"✅ 已加载ID2重力补偿模型: {GRAVITY_MODEL_PATH}")
            except Exception as exc:
                logger.warning(f"ID2重力补偿模型加载失败，使用累积Goal回退: {exc}")
        else:
            logger.warning("未找到ID2重力补偿模型，使用累积Goal回退")

        # 预计算 Ad(T_ee2cam)，因为它不随q变化
        self.Ad_ee2cam = adjoint_matrix(T_ee2cam)

    def get_target_pixel(
        self, reference: np.ndarray | None = None
    ) -> np.ndarray | None:
        ret, frame = self.cap.read()
        if not ret or frame is None:
            return None
        return detect_target(frame, reference=reference)

    def camera_twist_jacobian(self, q_deg: np.ndarray) -> np.ndarray:
        """关节速度 -> 相机坐标系下、相机原点处的twist。"""
        q_rad = np.radians(q_deg[:6])
        J_robot = self.robot.geometric_jacobian(q_rad)
        if not np.allclose(J_robot[:, 6], 0.0, atol=1e-12):
            raise RuntimeError("模型错误：ID6 gripper 的雅可比列必须严格为零")

        T_base2ee = self.robot.forward_kinematics(q_rad, return_all=False)
        R_ee2base = T_base2ee[:3, :3].T
        rotate_base_to_ee = np.zeros((6, 6))
        rotate_base_to_ee[:3, :3] = R_ee2base
        rotate_base_to_ee[3:, 3:] = R_ee2base
        J_robot_ee = rotate_base_to_ee @ J_robot
        return self.Ad_ee2cam @ J_robot_ee

    def image_jacobian_components(
        self, q_deg: np.ndarray, uv: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """返回 J_translation_unit 和 J_rotation，使 J=Jt/Z+Jr。"""
        J_camera = self.camera_twist_jacobian(q_deg)
        L_translation_unit, L_rotation = interaction_matrix_components(
            uv, self.fx, self.fy, self.cx, self.cy
        )
        J_translation_unit = L_translation_unit @ J_camera[:3, :]
        J_rotation = L_rotation @ J_camera[3:, :]
        return J_translation_unit, J_rotation

    def compute_image_jacobian(self, q_deg: np.ndarray, uv: np.ndarray) -> np.ndarray:
        """
        解析计算图像雅可比 J_image (2x7)

        正确链：
        1. 只旋转坐标表达：base 表达的 EE 原点速度 -> EE 表达
        2. Ad(T_ee2cam)：EE 原点速度 -> camera 原点速度并用 camera 表达
        3. L_e：camera twist -> 像素速度
        """
        J_translation_unit, J_rotation = self.image_jacobian_components(q_deg, uv)
        return J_translation_unit / self.depth + J_rotation

    def update_depth_from_motion(
        self,
        q_before_deg: np.ndarray,
        uv_before: np.ndarray,
        q_after_deg: np.ndarray,
        uv_after: np.ndarray,
    ) -> dict:
        """由一次真实小运动估计光轴深度Z，目标可位于任意图像位置。

        对运动中点线性化：dp = a/Z + b，其中a来自相机平移，b来自
        相机旋转。使用最近多次有效运动联合估计1/Z，再平滑更新。
        """
        q_before_deg = np.asarray(q_before_deg, dtype=float)
        q_after_deg = np.asarray(q_after_deg, dtype=float)
        uv_before = np.asarray(uv_before, dtype=float)
        uv_after = np.asarray(uv_after, dtype=float)
        dq_rad = np.radians(q_after_deg - q_before_deg)
        observed = uv_after - uv_before

        if np.linalg.norm(observed) > MAX_PIXEL_STEP:
            return {"accepted": False, "reason": "像素突跳过大，疑似跟错目标"}

        q_mid = 0.5 * (q_before_deg + q_after_deg)
        uv_mid = 0.5 * (uv_before + uv_after)
        J_translation_unit, J_rotation = self.image_jacobian_components(q_mid, uv_mid)
        a = J_translation_unit @ dq_rad
        b = J_rotation @ dq_rad
        translation_signal = float(np.linalg.norm(a / self.depth))
        if translation_signal < MIN_TRANSLATION_SIGNAL_PX:
            return {
                "accepted": False,
                "reason": "本步平移激励太小，不能可靠估深",
                "translation_signal_px": translation_signal,
            }

        y = observed - b
        denominator = float(np.dot(a, a))
        inverse_depth = float(np.dot(a, y) / denominator)
        if inverse_depth <= 0.0:
            return {"accepted": False, "reason": "估计得到非正深度"}

        raw_depth = 1.0 / inverse_depth
        fitted = a * inverse_depth + b
        residual = float(np.linalg.norm(observed - fitted))
        residual_limit = max(MAX_DEPTH_RESIDUAL_PX, 0.25 * float(np.linalg.norm(observed)))
        if residual > residual_limit:
            return {
                "accepted": False,
                "reason": "像素运动不能由单一静止目标深度解释",
                "raw_depth": raw_depth,
                "residual_px": residual,
            }
        if not MIN_DEPTH <= raw_depth <= MAX_DEPTH:
            return {
                "accepted": False,
                "reason": "估计深度超出安全范围",
                "raw_depth": raw_depth,
                "residual_px": residual,
            }

        self.depth_terms.append((a.copy(), y.copy()))
        numerator = sum(float(np.dot(ai, yi)) for ai, yi in self.depth_terms)
        denominator_window = sum(float(np.dot(ai, ai)) for ai, _ in self.depth_terms)
        window_inverse_depth = numerator / denominator_window
        window_depth = 1.0 / window_inverse_depth
        if not MIN_DEPTH <= window_depth <= MAX_DEPTH:
            return {"accepted": False, "reason": "联合深度估计超出安全范围"}

        # 单次最多改变当前值30%，随后再做EMA，防止偶发噪声突然放大动作。
        bounded_depth = float(np.clip(window_depth, 0.7 * self.depth, 1.3 * self.depth))
        old_depth = self.depth
        self.depth = (1.0 - DEPTH_UPDATE_ALPHA) * self.depth + DEPTH_UPDATE_ALPHA * bounded_depth
        return {
            "accepted": True,
            "old_depth": old_depth,
            "raw_depth": raw_depth,
            "window_depth": window_depth,
            "new_depth": self.depth,
            "translation_signal_px": translation_signal,
            "residual_px": residual,
        }

    @staticmethod
    def solve_joint_delta(
        J_image: np.ndarray,
        error: np.ndarray,
        damping: float = 0.3,
        active_indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """只用已实机验证的ID1/2/3/4/7求解；ID5和ID6严格锁定。"""
        if active_indices is None:
            active_indices = CONTROLLED_JOINT_INDICES
        active_indices = np.asarray(active_indices, dtype=int)
        J_control = J_image[:, active_indices]
        JJT = J_control @ J_control.T
        dq = np.zeros(J_image.shape[1], dtype=float)
        dq[active_indices] = J_control.T @ np.linalg.solve(
            JJT + damping**2 * np.eye(2), error
        )
        return dq

    def servo_to_target(self, max_iters: int = MAX_ITERATIONS):
        """主伺服循环"""
        target_uv = np.array([CAMERA_WIDTH / 2, CAMERA_HEIGHT / 2], dtype=np.float32)
        logger.info(f"🚀 开始解析法伺服，目标: 画面中心 {target_uv}")
        logger.info(f"   深度估计: {self.depth*100:.0f}cm")

        q = self.arm.get_joint_positions()
        # 不能把目标重置为实测角：承重关节需要Goal与Present之间的静态偏置
        # 才能产生抗重力力矩。后续视觉增量只累加到独立的绝对q_goal。
        q_goal = self.arm.get_joint_goals()
        history = []
        q_history = [q.copy()]
        missing_count = 0
        divergence_count = 0
        saturated_stall_count = 0
        wrong_motion_count = 0
        id2_desired_residual = 0.0
        id2_pending_model_goal = 0.0
        previous_q = None
        previous_p = None

        # 打印初始关节角
        logger.info("初始关节角度(度): " + ", ".join([f"{n}={v:.1f}" for n, v in zip(JOINT_NAMES, q)]))
        logger.info(
            "初始Goal-实测偏置(度): "
            + ", ".join(f"{n}={v:+.2f}" for n, v in zip(JOINT_NAMES, q_goal - q))
        )

        for step in range(max_iters):
            p = self.get_target_pixel(reference=self.target_reference)
            if p is None:
                missing_count += 1
                logger.warning(f"Step {step}: 无法检测目标")
                if missing_count >= 5:
                    logger.error("连续5帧无法检测目标，停止运动")
                    return False, history
                time.sleep(0.2)
                continue
            missing_count = 0

            # 让像素和关节角尽可能属于同一时刻。深度估计必须使用运动前后
            # 全部关节的实测变化，不能使用理论命令值。
            q = self.arm.get_joint_positions()
            if previous_q is not None and previous_p is not None:
                depth_result = self.update_depth_from_motion(
                    previous_q, previous_p, q, p
                )
                if depth_result["accepted"]:
                    logger.info(
                        "  在线深度: 单步=%.1fmm, 联合=%.1fmm, "
                        "使用值 %.1f→%.1fmm, 残差=%.1fpx",
                        depth_result["raw_depth"] * 1000.0,
                        depth_result["window_depth"] * 1000.0,
                        depth_result["old_depth"] * 1000.0,
                        depth_result["new_depth"] * 1000.0,
                        depth_result["residual_px"],
                    )
                else:
                    logger.info(f"  本步不更新深度: {depth_result['reason']}")
                    if "像素突跳过大" in depth_result["reason"]:
                        logger.error("疑似跟错红色区域，为安全起见停止继续运动")
                        return False, history

            self.target_reference = p.copy()

            error = target_uv - p
            error_norm = float(np.linalg.norm(error))
            history.append(error_norm)

            if len(history) >= 2 and error_norm > history[-2] + 5.0:
                divergence_count += 1
            else:
                divergence_count = 0
            if divergence_count >= 3:
                logger.error("像素误差连续3步明显增大，判定方向异常并停止")
                return False, history

            logger.info(
                f"Step {step:02d}: 像素=({p[0]:.1f},{p[1]:.1f}), "
                f"误差={error_norm:.1f}px, Z={self.depth*1000:.1f}mm"
            )

            if step % 5 == 0:
                try:
                    id2_temp = self.arm.read_raw_register(
                        "Present_Temperature", JOINT_NAMES[1]
                    )
                    id2_current = self.arm.read_raw_register(
                        "Present_Current", JOINT_NAMES[1]
                    )
                    id2_voltage = self.arm.read_raw_register(
                        "Present_Voltage", JOINT_NAMES[1]
                    )
                    logger.info(
                        "  ID2状态: 温度=%d°C, 电流raw=%d, 电压=%.1fV",
                        id2_temp, id2_current, id2_voltage / 10.0,
                    )
                    if id2_temp >= MAX_ID2_TEMPERATURE_C:
                        logger.error("ID2温度达到安全上限，停止饲进")
                        return False, history
                except Exception as exc:
                    logger.warning(f"读取ID2温度/电流失败，本轮继续保守运行: {exc}")

            # 详细打印当前各关节角度
            joint_str = ", ".join([f"{n}={v:.1f}" for n, v in zip(JOINT_NAMES, q)])
            logger.info(f"  当前关节: {joint_str}")

            if error_norm < PIXEL_TOLERANCE:
                logger.info(f"🎉 收敛！最终误差 {error_norm:.1f}px")
                return True, history

            # 解析计算图像雅可比
            J_image = self.compute_image_jacobian(q, p)
            active_indices = CONTROLLED_JOINT_INDICES.copy()
            if np.linalg.matrix_rank(J_image[:, active_indices]) < 2:
                logger.error("当前图像雅可比秩不足，停止运动以避免单向漂移")
                return False, history

            # 阻尼最小二乘
            # error = desired - current，因此 dq = J^+ error；这里不额外取反。
            dq = self.solve_joint_delta(J_image, error, active_indices=active_indices)

            # 缩放 + 限幅（转回度）
            dq_deg = np.degrees(dq)
            dq_deg = self.gain * dq_deg

            # 锁定ID5 wrist_roll与ID6 gripper。
            dq_deg[4] = 0.0
            dq_deg[6] = 0.0

            max_dq = np.max(np.abs(dq_deg[CONTROLLED_JOINT_INDICES]))
            if max_dq > self.max_vel:
                dq_deg[CONTROLLED_JOINT_INDICES] *= self.max_vel / max_dq

            # 已达到Goal-Present偏置上限且仍要求向外推的关节，本轮从求解器
            # 移除并重新分配给其余关节，不能继续把控制量浪费在饱和列上。
            current_goal_offset = q_goal - q
            saturated_indices = [
                idx for idx in active_indices
                if abs(current_goal_offset[idx])
                >= MAX_GOAL_TRACKING_OFFSET_DEG[idx] - 0.05
                and abs(dq_deg[idx]) > 1e-6
                and np.sign(dq_deg[idx]) == np.sign(current_goal_offset[idx])
            ]
            if saturated_indices:
                active_indices = np.array(
                    [idx for idx in active_indices if idx not in saturated_indices],
                    dtype=int,
                )
                if (
                    len(active_indices) < 2
                    or np.linalg.matrix_rank(J_image[:, active_indices]) < 2
                ):
                    logger.error(
                        "关节偏置饱和后剩余雅可比秩不足，无法安全重分配"
                    )
                    return False, history
                logger.warning(
                    "  Goal偏置饱和，冻结并重分配关节: "
                    + ", ".join(JOINT_NAMES[idx] for idx in saturated_indices)
                )
                dq = self.solve_joint_delta(
                    J_image, error, active_indices=active_indices
                )
                dq_deg = self.gain * np.degrees(dq)
                dq_deg[4] = 0.0
                dq_deg[6] = 0.0
                max_dq = np.max(np.abs(dq_deg[active_indices]))
                if max_dq > self.max_vel:
                    dq_deg[active_indices] *= self.max_vel / max_dq
                if 1 not in active_indices:
                    id2_desired_residual = 0.0
                    id2_pending_model_goal = 0.0

            predicted_pixel_delta = J_image @ np.radians(dq_deg)
            if float(np.dot(predicted_pixel_delta, error)) <= 0.0:
                logger.error("理论预测运动未指向目标误差方向，拒绝下发命令")
                return False, history
            logger.info(
                f"  预测像素变化: du={predicted_pixel_delta[0]:+.1f}, "
                f"dv={predicted_pixel_delta[1]:+.1f}"
            )

            # 打印各关节变化量
            dq_str = ", ".join([f"{n}={v:+.2f}" for n, v in zip(JOINT_NAMES, dq_deg)])
            logger.info(f"  期望实际关节变化量(dq): {dq_str}")

            # 运动学状态始终使用实测q；舵机目标则独立累加。这样承重关节的
            # Goal-Present抗重力偏置不会在每一轮被“q实测+dq”错误清零。
            previous_q = q.copy()
            previous_p = p.copy()
            goal_increment_deg = dq_deg.copy()
            if self.shoulder_lift_compensator is not None and 1 in active_indices:
                id2_desired_residual = float(np.clip(
                    id2_desired_residual + dq_deg[1],
                    -MAX_ID2_DESIRED_RESIDUAL_DEG,
                    MAX_ID2_DESIRED_RESIDUAL_DEG,
                ))
                compensation = self.shoulder_lift_compensator.inverse_goal_delta(
                    q, id2_desired_residual
                )
                if compensation["action"]:
                    desired_model_goal = compensation["goal_delta_deg"]
                    if (
                        abs(id2_pending_model_goal) > 1e-9
                        and np.sign(id2_pending_model_goal)
                        != np.sign(desired_model_goal)
                    ):
                        id2_pending_model_goal = 0.0
                    # 逆模型给出的是“从当前静态基准总共需要多少Goal变化”。
                    # 若上一轮尚未产生实际运动，只补发差额，不能重复累加全量。
                    goal_increment_deg[1] = (
                        desired_model_goal - id2_pending_model_goal
                    )
                    id2_pending_model_goal = desired_model_goal
                    logger.info(
                        "  ID2逆映射: 期望实际残差=%+.2f°, 所需总Goal变化=%+.2f°, "
                        "本轮补发=%+.2f°, 预计实际=%+.2f°, 姿态距离=%.2f",
                        id2_desired_residual,
                        desired_model_goal,
                        goal_increment_deg[1],
                        compensation["predicted_actual_deg"],
                        compensation["context_distance"],
                    )
                elif compensation["reason"] == "accumulate_deadzone_residual":
                    goal_increment_deg[1] = 0.0
                    logger.info(
                        "  ID2死区残差累计: 当前=%+.2f°, 可执行阈值=%.2f°",
                        id2_desired_residual,
                        compensation["action_threshold_deg"],
                    )
                else:
                    # 模型范围外不外推，保留原来的小步累积Goal策略。
                    id2_pending_model_goal = 0.0
                    goal_increment_deg[1] = dq_deg[1]
                    logger.warning(
                        "  ID2补偿模型回退: %s, 姿态距离=%.2f",
                        compensation["reason"],
                        compensation["context_distance"],
                    )
            if 2 in active_indices and abs(float(dq_deg[2])) > 1e-6:
                from visual_approach import id3_goal_delta

                id3_cmd = id3_goal_delta(q, float(dq_deg[2]))
                goal_increment_deg[2] = float(q[2] + id3_cmd - q_goal[2])
            q_goal[CONTROLLED_JOINT_INDICES] += goal_increment_deg[CONTROLLED_JOINT_INDICES]

            # 外层积分抗饱和：限制隐藏的绝对目标与真实机械臂之间的偏置。
            requested_offset = q_goal - q
            for idx in CONTROLLED_JOINT_INDICES:
                if int(idx) == 2:
                    continue
                limit = MAX_GOAL_TRACKING_OFFSET_DEG[idx]
                q_goal[idx] = q[idx] + np.clip(requested_offset[idx], -limit, limit)
            for idx, (lo, hi) in enumerate(self.arm.joint_limits):
                q_goal[idx] = np.clip(q_goal[idx], lo, hi)
            q_command = q_goal.copy()
            self.arm.set_joint_positions(q_command, duration=0.3)
            # q_goal已按校准范围限幅，保持积分器与实际下发的绝对目标一致。
            q_goal = q_command.copy()
            q_history.append(q_goal.copy())

            goal_offset = q_goal - q
            offset_str = ", ".join(
                f"{n}={v:+.2f}" for n, v in zip(JOINT_NAMES, goal_offset)
            )
            increment_str = ", ".join(
                f"{n}={v:+.2f}" for n, v in zip(JOINT_NAMES, goal_increment_deg)
            )
            logger.info("  本轮绝对Goal变化(度): " + increment_str)
            logger.info("  累积绝对Goal-实测偏置(度): " + offset_str)

            q_measured, actuator_wait = self.arm.wait_for_command_response(q, q_goal)
            time.sleep(WAIT_AFTER_MOVE)
            q_measured = self.arm.get_joint_positions()
            tracking_error = q_measured - q_goal
            logger.info(
                f"  舵机等待={actuator_wait:.2f}s, 实测-Goal(度): "
                + ", ".join(
                    f"{n}={v:+.2f}" for n, v in zip(JOINT_NAMES, tracking_error)
                )
            )

            actual_joint_delta = q_measured - q
            if self.shoulder_lift_compensator is not None and 1 in active_indices:
                id2_desired_residual = float(np.clip(
                    id2_desired_residual - actual_joint_delta[1],
                    -MAX_ID2_DESIRED_RESIDUAL_DEG,
                    MAX_ID2_DESIRED_RESIDUAL_DEG,
                ))
                if abs(id2_desired_residual) < 0.05:
                    id2_desired_residual = 0.0
                if abs(actual_joint_delta[1]) >= 0.10:
                    # 已形成可测实际运动；下一轮以新的真实状态作为静态基准。
                    id2_pending_model_goal = 0.0
                logger.info(
                    "  ID2按实测消减后的期望残差: %+.2f°",
                    id2_desired_residual,
                )
            actual_predicted_pixel = J_image @ np.radians(actual_joint_delta)
            planned_norm = float(np.linalg.norm(predicted_pixel_delta))
            actual_norm = float(np.linalg.norm(actual_predicted_pixel))
            actual_ratio = actual_norm / planned_norm if planned_norm > 1e-9 else 1.0
            direction_cosine = (
                float(
                    np.dot(actual_predicted_pixel, predicted_pixel_delta)
                    / (actual_norm * planned_norm)
                )
                if actual_norm > 1e-9 and planned_norm > 1e-9 else 1.0
            )
            toward_target = float(np.dot(actual_predicted_pixel, error)) > 0.0
            logger.info(
                "  按实测关节预测像素变化: du=%+.1f, dv=%+.1f, "
                "相对本轮需求完成比=%.2f, 方向余弦=%+.3f",
                actual_predicted_pixel[0], actual_predicted_pixel[1],
                actual_ratio, direction_cosine,
            )

            pushing_at_limit = any(
                abs(goal_offset[idx]) >= MAX_GOAL_TRACKING_OFFSET_DEG[idx] - 0.05
                and np.sign(dq_deg[idx]) == np.sign(goal_offset[idx])
                for idx in CONTROLLED_JOINT_INDICES
                if abs(dq_deg[idx]) > 1e-6
            )
            made_progress = (
                actual_norm >= 1.0
                and toward_target
                and direction_cosine >= 0.0
            )
            if made_progress:
                saturated_stall_count = 0
                wrong_motion_count = 0
            else:
                if pushing_at_limit:
                    saturated_stall_count += 1
                    logger.warning(
                        "  Goal偏置已到安全上限且尚无有效进展 (%d/%d)",
                        saturated_stall_count, MAX_SATURATED_STALL_STEPS,
                    )
                else:
                    saturated_stall_count = 0
                    logger.warning("  本轮运动不足，保留累积Goal并在下一帧继续修正")

                if actual_norm >= 2.0 and not toward_target:
                    wrong_motion_count += 1
                else:
                    wrong_motion_count = 0

            if wrong_motion_count >= MAX_WRONG_MOTION_STEPS:
                logger.error("实测运动连续2步明显远离目标，停止累积Goal")
                return False, history
            if saturated_stall_count >= MAX_SATURATED_STALL_STEPS:
                logger.error("Goal偏置达到安全上限后连续3步仍无有效运动，停止")
                return False, history

            # 下一帧检测参考使用实际关节响应预测的位置，而非未完成的命令位置。
            self.target_reference = np.clip(
                p + actual_predicted_pixel,
                [0.0, 0.0],
                [CAMERA_WIDTH - 1.0, CAMERA_HEIGHT - 1.0],
            )

        logger.warning(f"⏱️ 达到最大迭代次数 {max_iters}")
        return False, history


# ---------------------------------------------------------------------------
# 主程序
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("  解析法 IBVS 测试 - 左臂")
    print("=" * 70)
    print("\n📋 前置要求:")
    print("  1. 已完成相机内参标定")
    print("  2. 已完成手眼标定")
    print("  3. 凳子上放置红色物品作为目标")
    print("=" * 70)

    # 加载标定参数
    intrinsics_path = Path.home() / ".cache/lerobot/camera_intrinsics.npz"
    handeye_path = Path.home() / ".cache/lerobot/hand_eye_calibration.npz"

    if not intrinsics_path.exists():
        logger.error(f"内参文件不存在: {intrinsics_path}")
        logger.error("请先运行 calibrate_camera_intrinsics.py")
        sys.exit(1)
    if not handeye_path.exists():
        logger.error(f"手眼标定文件不存在: {handeye_path}")
        logger.error("请先运行 calibrate_hand_eye.py")
        sys.exit(1)

    data_k = np.load(intrinsics_path)
    K = data_k["K"]
    fx, fy = data_k["fx"], data_k["fy"]
    cx, cy = data_k["cx"], data_k["cy"]
    logger.info(f"✅ 内参: fx={fx:.1f}, fy={fy:.1f}, cx={cx:.1f}, cy={cy:.1f}")

    data_he = np.load(handeye_path)
    T_ee2cam = data_he["T_ee2cam"]
    tip_in_camera = T_ee2cam[:3, 3]
    optical_intersection_in_camera = T_ee2cam @ np.array([0.040, 0.0, 0.0, 1.0])
    if not np.allclose(
        optical_intersection_in_camera[:3], [0.0, 0.0, 0.175], atol=0.002
    ):
        logger.error(
            "手眼外参不符合实物：透镜中心到空中交点的距离应为17.5cm，"
            "该交点应位于爪尖外侧4cm的手掌中线上。"
            f" tip_cam={np.round(tip_in_camera, 4)}, "
            f"intersection_cam={np.round(optical_intersection_in_camera[:3], 4)}"
        )
        sys.exit(1)
    logger.info(f"✅ 手眼标定已加载")
    logger.info(f"   爪尖在相机坐标: {np.round(tip_in_camera, 4)} m")
    logger.info(
        "   光轴/手掌中线交点在相机坐标: "
        f"{np.round(optical_intersection_in_camera[:3], 4)} m"
    )

    input("\n按回车开始连接硬件...")

    # 连接机械臂
    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    try:
        arm.connect()
        logger.info("读取无扭矩当前关节角...")
        initial_q = arm.get_joint_positions()
        logger.info(
            "锁定参考角度（仅用于无冲击接管）(度): "
            + ", ".join(f"{n}={v:.1f}" for n, v in zip(JOINT_NAMES, initial_q))
        )
        arm.lock_current_pose(initial_q)
    except Exception as e:
        logger.error(f"左臂连接失败: {e}")
        sys.exit(1)

    # 连接摄像头
    cap = V4L2Camera(CAMERA_DEVICE, width=CAMERA_WIDTH, height=CAMERA_HEIGHT)
    try:
        cap.connect()
    except Exception as e:
        logger.error(f"摄像头连接失败: {e}")
        arm.disconnect()
        sys.exit(1)

    cleanup_state = {"done": False}
    def cleanup_hardware():
        if cleanup_state["done"]:
            return
        cleanup_state["done"] = True
        try:
            cap.release()
        except Exception:
            pass
        try:
            arm.disconnect()
        except Exception:
            pass
    atexit.register(cleanup_hardware)

    input("\n姿态已经锁定，请慢慢松手；确认机械臂保持稳定后按回车寻找红色目标...")
    settled_q = arm.get_joint_positions()
    logger.info(
        "松手并稳定后的饲进初始关节角度(度): "
        + ", ".join(f"{n}={v:.1f}" for n, v in zip(JOINT_NAMES, settled_q))
    )

    # 预热
    for _ in range(5):
        cap.read()
        time.sleep(0.1)

    # 机器人模型
    robot = AlohaMiniRobotModel()

    # 抓取一帧确认目标
    print("\n📷 检查目标物...")
    ret, frame = cap.read()
    if not ret or frame is None:
        logger.error("无法读取摄像头")
        arm.disconnect()
        cap.release()
        sys.exit(1)

    p = detect_target(frame)
    if p is None:
        logger.error("未检测到目标物，请放置红色物品")
        arm.disconnect()
        cap.release()
        sys.exit(1)

    # 保存预览
    annotated = frame.copy()
    cv2.circle(annotated, (int(p[0]), int(p[1])), 10, (0, 0, 255), 2)
    save_path = "/home/lenovo/lerobot_alohamini_lite/analytic_ibvs_frame.png"
    cv2.imwrite(save_path, annotated)
    print(f"\n📷 检测到目标: ({int(p[0])}, {int(p[1])})")
    print(f"   画面已保存: {save_path}")

    input("\n确认无误后按回车开始伺服...")

    # 创建IBVS控制器并运行
    ibvs = AnalyticIBVS(arm, cap, robot, K, T_ee2cam)
    try:
        success, history = ibvs.servo_to_target()
    except KeyboardInterrupt:
        logger.warning("收到Ctrl+C，已停止继续下发运动命令")
        success, history = False, []

    # 结果
    print("\n" + "=" * 70)
    print("  伺服结果")
    print("=" * 70)
    print(f"  收敛: {'✅ 成功' if success else '❌ 失败'}")
    if history:
        print(f"  初始误差: {history[0]:.1f} px")
        print(f"  最终误差: {history[-1]:.1f} px")
        print(f"  迭代次数: {len(history)}")
    print("=" * 70)

    cleanup_hardware()
    logger.info("测试结束")


if __name__ == "__main__":
    main()
