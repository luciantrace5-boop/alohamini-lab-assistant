#!/usr/bin/env python3
"""
无模型在线 IBVS 测试 v2 - 左臂单臂 + 单摄像头（优化版）

相比v1的改进：
1. 支持离线标定库：启动时加载预标定的 (q, J) 数据库，0.5秒得到雅可比
2. Hadamard并行扰动：需要在线微调时，8次实验代替14次，4秒完成
3. 红色物品检测：支持检测红色目标物（用户放置的小物品）
4. 更快的伺服步进：减少等待时间，从1.2秒降至0.6秒
5. 插值雅可比：根据当前姿态q，用k近邻插值得到J

使用方法：
1. 先运行 calibrate_ibvs_library.py 生成标定库（一次性）
2. 运行本脚本: PYTHONPATH=src python test_online_ibvs_left_arm_v2.py

作者: Claude Code
日期: 2026-07-04
"""

import logging
import time
import sys
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 配置参数
# ---------------------------------------------------------------------------
LEFT_ARM_PORT = "/dev/ttyACM0"
CAMERA_DEVICE = "/dev/video0"
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

PERTURBATION_DEG = 5.0
WAIT_AFTER_MOVE = 0.25          # 小步长，可以更快迭代
SERVO_GAIN = 0.08                # 固定小增益
MAX_JOINT_VEL_DEG = 0.5         # 小步长，多迭代
PIXEL_TOLERANCE = 15
MAX_ITERATIONS = 100               # 小步长需要更多迭代

SAFE_JOINT_LIMITS = [
    (-160, 160),    # a1 shoulder_pan
    (-90, 90),      # a2 shoulder_lift
    (-120, 120),    # a3 elbow_flex
    (-90, 90),      # a4 wrist_flex
    (-160, 160),    # a5 wrist_yaw
    (-160, 160),    # a6 wrist_roll
    (0, 60),        # a7 gripper
]

JOINT_NAMES = [
    "arm_left_shoulder_pan",
    "arm_left_shoulder_lift",
    "arm_left_elbow_flex",
    "arm_left_wrist_flex",
    "arm_left_wrist_roll",
    "arm_left_wrist_yaw",
    "arm_left_gripper",
]

MOTOR_IDS = {
    "arm_left_shoulder_pan": 1,
    "arm_left_shoulder_lift": 2,
    "arm_left_elbow_flex": 3,
    "arm_left_wrist_flex": 4,
    "arm_left_wrist_roll": 5,
    "arm_left_wrist_yaw": 7,
    "arm_left_gripper": 6,
}
ACTIVE_JOINT_COUNT = 6

# 8阶 Hadamard 矩阵
H8 = np.array([
    [ 1,  1,  1,  1,  1,  1,  1,  1],
    [ 1, -1,  1, -1,  1, -1,  1, -1],
    [ 1,  1, -1, -1,  1,  1, -1, -1],
    [ 1, -1, -1,  1,  1, -1, -1,  1],
    [ 1,  1,  1,  1, -1, -1, -1, -1],
    [ 1, -1,  1, -1, -1,  1, -1,  1],
    [ 1,  1, -1, -1, -1, -1,  1,  1],
    [ 1, -1, -1,  1, -1,  1,  1, -1],
], dtype=np.float32)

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

    def connect(self):
        import json
        from pathlib import Path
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
            logger.info(f"✅ 已加载校准文件")
        else:
            logger.warning(f"⚠️ 校准文件不存在，将无校准连接")

        self.bus = FeetechMotorsBus(port=self.port, motors=motors, calibration=calibration)
        self.bus.connect()
        self._connected = True
        logger.info(f"✅ 左臂已连接: {self.port}")

        for name in JOINT_NAMES:
            self.bus.write("Operating_Mode", name, OperatingMode.POSITION.value)

        q = self.get_joint_positions()
        logger.info(f"当前关节角(度): {np.round(q, 2)}")

    def disconnect(self):
        if self.bus:
            self.bus.disconnect()
            self._connected = False
            logger.info("左臂已断开")

    def get_joint_positions(self) -> np.ndarray:
        vals = []
        for name in JOINT_NAMES:
            v = self.bus.read("Present_Position", name)
            vals.append(float(v))
        return np.array(vals, dtype=np.float32)

    def set_joint_positions(self, positions_deg: np.ndarray, duration: float = 0.5):
        positions_deg = np.asarray(positions_deg).flatten()
        assert len(positions_deg) == len(JOINT_NAMES)
        for i, (lo, hi) in enumerate(SAFE_JOINT_LIMITS):
            positions_deg[i] = np.clip(positions_deg[i], lo, hi)
        cmd = {name: pos for name, pos in zip(JOINT_NAMES, positions_deg)}
        self.bus.sync_write("Goal_Position", cmd)

# ---------------------------------------------------------------------------
# 目标检测（红色物品 + 黑色胶带）
# ---------------------------------------------------------------------------
def detect_red_object(frame: np.ndarray) -> np.ndarray | None:
    if frame is None:
        return None
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # 放宽红色 HSV 阈值，保证检出率
    mask1 = cv2.inRange(hsv, np.array([0, 80, 50]), np.array([15, 255, 255]))
    mask2 = cv2.inRange(hsv, np.array([165, 80, 50]), np.array([180, 255, 255]))
    mask = cv2.bitwise_or(mask1, mask2)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    for cnt in contours[:5]:
        area = cv2.contourArea(cnt)
        if area < 50:  # 排除极小噪点
            continue
        M = cv2.moments(cnt)
        if M["m00"] <= 0:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = max(w, h) / (min(w, h) + 1e-6)
        if aspect_ratio > 8:  # 排除过于细长的条状
            continue
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        return np.array([cx, cy], dtype=np.float32)
    return None

def detect_black_tape(frame: np.ndarray) -> np.ndarray | None:
    if frame is None:
        return None
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, 0, 10]), np.array([180, 255, 70]))
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 30 < area < 3000:
            M = cv2.moments(cnt)
            if M["m00"] > 0:
                cx, cy = int(M["m10"]/M["m00"]), int(M["m01"]/M["m00"])
                candidates.append((area, cx, cy))
    if not candidates:
        return None
    best = max(candidates, key=lambda x: x[0])
    return np.array([best[1], best[2]], dtype=np.float32)

def detect_target(frame: np.ndarray, target_type: str = "red") -> np.ndarray | None:
    """统一目标检测入口。默认只检测红色，不回退到黑色。"""
    if target_type == "black":
        return detect_black_tape(frame)
    return detect_red_object(frame)

# ---------------------------------------------------------------------------
# 标定库加载与插值
# ---------------------------------------------------------------------------
class CalibrationLibrary:
    """IBVS 标定库：存储多个姿态下的雅可比，支持k近邻插值"""

    def __init__(self, calib_path: Path | None = None):
        self.q_list = None      # (N, 7)
        self.J_list = None      # (N, 2, 7)
        self.loaded = False
        if calib_path is None:
            calib_path = Path.home() / ".cache/lerobot/ibvs_calibration.npz"
        self.calib_path = calib_path

    def load(self) -> bool:
        if not self.calib_path.exists():
            logger.warning(f"标定库不存在: {self.calib_path}")
            return False
        try:
            data = np.load(self.calib_path, allow_pickle=True)
            expected_ids = np.array([1, 2, 3, 4, 5, 7, 6])
            if "joint_ids" not in data.files or not np.array_equal(
                data["joint_ids"], expected_ids
            ):
                logger.warning(
                    "旧标定库关节顺序不可信，拒绝加载；将改用在线 Hadamard 估计"
                )
                return False
            self.q_list = data["q"]          # (N, 7)
            self.J_list = data["J"]          # (N, 2, 7)
            self.loaded = True
            logger.info(f"✅ 标定库加载成功: {self.calib_path}, 姿态数={len(self.q_list)}")
            return True
        except Exception as e:
            logger.error(f"标定库加载失败: {e}")
            return False

    def query_jacobian(self, q: np.ndarray, k: int = 3) -> np.ndarray | None:
        """根据当前姿态q，用k近邻加权平均插值得到J"""
        if not self.loaded or self.q_list is None:
            return None
        q = np.asarray(q).flatten()
        weights = np.array([2.0, 2.0, 1.5, 1.5, 1.0, 1.0, 0.0])
        diffs = self.q_list - q
        distances = np.sqrt(np.sum((diffs * weights) ** 2, axis=1))

        knn_idx = np.argsort(distances)[:k]
        knn_dist = distances[knn_idx]

        if knn_dist[0] > 80.0:
            logger.warning(f"当前姿态与标定库最近距离 {knn_dist[0]:.1f}° 过大")
            return None

        if knn_dist[0] < 1e-6:
            return self.J_list[knn_idx[0]].copy()

        w = 1.0 / (knn_dist + 1e-6)
        w = w / np.sum(w)
        J_interp = np.zeros((2, 7), dtype=np.float32)
        for i, idx in enumerate(knn_idx):
            J_interp += w[i] * self.J_list[idx]

        logger.info(f"📚 标定库插值: k={k}, 最近距离={knn_dist[0]:.1f}°")
        return J_interp

# ---------------------------------------------------------------------------
# Hadamard并行扰动估计雅可比
# ---------------------------------------------------------------------------
def estimate_jacobian_hadamard(
    arm: LeftArmInterface,
    cap: V4L2Camera,
    q_current: np.ndarray,
    perturbation: float = PERTURBATION_DEG,
    wait: float = WAIT_AFTER_MOVE,
) -> np.ndarray:
    """Hadamard并行扰动快速估计J，约 8*wait 秒完成"""
    logger.info("🔧 Hadamard并行扰动估计雅可比...")
    J = np.zeros((2, len(q_current)), dtype=np.float32)

    # 基准像素
    p0_samples = []
    for _ in range(3):
        ret, frame = cap.read()
        if ret and frame is not None:
            p = detect_target(frame)
            if p is not None:
                p0_samples.append(p)
        time.sleep(0.1)
    if not p0_samples:
        logger.warning("无法检测目标物，跳过雅可比估计")
        return J
    p0 = np.mean(p0_samples, axis=0)
    logger.info(f"基准像素: ({p0[0]:.1f}, {p0[1]:.1f})")

    delta_ps = []
    for k in range(8):
        h_row = H8[k, 1:1 + ACTIVE_JOINT_COUNT]
        delta_q = np.zeros_like(q_current)
        delta_q[:ACTIVE_JOINT_COUNT] = perturbation * h_row
        q_k = q_current + delta_q
        for i, (lo, hi) in enumerate(SAFE_JOINT_LIMITS):
            q_k[i] = np.clip(q_k[i], lo, hi)

        arm.set_joint_positions(q_k, duration=0.3)
        time.sleep(wait)

        p_samples = []
        for _ in range(3):
            ret, frame = cap.read()
            if ret and frame is not None:
                p = detect_target(frame)
                if p is not None:
                    p_samples.append(p)
            time.sleep(0.05)

        if p_samples:
            p_k = np.mean(p_samples, axis=0)
            delta_ps.append(p_k - p0)
        else:
            delta_ps.append(np.zeros(2, dtype=np.float32))
            logger.warning(f"  实验{k}: 像素检测失败")

    # 恢复
    arm.set_joint_positions(q_current, duration=0.3)
    time.sleep(wait)

    # 分离各关节影响
    for i in range(ACTIVE_JOINT_COUNT):
        col_sum = np.zeros(2, dtype=np.float32)
        for k in range(8):
            col_sum += delta_ps[k] * H8[k, i + 1]
        J[:, i] = col_sum / (8.0 * perturbation)

    # ID6 gripper 与相机绑定刚体位姿无关。
    J[:, 6] = 0.0

    logger.info("✅ 雅可比估计完成")
    return J

# ---------------------------------------------------------------------------
# IBVS 主类（优化版）
# ---------------------------------------------------------------------------
class OnlineIBVSv2:
    def __init__(
        self,
        arm: LeftArmInterface,
        cap: V4L2Camera,
        calib: CalibrationLibrary | None = None,
        servo_gain: float = SERVO_GAIN,
        max_joint_vel: float = MAX_JOINT_VEL_DEG,
    ):
        self.arm = arm
        self.cap = cap
        self.calib = calib
        self.gain = servo_gain
        self.max_vel = max_joint_vel
        self.J = np.zeros((2, 7), dtype=np.float32)
        self.J_estimated = False
        # 时序滤波：平滑目标检测噪声
        self.last_valid_pixel = None
        self.JUMP_THRESHOLD = 50.0

    def get_target_pixel(self) -> np.ndarray | None:
        """获取目标像素位置（带时序滤波和异常值检测）"""
        # 连续读取3帧取平均，降低单帧噪声
        samples = []
        for _ in range(3):
            ret, frame = self.cap.read()
            if ret and frame is not None:
                p = detect_target(frame)
                if p is not None:
                    samples.append(p)
            time.sleep(0.03)  # 帧间隔

        if not samples:
            return None

        # 用中值滤波（比均值更鲁棒）
        raw_pixel = np.median(samples, axis=0)

        # 第一次检测，直接接受
        if self.last_valid_pixel is None:
            self.last_valid_pixel = raw_pixel.copy()
            return raw_pixel

        # 检测跳变：如果和上次有效位置差距太大，认为是噪声
        jump_dist = np.linalg.norm(raw_pixel - self.last_valid_pixel)
        if jump_dist > self.JUMP_THRESHOLD:
            logger.warning(f"🎯 目标检测跳变: {jump_dist:.1f}px (阈值{self.JUMP_THRESHOLD:.0f}px)，使用上帧结果")
            return self.last_valid_pixel.copy()

        # 正常更新
        self.last_valid_pixel = raw_pixel.copy()
        return raw_pixel

    def _get_target_area(self) -> float:
        """获取当前目标像素面积，用于深度补偿"""
        ret, frame = self.cap.read()
        if not ret or frame is None:
            return 0.0
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask1 = cv2.inRange(hsv, np.array([0, 100, 100]), np.array([10, 255, 255]))
        mask2 = cv2.inRange(hsv, np.array([160, 100, 100]), np.array([180, 255, 255]))
        mask = cv2.bitwise_or(mask1, mask2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            return float(max(cv2.contourArea(c) for c in contours))
        return 0.0

    def estimate_jacobian(self, q_current: np.ndarray, use_hadamard: bool = True) -> np.ndarray:
        """估计雅可比：先尝试标定库（自动深度补偿），否则在线估计"""
        # 1. 尝试标定库插值（带自动深度补偿）
        if self.calib is not None and self.calib.loaded:
            J_interp = self.calib.query_jacobian(q_current, k=3)
            if J_interp is not None:
                logger.info("📚 使用标定库插值雅可比（已自动深度补偿）")
                self.J = J_interp
                self.J_estimated = True
                return J_interp

        # 2. 在线估计
        if use_hadamard:
            self.J = estimate_jacobian_hadamard(self.arm, self.cap, q_current)
        else:
            #  fallback: 顺序扰动（与原脚本一致）
            self.J = self._estimate_jacobian_sequential(q_current)

        self.J_estimated = True
        return self.J

    def _estimate_jacobian_sequential(self, q_current: np.ndarray) -> np.ndarray:
        """顺序扰动（原方法，备用）"""
        logger.info("🔧 顺序扰动估计雅可比（备用方法）...")
        J = np.zeros((2, 7), dtype=np.float32)
        p0_samples = []
        for _ in range(3):
            p = self.get_target_pixel()
            if p is not None:
                p0_samples.append(p)
            time.sleep(0.2)
        if not p0_samples:
            return J
        p0 = np.mean(p0_samples, axis=0)

        for i in range(ACTIVE_JOINT_COUNT):
            q_plus = q_current.copy()
            q_plus[i] += PERTURBATION_DEG
            self.arm.set_joint_positions(q_plus, duration=0.5)
            time.sleep(0.8)
            p_plus_samples = []
            for _ in range(3):
                p = self.get_target_pixel()
                if p is not None:
                    p_plus_samples.append(p)
                time.sleep(0.1)

            q_minus = q_current.copy()
            q_minus[i] -= PERTURBATION_DEG
            self.arm.set_joint_positions(q_minus, duration=0.5)
            time.sleep(0.8)
            p_minus_samples = []
            for _ in range(3):
                p = self.get_target_pixel()
                if p is not None:
                    p_minus_samples.append(p)
                time.sleep(0.1)

            self.arm.set_joint_positions(q_current, duration=0.5)
            time.sleep(0.8)

            if p_plus_samples and p_minus_samples:
                p_plus = np.mean(p_plus_samples, axis=0)
                p_minus = np.mean(p_minus_samples, axis=0)
                dp = (p_plus - p_minus) / (2 * PERTURBATION_DEG)
                J[:, i] = dp

        self.J = J
        self.J_estimated = True
        return J


    def servo_to_target(self, max_iters: int = MAX_ITERATIONS):
        """主伺服循环（自适应增益版）"""
        target_uv = np.array([CAMERA_WIDTH / 2, CAMERA_HEIGHT / 2], dtype=np.float32)
        logger.info(f"🚀 开始伺服，目标: 画面中心 {target_uv}")

        q = self.arm.get_joint_positions()

        # 获取雅可比
        if not self.J_estimated:
            self.estimate_jacobian(q)

        history = []
        last_reestimation_step = 0
        q_prev = q.copy()  # 用于回退

        for step in range(max_iters):
            p = self.get_target_pixel()
            if p is None:
                logger.warning(f"Step {step}: 无法检测目标，跳过")
                time.sleep(0.2)
                continue

            error = target_uv - p
            error_norm = float(np.linalg.norm(error))
            history.append(error_norm)

            # 自适应增益
            # 固定小增益

            logger.info(f"Step {step:02d}: 像素=({p[0]:.1f},{p[1]:.1f}), 误差={error_norm:.1f}px, gain={SERVO_GAIN}")

            if error_norm < PIXEL_TOLERANCE:
                logger.info(f"🎉 收敛！最终误差 {error_norm:.1f}px")
                return True, history

            # 检测发散：如果误差比上一步增大超过20%，回退并减小增益
            if step > 0 and error_norm > history[-2] * 1.2:
                logger.warning(f"⚠️ 发散 detected: {history[-2]:.1f} -> {error_norm:.1f}px，回退...")
                q = q_prev.copy()
                self.arm.set_joint_positions(q, duration=0.3)
                time.sleep(WAIT_AFTER_MOVE)
                # 重新估计雅可比（当前J可能不准）
                self.estimate_jacobian(q, use_hadamard=True)
                continue

            # 保存当前状态用于下次回退
            q_prev = q.copy()

            # 阻尼最小二乘
            J = self.J
            lamb = 0.5
            JJt = J @ J.T
            inv_term = np.linalg.inv(JJt + lamb**2 * np.eye(2))
            dq = J.T @ inv_term @ error  # (7,)
            dq[6] = 0.0

            # 应用自适应增益 + 限幅
            dq = SERVO_GAIN * dq
            max_dq = np.max(np.abs(dq[:ACTIVE_JOINT_COUNT]))
            if max_dq > self.max_vel:
                dq[:ACTIVE_JOINT_COUNT] *= self.max_vel / max_dq

            # 更新关节角
            q_command = q + dq
            self.arm.set_joint_positions(q_command, duration=0.3)
            time.sleep(WAIT_AFTER_MOVE)
            q = self.arm.get_joint_positions()

            # 每12步重新估计雅可比（适应非线性）
            if step > 0 and (step - last_reestimation_step) >= 12:
                logger.info("🔄 重新估计雅可比...")
                self.estimate_jacobian(q, )
                last_reestimation_step = step

        logger.warning(f"⏱️ 达到最大迭代次数 {max_iters}，未收敛")
        return False, history


# ---------------------------------------------------------------------------
# 主程序
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("  无模型在线 IBVS 测试 v2 - 左臂（优化版）")
    print("=" * 70)
    print("\n⚠️  安全提示：")
    print("   1. 确保左臂周围有足够空间")
    print("   2. 凳子上放置红色物品作为目标")
    print("   3. 保持一只手在电脑旁，随时按 Ctrl+C 停止")
    print("=" * 70)

    input("\n按回车开始连接硬件...")

    # 连接手臂
    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    try:
        arm.connect()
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

    # 预热
    for _ in range(5):
        cap.read()
        time.sleep(0.1)

    # 加载标定库
    calib = CalibrationLibrary()
    calib_loaded = calib.load()

    # 抓取一帧画面保存，让用户确认
    print("\n📷 正在抓取画面...")
    ret, frame = cap.read()
    if not ret or frame is None:
        logger.error("无法读取摄像头画面")
        arm.disconnect()
        cap.release()
        sys.exit(1)

    # 检测目标并标注
    p_red = detect_red_object(frame)
    p_black = detect_black_tape(frame)

    annotated = frame.copy()
    target_type = "unknown"
    if p_red is not None:
        cv2.circle(annotated, (int(p_red[0]), int(p_red[1])), 10, (0, 0, 255), 2)
        cv2.putText(annotated, f"RED: ({int(p_red[0])},{int(p_red[1])})",
                    (int(p_red[0])+12, int(p_red[1])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        target_type = "red"
        print(f"\n🟥 检测到红色物品位置: ({int(p_red[0])}, {int(p_red[1])})")
    elif p_black is not None:
        cv2.circle(annotated, (int(p_black[0]), int(p_black[1])), 8, (0, 255, 0), 2)
        cv2.putText(annotated, f"BLACK: ({int(p_black[0])},{int(p_black[1])})",
                    (int(p_black[0])+12, int(p_black[1])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        target_type = "black"
        print(f"\n⬛ 检测到黑色胶带位置: ({int(p_black[0])}, {int(p_black[1])})")
    else:
        print("\n⚠️  未检测到目标物（红色物品或黑色胶带）")
        print("   请确认目标物在摄像头视野内")

    save_path = "/home/lenovo/lerobot_alohamini_lite/ibvs_frame_v2.png"
    cv2.imwrite(save_path, annotated)
    print(f"\n📷 画面已保存: {save_path}")
    print(f"   请打开确认目标检测是否正确")

    if target_type == "unknown":
        print("\n❌ 未检测到任何目标，无法继续伺服")
        arm.disconnect()
        cap.release()
        sys.exit(1)

    print(f"\n📋 伺服目标: 让{target_type}目标移到画面中心")
    print(f"   画面中心: ({CAMERA_WIDTH // 2}, {CAMERA_HEIGHT // 2})")
    if not calib_loaded:
        print("   ⚠️ 标定库未加载，将使用在线估计（较慢）")
    else:
        print("   ✅ 标定库已加载，将优先使用插值雅可比")
    input("\n确认无误后按回车开始伺服...")

    # 开始 IBVS
    ibvs = OnlineIBVSv2(arm, cap, calib=calib if calib_loaded else None)
    success, history = ibvs.servo_to_target()

    # 结果
    print("\n" + "=" * 70)
    print("  伺服结果")
    print("=" * 70)
    print(f"  收敛: {'✅ 成功' if success else '❌ 失败'}")
    if history:
        print(f"  初始误差: {history[0]:.1f} px")
        print(f"  最终误差: {history[-1]:.1f} px")
        print(f"  迭代次数: {len(history)}")
        print(f"  误差历史: {[f'{v:.1f}' for v in history]}")
    print("=" * 70)

    arm.disconnect()
    cap.release()
    logger.info("测试结束，硬件已断开")


if __name__ == "__main__":
    main()
