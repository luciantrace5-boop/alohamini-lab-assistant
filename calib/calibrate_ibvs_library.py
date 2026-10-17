#!/usr/bin/env python3
"""
IBVS 离线标定库生成脚本

原理：
1. 在多个随机安全姿态下，用 Hadamard 并行扰动快速估计图像雅可比 J
2. 保存为 (q, J) 数据库
3. 实战时根据当前 q 最近邻插值得到 J，省去在线估计时间

优势：
- 并行扰动：只扰动影响相机位姿的 ID[1,2,3,4,5,7]；ID6 保持不动
- 标定时间：14秒 → 约4秒/姿态
- 实战时间：80秒 → 15~20秒

使用方法：
1. 确保左臂+摄像头已连接，目标物（红色物品）在视野内
2. 运行: PYTHONPATH=src python calibrate_ibvs_library.py
3. 标定完成后会生成 ibvs_calibration.npz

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
# 配置
# ---------------------------------------------------------------------------
LEFT_ARM_PORT = "/dev/ttyACM0"
CAMERA_DEVICE = "/dev/video0"
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

PERTURBATION_DEG = 5.0          # 扰动幅度（度）
WAIT_AFTER_MOVE = 0.4           # 扰动后等待稳定时间（秒）——标定时可稍快
N_CALIBRATION_POSES = 50        # 标定姿态数量
MAX_RETRIES_PER_POSE = 3        # 每个姿态失败重试次数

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

# ---------------------------------------------------------------------------
# 8阶 Hadamard 矩阵（手动定义，避免依赖 scipy）
# ---------------------------------------------------------------------------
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
# 第一列全1不用，后面7列对应7个关节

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
# 左臂接口（复用原脚本中的类）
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

    def set_single_joint(self, joint_idx: int, position_deg: float, wait: float = 0.3):
        lo, hi = SAFE_JOINT_LIMITS[joint_idx]
        position_deg = float(np.clip(position_deg, lo, hi))
        name = JOINT_NAMES[joint_idx]
        self.bus.write("Goal_Position", name, position_deg)
        time.sleep(wait)

# ---------------------------------------------------------------------------
# 红色物品检测（标定和实战通用）
# ---------------------------------------------------------------------------
def detect_red_object(frame: np.ndarray) -> np.ndarray | None:
    """检测画面中的红色物品，返回像素坐标 (u, v)"""
    if frame is None:
        return None
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # 红色跨越 Hue 0° 和 180°，需要两个范围
    mask1 = cv2.inRange(hsv, np.array([0, 100, 100]), np.array([10, 255, 255]))
    mask2 = cv2.inRange(hsv, np.array([160, 100, 100]), np.array([180, 255, 255]))
    mask = cv2.bitwise_or(mask1, mask2)
    # 形态学去噪
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    # 选最大面积的轮廓
    best = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(best)
    if area < 30:  # 太小可能是噪声
        return None
    M = cv2.moments(best)
    if M["m00"] <= 0:
        return None
    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])
    return np.array([cx, cy], dtype=np.float32)

def detect_black_tape(frame: np.ndarray) -> np.ndarray | None:
    """检测黑色胶带（原有目标检测）"""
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
    """统一目标检测入口"""
    if target_type == "red":
        return detect_red_object(frame)
    elif target_type == "black":
        return detect_black_tape(frame)
    else:
        # 先尝试红色，再尝试黑色
        p = detect_red_object(frame)
        if p is not None:
            return p
        return detect_black_tape(frame)

# ---------------------------------------------------------------------------
# 并行扰动估计雅可比（Hadamard序列）
# ---------------------------------------------------------------------------
def estimate_jacobian_hadamard(
    arm: LeftArmInterface,
    cap: V4L2Camera,
    q_current: np.ndarray,
    perturbation: float = PERTURBATION_DEG,
    wait: float = WAIT_AFTER_MOVE,
) -> np.ndarray:
    """
    使用 Hadamard 并行扰动在线估计图像雅可比 J (2x7)。

    原理：
    - 8阶Hadamard矩阵 H，第一列不用，取后6列对应 ID[1,2,3,4,5,7]
    - ID6 gripper 始终不扰动，J[:,6] 恒为零
    - 测得像素变化 delta_p_k = p(q0 + delta_q_k) - p(q0)
    - J[:, i] = sum_k delta_p_k * H[k, i+1] / (8 * perturbation)

    优势：6个有效关节同时扰动，8次实验完成，总时间约 8 * wait ~ 3.2秒
    """
    logger.info("🔧 Hadamard并行扰动估计雅可比...")
    J = np.zeros((2, len(q_current)), dtype=np.float32)

    # 基准像素，多次采样取平均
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

        # 安全裁剪
        for i, (lo, hi) in enumerate(SAFE_JOINT_LIMITS):
            q_k[i] = np.clip(q_k[i], lo, hi)

        arm.set_joint_positions(q_k, duration=0.3)
        time.sleep(wait)

        # 读取像素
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

    # 恢复基准位置
    arm.set_joint_positions(q_current, duration=0.3)
    time.sleep(wait)

    # 用Hadamard正交性分离各关节影响
    for i in range(ACTIVE_JOINT_COUNT):
        col_sum = np.zeros(2, dtype=np.float32)
        for k in range(8):
            col_sum += delta_ps[k] * H8[k, i + 1]
        J[:, i] = col_sum / (8.0 * perturbation)
    J[:, 6] = 0.0

    # 验证
    logger.info("🧪 验证雅可比...")
    ret, frame = cap.read()
    p_before = detect_target(frame) if ret else None
    if p_before is not None:
        target_uv = np.array([CAMERA_WIDTH / 2, CAMERA_HEIGHT / 2], dtype=np.float32)
        error = target_uv - p_before
        lamb = 0.3
        JJt = J @ J.T
        inv_term = np.linalg.inv(JJt + lamb**2 * np.eye(2))
        dq_test = J.T @ inv_term @ error * 0.1
        dq_test[6] = 0.0
        q_test = q_current + dq_test
        arm.set_joint_positions(q_test, duration=0.5)
        time.sleep(wait + 0.2)
        ret, frame = cap.read()
        p_after = detect_target(frame) if ret else None
        if p_after is not None:
            actual_dp = p_after - p_before
            predicted_dp = J @ dq_test
            pred_error = np.linalg.norm(actual_dp - predicted_dp)
            logger.info(f"  验证: 实际变化=({actual_dp[0]:.1f},{actual_dp[1]:.1f}), "
                       f"预测=({predicted_dp[0]:.1f},{predicted_dp[1]:.1f}), 误差={pred_error:.1f}px")
            if pred_error > 50:
                logger.warning("  ⚠️ 预测误差过大，伺服可能不稳定")
        arm.set_joint_positions(q_current, duration=0.5)
        time.sleep(wait + 0.2)

    logger.info("✅ 雅可比估计完成")
    logger.info(f"J = \n{J}")
    return J

# ---------------------------------------------------------------------------
# 生成随机安全姿态
# ---------------------------------------------------------------------------
# 各关节扰动幅度（围绕中心姿态），单位：度
# 限制范围确保：1) 目标物始终在视野内 2) 手臂不会碰到东西
PERTURBATION_RANGES = [
    8.0,    # a1 shoulder_pan:  ±8° (eye-in-hand视野小，大角度会丢目标)
    5.0,   # a2 shoulder_lift: ±5°（避免手抬离桌面太多）
    8.0,   # a3 elbow_flex:    ±8°
    8.0,   # a4 wrist_flex:    ±8°
    10.0,   # a5 wrist_roll:    ±10°
    10.0,   # a6 wrist_yaw(ID7): ±10°
    0.0,    # gripper(ID6): 不改变相机位姿，禁止扰动
]

def generate_random_pose(center_q: np.ndarray) -> np.ndarray:
    """围绕中心姿态生成小范围随机扰动，确保目标物始终在视野内"""
    q = center_q.copy()
    for i, (lo, hi) in enumerate(SAFE_JOINT_LIMITS):
        max_delta = PERTURBATION_RANGES[i]
        delta = np.random.uniform(-max_delta, max_delta)
        q[i] = np.clip(q[i] + delta, lo + 5, hi - 5)
    return q

# ---------------------------------------------------------------------------
# 主标定流程
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("  IBVS 离线标定库生成")
    print("=" * 70)
    print(f"\n配置:")
    print(f"  标定姿态数: {N_CALIBRATION_POSES}")
    print(f"  扰动幅度: {PERTURBATION_DEG}°")
    print(f"  每次等待: {WAIT_AFTER_MOVE}s")
    print(f"  预计总时间: ~{N_CALIBRATION_POSES * 8 * WAIT_AFTER_MOVE / 60:.1f} 分钟")
    print("\n⚠️ 安全提示:")
    print("   1. 确保左臂周围有足够空间")
    print("   2. 红色物品（目标物）应始终在某个位置可见（不需要固定位置）")
    print("   3. 标定过程中手臂会随机运动")
    print("=" * 70)

    input("\n按回车开始连接硬件...")

    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    try:
        arm.connect()
    except Exception as e:
        logger.error(f"左臂连接失败: {e}")
        sys.exit(1)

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

    # 标定数据存储
    q_list = []
    J_list = []
    pose_count = 0
    fail_count = 0
    consecutive_fails = 0

    print(f"\n🚀 开始标定，目标 {N_CALIBRATION_POSES} 个姿态...")
    start_time = time.time()

    # 从当前姿态开始（假设用户已将红色物品放在正前方，当前姿态能看到目标）
    q_home = arm.get_joint_positions()
    q_valid = q_home.copy()  # 当前有效的基准姿态（始终能看到目标）

    # 先验证当前确实能看到目标，并记录标定深度
    ret, frame = cap.read()
    if ret and frame is not None:
        p = detect_target(frame)
        if p is not None:
            # 用目标像素面积估算"标定深度"（面积越大 = 越近）
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            mask1 = cv2.inRange(hsv, np.array([0, 100, 100]), np.array([10, 255, 255]))
            mask2 = cv2.inRange(hsv, np.array([160, 100, 100]), np.array([180, 255, 255]))
            mask = cv2.bitwise_or(mask1, mask2)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            calib_ref_area = 0
            if contours:
                calib_ref_area = max(cv2.contourArea(c) for c in contours)
            logger.info(f"✅ 初始姿态已检测到目标物: ({p[0]:.1f}, {p[1]:.1f}), 像素面积={calib_ref_area:.0f}")
            logger.info("📌 【重要】标定深度已记录。实战时请保持目标物在相似距离，否则标定库可能不准确。")
        else:
            logger.error("❌ 初始姿态看不到目标物！请将红色物品放在手臂正前方再运行。")
            arm.disconnect()
            cap.release()
            sys.exit(1)
    else:
        logger.error("❌ 无法读取摄像头画面")
        arm.disconnect()
        cap.release()
        sys.exit(1)

    # 标定第一个姿态（home）
    q_list.append(q_home.copy())
    J_home = estimate_jacobian_hadamard(arm, cap, q_home, PERTURBATION_DEG, WAIT_AFTER_MOVE)
    J_list.append(J_home)
    pose_count += 1
    logger.info(f"[{pose_count}/{N_CALIBRATION_POSES}] home姿态标定完成")

    # 记录已尝试过的扰动，避免重复
    tried_deltas = set()
    max_tries_per_pose = 10  # 每个姿态最多尝试10次扰动

    while pose_count < N_CALIBRATION_POSES:
        # 从有效基准生成新扰动
        q_rand = generate_random_pose(q_valid)
        delta_key = tuple(np.round(q_rand - q_valid, 1))

        # 避免重复尝试相同扰动
        try_count = 0
        while delta_key in tried_deltas and try_count < 20:
            q_rand = generate_random_pose(q_valid)
            delta_key = tuple(np.round(q_rand - q_valid, 1))
            try_count += 1
        tried_deltas.add(delta_key)

        logger.info(f"尝试姿态 #{pose_count + 1}（从有效基准扰动）...")
        arm.set_joint_positions(q_rand, duration=0.8)
        time.sleep(1.0)

        # 检查目标物是否可见
        ret, frame = cap.read()
        if not ret or frame is None:
            logger.warning("摄像头读取失败，回退到有效基准...")
            arm.set_joint_positions(q_valid, duration=0.8)
            time.sleep(1.0)
            fail_count += 1
            consecutive_fails += 1
            continue

        p = detect_target(frame)
        if p is None:
            logger.warning("目标物不可见，回退到有效基准...")
            arm.set_joint_positions(q_valid, duration=0.8)
            time.sleep(1.0)
            fail_count += 1
            consecutive_fails += 1

            # 连续失败太多，提示用户调整
            if consecutive_fails >= 5:
                logger.warning("连续5次失败，目标物可能不在初始视野范围内")
                logger.info("提示: 可以稍微移动红色物品位置，或手动调整手臂到能看到的位置")
            continue

        # 目标可见！更新有效基准并标定
        consecutive_fails = 0
        q_actual = arm.get_joint_positions()
        q_valid = q_actual.copy()  # 更新有效基准为这个新姿态

        # 估计雅可比
        J = estimate_jacobian_hadamard(arm, cap, q_actual, PERTURBATION_DEG, WAIT_AFTER_MOVE)

        # 检查雅可比是否合理
        if np.allclose(J, 0):
            logger.warning("雅可比全零，回退...")
            arm.set_joint_positions(q_valid, duration=0.8)
            time.sleep(1.0)
            fail_count += 1
            continue

        if np.max(np.abs(J)) > 100:
            logger.warning(f"雅可比元素过大 (max={np.max(np.abs(J)):.1f})，仍保存但可能不稳定")

        q_list.append(q_actual.copy())
        J_list.append(J.copy())
        pose_count += 1

        elapsed = time.time() - start_time
        avg_time = elapsed / pose_count
        remaining = (N_CALIBRATION_POSES - pose_count) * avg_time
        logger.info(f"✅ [{pose_count}/{N_CALIBRATION_POSES}] 完成，已用 {elapsed:.0f}s，预计剩余 {remaining:.0f}s")

    # 恢复home位置
    logger.info("恢复home姿态...")
    arm.set_joint_positions(q_home, duration=1.0)
    time.sleep(1.2)

    # 保存标定库
    q_array = np.array(q_list, dtype=np.float32)      # (N, 7)
    J_array = np.array(J_list, dtype=np.float32)      # (N, 2, 7)

    # 记录标定时的参考深度（用像素面积表示）
    calib_ref_area = 0
    ret, frame = cap.read()
    if ret and frame is not None:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask1 = cv2.inRange(hsv, np.array([0, 100, 100]), np.array([10, 255, 255]))
        mask2 = cv2.inRange(hsv, np.array([160, 100, 100]), np.array([180, 255, 255]))
        mask = cv2.bitwise_or(mask1, mask2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            calib_ref_area = max(cv2.contourArea(c) for c in contours)

    save_path = Path.home() / ".cache/lerobot/ibvs_calibration.npz"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        save_path,
        q=q_array,
        J=J_array,
        perturbation_deg=PERTURBATION_DEG,
        wait_after_move=WAIT_AFTER_MOVE,
        safe_joint_limits=np.array(SAFE_JOINT_LIMITS, dtype=np.float32),
        joint_names=np.array(JOINT_NAMES),
        joint_ids=np.array([1, 2, 3, 4, 5, 7, 6]),
        calib_ref_area=calib_ref_area,  # 标定时目标像素面积（深度参考）
    )

    print("\n" + "=" * 70)
    print("  标定完成")
    print("=" * 70)
    print(f"  成功姿态数: {pose_count}")
    print(f"  跳过/失败: {fail_count}")
    print(f"  总耗时: {time.time() - start_time:.0f} 秒")
    print(f"  标定参考像素面积: {calib_ref_area:.0f}（实战时目标面积应与此接近）")
    print(f"  标定库保存: {save_path}")
    print(f"  q shape: {q_array.shape}")
    print(f"  J shape: {J_array.shape}")
    print("=" * 70)

    arm.disconnect()
    cap.release()

if __name__ == "__main__":
    main()
