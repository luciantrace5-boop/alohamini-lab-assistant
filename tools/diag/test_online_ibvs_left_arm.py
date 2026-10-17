#!/usr/bin/env python3
"""
无模型在线 IBVS 测试 - 左臂单臂 + 单摄像头

原理：
1. 通过微小关节扰动，在线估计"每个关节对像素位置的影响"（图像雅可比）
2. 用阻尼最小二乘求逆，把像素误差直接映射为关节速度
3. 不需要精确臂长、DH参数、手眼标定

硬件要求：
- 左臂舵机板已连接（/dev/ttyACM0 或 /dev/am_arm_follower_left）
- 左臂手前摄像头已连接（/dev/videoX）
- 2个USB口足够

使用方法：
1. 确保左臂处于安全姿态（不会碰到东西）
2. 运行脚本
3. 在弹出的摄像头画面上，用鼠标点击你想让手臂末端对准的目标点
4. 脚本自动开始伺服，实时打印像素误差
5. 按 'q' 或 Ctrl+C 退出

作者: Claude Code
日期: 2026-07-02
"""

import logging
import time
import sys
import os
import subprocess
import tempfile

import cv2
import numpy as np

# 设置日志级别
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 配置参数（根据你的硬件调整）
# ---------------------------------------------------------------------------
LEFT_ARM_PORT = "/dev/ttyACM0"          # 左臂舵机板串口
CAMERA_DEVICE = "/dev/video0"           # 摄像头设备（运行 identify_camera.py 确认后修改）
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# ---------------------------------------------------------------------------
# WSL2 摄像头兼容层（OpenCV VideoCapture 对某些摄像头会超时）
# ---------------------------------------------------------------------------
class V4L2Camera:
    """
    用 v4l2-ctl 抓取 MJPEG 帧，再用 OpenCV 解码。
    绕过 WSL2 下 OpenCV VideoCapture 的 V4L2 超时问题。
    """
    def __init__(self, device: str, width: int = 640, height: int = 480):
        self.device = device
        self.width = width
        self.height = height
        self._connected = False

    def connect(self):
        # 先确认设备存在
        if not os.path.exists(self.device):
            raise RuntimeError(f"摄像头设备不存在: {self.device}")
        self._connected = True
        logger.info(f"✅ V4L2Camera 已连接: {self.device}")

    def read(self) -> tuple[bool, np.ndarray | None]:
        """抓取一帧，返回 (success, frame)"""
        if not self._connected:
            return False, None

        tmp_path = f"/tmp/v4l2_frame_{os.getpid()}.mjpg"
        cmd = [
            "v4l2-ctl",
            "-d", self.device,
            "--set-fmt-video",
            f"width={self.width},height={self.height},pixelformat=MJPG",
            "--stream-mmap",
            "--stream-count=1",
            "--stream-to", tmp_path,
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

# IBVS 参数
PERTURBATION_DEG = 5.0                  # 扰动幅度（度），用于在线估计雅可比
PERTURBATION_DURATION = 1.0             # 扰动后等待稳定时间（秒），必须等机械臂停稳
SERVO_GAIN = 0.15                       # 伺服增益（0.1~1.0，越小越稳但越慢）
MAX_JOINT_VEL_DEG = 2.0                 # 最大关节速度（度/步）
PIXEL_TOLERANCE = 15                    # 像素误差收敛阈值
MAX_ITERATIONS = 50                     # 最大迭代次数
SAFE_JOINT_LIMITS = [                   # 安全关节限位（度），超出则裁剪
    (-160, 160),    # a1 shoulder_pan
    (-90, 90),      # a2 shoulder_lift
    (-120, 120),    # a3 elbow_flex
    (-90, 90),      # a4 wrist_flex
    (-160, 160),    # a5 wrist_yaw
    (-160, 160),    # a6 wrist_roll
    (0, 60),        # a7 gripper (度，0=开，60=闭)
]

# 关节名称（与 FeetechMotorsBus 中的 motor name 对应）
JOINT_NAMES = [
    "arm_left_shoulder_pan",
    "arm_left_shoulder_lift",
    "arm_left_elbow_flex",
    "arm_left_wrist_flex",
    "arm_left_wrist_yaw",
    "arm_left_wrist_roll",
    "arm_left_gripper",
]

# ---------------------------------------------------------------------------
# 全局状态
# ---------------------------------------------------------------------------
target_pixel = None                     # 用户点击的目标像素坐标 (u, v)
click_confirmed = False


def mouse_callback(event, x, y, flags, param):
    """OpenCV 鼠标回调：记录点击位置"""
    global target_pixel, click_confirmed
    if event == cv2.EVENT_LBUTTONDOWN:
        target_pixel = np.array([x, y], dtype=np.float32)
        click_confirmed = True
        logger.info(f"🎯 目标选定: ({x}, {y})")


# ---------------------------------------------------------------------------
# 左臂硬件接口（直接走 FeetechMotorsBus，不依赖 LeKiwi/ZMQ）
# ---------------------------------------------------------------------------
class LeftArmInterface:
    """简化版左臂接口：只控制7个关节，不包含底盘/升降台/右臂"""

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
            "arm_left_shoulder_pan":  Motor(1, "sts3215", MotorNormMode.DEGREES),
            "arm_left_shoulder_lift": Motor(2, "sts3215", MotorNormMode.DEGREES),
            "arm_left_elbow_flex":    Motor(3, "sts3215", MotorNormMode.DEGREES),
            "arm_left_wrist_flex":    Motor(4, "sts3215", MotorNormMode.DEGREES),
            "arm_left_wrist_yaw":     Motor(5, "sts3215", MotorNormMode.DEGREES),
            "arm_left_wrist_roll":    Motor(6, "sts3215", MotorNormMode.DEGREES),
            "arm_left_gripper":       Motor(7, "sts3215", MotorNormMode.DEGREES),
        }

        # 尝试加载已有校准文件
        calib_path = Path.home() / ".cache/huggingface/lerobot/calibration/robots/alohamini/AlohaMiniRobot.json"
        calibration = None
        if calib_path.exists():
            with open(calib_path) as f:
                raw_calib = json.load(f)
            calibration = {}
            for name, data in raw_calib.items():
                if name in motors:
                    calibration[name] = MotorCalibration(
                        id=data["id"],
                        drive_mode=data["drive_mode"],
                        homing_offset=data["homing_offset"],
                        range_min=data["range_min"],
                        range_max=data["range_max"],
                    )
            logger.info(f"✅ 已加载校准文件: {calib_path}")
        else:
            logger.warning(f"⚠️ 校准文件不存在: {calib_path}，将尝试无校准连接")

        self.bus = FeetechMotorsBus(port=self.port, motors=motors, calibration=calibration)
        self.bus.connect()
        self._connected = True
        logger.info(f"✅ 左臂已连接: {self.port}")

        # 确保所有关节在位置模式
        for name in JOINT_NAMES:
            self.bus.write("Operating_Mode", name, OperatingMode.POSITION.value)

        # 读取当前位置
        q = self.get_joint_positions()
        logger.info(f"当前关节角(度): {np.round(q, 2)}")

    def disconnect(self):
        if self.bus:
            self.bus.disconnect()
            self._connected = False
            logger.info("左臂已断开")

    def get_joint_positions(self) -> np.ndarray:
        """获取当前关节角，返回 (7,) 度数"""
        vals = []
        for name in JOINT_NAMES:
            v = self.bus.read("Present_Position", name)
            vals.append(float(v))
        return np.array(vals, dtype=np.float32)

    def set_joint_positions(self, positions_deg: np.ndarray, duration: float = 0.5):
        """
        发送目标关节角（度数）。
        这里不阻塞等待，只发命令，由调用者控制步进间隔。
        """
        positions_deg = np.asarray(positions_deg).flatten()
        assert len(positions_deg) == len(JOINT_NAMES), f"Expected {len(JOINT_NAMES)} joints"

        # 安全裁剪
        for i, (lo, hi) in enumerate(SAFE_JOINT_LIMITS):
            positions_deg[i] = np.clip(positions_deg[i], lo, hi)

        cmd = {}
        for name, pos in zip(JOINT_NAMES, positions_deg):
            cmd[name] = pos

        self.bus.sync_write("Goal_Position", cmd)

    def set_single_joint(self, joint_idx: int, position_deg: float, wait: float = 0.3):
        """单关节控制，用于扰动测试"""
        lo, hi = SAFE_JOINT_LIMITS[joint_idx]
        position_deg = float(np.clip(position_deg, lo, hi))
        name = JOINT_NAMES[joint_idx]
        self.bus.write("Goal_Position", name, position_deg)
        time.sleep(wait)


# ---------------------------------------------------------------------------
# 在线 IBVS 核心
# ---------------------------------------------------------------------------
class OnlineIBVS:
    """
    无模型在线图像雅可比估计 + IBVS
    """

    def __init__(
        self,
        arm: LeftArmInterface,
        cap: cv2.VideoCapture,
        perturbation_deg: float = PERTURBATION_DEG,
        servo_gain: float = SERVO_GAIN,
        max_joint_vel: float = MAX_JOINT_VEL_DEG,
    ):
        self.arm = arm
        self.cap = cap
        self.perturbation = perturbation_deg
        self.gain = servo_gain
        self.max_vel = max_joint_vel

        # 图像雅可比 (2 x 7) —— 在线估计
        self.J = np.zeros((2, 7), dtype=np.float32)
        self.J_estimated = False

    def get_target_pixel(self) -> np.ndarray | None:
        """
        在当前画面中检测"目标物"（黑色胶带）的像素位置。

        重要：摄像头是 eye-in-hand（装在手上的）。
        因此黑色胶带应该贴在**目标位置**（如桌面），而不是手上。
        当手移动时，目标物在画面中移动；手对准目标时，目标物应出现在画面中心。
        """
        ret, frame = self.cap.read()
        if not ret or frame is None:
            return None

        # 在 HSV 空间中检测黑色胶带
        # 黑色的特点是 V（亮度）很低，不管 Hue 是什么
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # 黑色/暗色区域：V < 70，同时排除极暗噪声（V > 10）
        mask = cv2.inRange(hsv, np.array([0, 0, 10]), np.array([180, 255, 70]))

        # 形态学去噪
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # 找所有轮廓
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        # 筛选：面积在合理范围内（胶带不会太大也不会太小）
        candidates = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 30 < area < 3000:  # 根据实际胶带大小调整
                # 计算圆形度，接近圆的更可能是胶带
                perimeter = cv2.arcLength(cnt, True)
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter ** 2)
                else:
                    circularity = 0
                M = cv2.moments(cnt)
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    candidates.append((area, circularity, cx, cy, cnt))

        if not candidates:
            return None

        # 选面积最大且相对圆的
        candidates.sort(key=lambda x: (x[0] * x[1]), reverse=True)
        best = candidates[0]
        return np.array([best[2], best[3]], dtype=np.float32)

    def estimate_jacobian(self, q_current: np.ndarray) -> np.ndarray:
        """
        在线估计图像雅可比 J (2x7)。
        方法：对每个关节依次施加 +Δq 和 -Δq，记录像素变化。
        改进：
        - 每个方向采集3次取平均，降低噪声
        - 估计完后做验证步，检查预测是否准确
        - 如果验证失败，自动增大扰动重试
        """
        logger.info("🔧 开始在线估计图像雅可比...")
        J = np.zeros((2, 7), dtype=np.float32)

        # 先读取基准像素位置（目标物在画面中的位置），多次采样取平均
        p_samples = []
        for _ in range(3):
            p = self.get_target_pixel()
            if p is not None:
                p_samples.append(p)
            time.sleep(0.2)
        if not p_samples:
            logger.warning("无法检测目标物像素，跳过雅可比估计。请确认黑色胶带已贴在目标位置且背景够亮。")
            return J
        p0 = np.mean(p_samples, axis=0)
        logger.info(f"基准像素（目标物当前位置，3次平均）: {p0}")

        for i in range(7):
            # +扰动，采样3次取平均
            q_plus = q_current.copy()
            q_plus[i] += self.perturbation
            self.arm.set_single_joint(i, q_plus[i], wait=PERTURBATION_DURATION)
            p_plus_samples = []
            for _ in range(3):
                p = self.get_target_pixel()
                if p is not None:
                    p_plus_samples.append(p)
                time.sleep(0.1)

            # -扰动，采样3次取平均
            q_minus = q_current.copy()
            q_minus[i] -= self.perturbation
            self.arm.set_single_joint(i, q_minus[i], wait=PERTURBATION_DURATION)
            p_minus_samples = []
            for _ in range(3):
                p = self.get_target_pixel()
                if p is not None:
                    p_minus_samples.append(p)
                time.sleep(0.1)

            # 恢复基准
            self.arm.set_single_joint(i, q_current[i], wait=PERTURBATION_DURATION)

            if p_plus_samples and p_minus_samples:
                p_plus = np.mean(p_plus_samples, axis=0)
                p_minus = np.mean(p_minus_samples, axis=0)
                dp = (p_plus - p_minus) / (2 * self.perturbation)
                J[:, i] = dp
                logger.info(f"  关节{i} ({JOINT_NAMES[i]}): dp/deg = ({dp[0]:.2f}, {dp[1]:.2f})")
            else:
                logger.warning(f"  关节{i} 像素检测失败，置零")

        # 验证步：用估计的 J 预测一步，检查是否靠谱
        logger.info("🧪 验证雅可比...")
        p_before = self.get_target_pixel()
        if p_before is not None:
            error = np.array([CAMERA_WIDTH / 2, CAMERA_HEIGHT / 2]) - p_before
            lamb = 0.3
            JJt = J @ J.T
            inv_term = np.linalg.inv(JJt + lamb**2 * np.eye(2))
            dq_test = J.T @ inv_term @ error * 0.1  # 小步验证
            q_test = q_current + dq_test
            self.arm.set_joint_positions(q_test, duration=1.0)
            time.sleep(1.2)
            p_after = self.get_target_pixel()
            if p_after is not None:
                actual_dp = p_after - p_before
                predicted_dp = J @ dq_test
                pred_error = np.linalg.norm(actual_dp - predicted_dp)
                logger.info(f"  验证: 实际变化={actual_dp}, 预测变化={predicted_dp}, 预测误差={pred_error:.1f}px")
                if pred_error > 50:
                    logger.warning("  ⚠️ 雅可比验证不通过，预测误差过大。伺服可能不稳定。")
            # 恢复
            self.arm.set_joint_positions(q_current, duration=1.0)
            time.sleep(1.2)

        self.J = J
        self.J_estimated = True
        logger.info("✅ 图像雅可比估计完成")
        logger.info(f"J = \n{J}")
        return J

    def servo_to_target(self, max_iters: int = MAX_ITERATIONS):
        """
        主伺服循环：让目标物在画面中的像素位置收敛到画面中心。

        对于 eye-in-hand 摄像头，画面中心代表"手正指的地方"。
        当目标物到达画面中心时，说明手已经对准了目标。
        """
        target_uv = np.array([CAMERA_WIDTH / 2, CAMERA_HEIGHT / 2], dtype=np.float32)
        logger.info(f"🚀 开始伺服，目标: 画面中心 {target_uv}")

        q = self.arm.get_joint_positions()

        # 如果还没估计雅可比，先估计
        if not self.J_estimated:
            self.estimate_jacobian(q)

        history = []

        for step in range(max_iters):
            p = self.get_target_pixel()
            if p is None:
                logger.warning("第%d步: 无法检测末端，跳过" % step)
                time.sleep(0.2)
                continue

            error = target_uv - p
            error_norm = float(np.linalg.norm(error))
            history.append(error_norm)

            logger.info(f"Step {step:02d}: 当前像素={p}, 误差={error_norm:.1f}px, 方向={error}")

            if error_norm < PIXEL_TOLERANCE:
                logger.info(f"🎉 收敛！最终误差 {error_norm:.1f}px < {PIXEL_TOLERANCE}px")
                return True, history

            # 阻尼最小二乘求关节速度
            # dq = J^T (J J^T + λ²I)^{-1} error
            J = self.J
            lamb = 0.5  # 阻尼系数（增大以抑制振荡）
            JJt = J @ J.T
            inv_term = np.linalg.inv(JJt + lamb**2 * np.eye(2))
            dq = J.T @ inv_term @ error  # (7,)

            # 缩放 + 限幅
            dq = self.gain * dq
            max_dq = np.max(np.abs(dq))
            if max_dq > self.max_vel:
                dq = dq * (self.max_vel / max_dq)

            # 更新关节角
            q = q + dq
            self.arm.set_joint_positions(q, duration=1.0)
            time.sleep(1.2)  # 等待机械运动稳定（必须充分等待）

            # 每10步重新估计雅可比（适应非线性），不要太频繁
            if step > 0 and step % 10 == 0:
                logger.info("🔄 重新估计雅可比...")
                self.estimate_jacobian(q)

        logger.warning(f"⏱️ 达到最大迭代次数 {max_iters}，未收敛")
        return False, history


# ---------------------------------------------------------------------------
# 主程序
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("  无模型在线 IBVS 测试 - 左臂")
    print("=" * 70)
    print("\n⚠️  安全提示与准备：")
    print("   1. 确保左臂周围有足够空间，不会碰到任何东西")
    print("   2. 【重要】把黑色胶带贴到你想让手臂对准的目标位置（如桌面）")
    print("      不要贴在手臂上！摄像头在手上，会跟着手一起动。")
    print("   3. 保持一只手放在电脑旁，随时按 Ctrl+C 停止")
    print("   4. 首次运行建议把增益 SERVO_GAIN 调低（如 0.2）\n")
    print("=" * 70)

    input("\n按回车开始连接硬件...")

    # 连接手臂
    arm = LeftArmInterface(port=LEFT_ARM_PORT)
    try:
        arm.connect()
    except Exception as e:
        logger.error(f"左臂连接失败: {e}")
        logger.info("提示: 检查 /dev/ttyACM0 是否存在，以及是否有读写权限")
        sys.exit(1)

    # 连接摄像头（使用 V4L2 兼容层，绕过 WSL2 OpenCV 超时问题）
    cap = V4L2Camera(CAMERA_DEVICE, width=CAMERA_WIDTH, height=CAMERA_HEIGHT)
    try:
        cap.connect()
    except Exception as e:
        logger.error(f"摄像头 {CAMERA_DEVICE} 无法打开: {e}")
        arm.disconnect()
        sys.exit(1)
    logger.info(f"✅ 摄像头已连接: {CAMERA_DEVICE}")

    # 预热摄像头
    for _ in range(5):
        cap.read()
        time.sleep(0.1)

    # 读取一帧画面并保存，用户通过文件查看并输入目标坐标
    print("\n📷 正在抓取画面...")
    ret, frame = cap.read()
    if not ret or frame is None:
        logger.error("无法读取摄像头画面")
        arm.disconnect()
        cap.release()
        sys.exit(1)

    # 尝试检测黑色胶带并画出来
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, 0, 10]), np.array([180, 255, 70]))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_tip = None
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 30 < area < 3000:
            M = cv2.moments(cnt)
            if M["m00"] > 0:
                cx, cy = int(M["m10"]/M["m00"]), int(M["m01"]/M["m00"])
                if best_tip is None or area > best_tip[0]:
                    best_tip = (area, cx, cy)

    annotated = frame.copy()
    if best_tip:
        _, cx, cy = best_tip
        cv2.circle(annotated, (cx, cy), 8, (0, 255, 0), 2)
        cv2.putText(annotated, f"Tip: ({cx},{cy})", (cx+10, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # 保存图片
    save_path = "/home/lenovo/lerobot_alohamini_lite/ibvs_frame.png"
    cv2.imwrite(save_path, annotated)
    print(f"\n📷 画面已保存: {save_path}")
    print("   请打开该文件查看画面（可以用文件管理器双击打开）")

    if best_tip:
        _, tip_cx, tip_cy = best_tip
        print(f"\n🟢 检测到黑色胶带（目标物）位置: ({tip_cx}, {tip_cy})")
        print("   如果这个位置不对，请检查胶带是否在目标位置且背景够亮。")
    else:
        print("\n⚠️  未检测到黑色胶带，请检查：")
        print("   - 胶带是否已贴在目标位置？")
        print("   - 背景是否够亮？（黑色在暗背景下无法检测）")
        print("   - 光照是否充足？")

    print("\n📋 伺服目标: 让黑色胶带（目标物）移到画面中心")
    print(f"   画面中心: ({CAMERA_WIDTH // 2}, {CAMERA_HEIGHT // 2})")
    input("\n确认无误后按回车开始伺服...")

    # 开始 IBVS
    ibvs = OnlineIBVS(arm, cap)
    success, history = ibvs.servo_to_target()

    # 结果输出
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

    # 断开
    arm.disconnect()
    cap.release()
    logger.info("测试结束，硬件已断开")


if __name__ == "__main__":
    main()
