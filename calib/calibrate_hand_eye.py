#!/usr/bin/env python3
"""
Eye-in-Hand 手眼标定脚本 (WSL兼容版)

将棋盘格固定在桌上不动，机械臂移动多个姿态，
利用 AX=XB 求解相机到机械臂末端的变换矩阵 T_cam2ee。

需要准备：
- 已标定的相机内参（先运行 calibrate_camera_intrinsics.py）
- 打印的棋盘格标定板（与内参标定用相同的棋盘格）
- 将棋盘格固定在桌上，确保机械臂各姿态下都能看到

使用方法：
1. 将棋盘格固定在桌面上
2. 运行脚本
3. 按提示将机械臂移动到不同姿态（15-20个）
4. 每个姿态按回车采集：关节角 + 棋盘格图像
5. 自动计算 T_cam2ee
6. 结果保存到 ~/.cache/lerobot/hand_eye_calibration.npz

作者: Claude Code
日期: 2026-07-04
"""

import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# 导入项目中的模型
sys.path.insert(0, str(Path.home() / "lerobot_alohamini_lite/src"))
from lerobot.cerebellum.robot_model import AlohaMiniRobotModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
LEFT_ARM_PORT = "/dev/ttyACM0"
CAMERA_DEVICE = "/dev/video0"
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# 棋盘格参数（必须与内参标定用的一致）
CHESSBOARD_ROWS = 6
CHESSBOARD_COLS = 9
SQUARE_SIZE = 0.018  # 用户测量实际方格大小为18mm  # 25mm

MIN_POSES = 10       # 最少姿态数
TARGET_POSES = 15    # 目标姿态数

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

SAFE_JOINT_LIMITS = [
    (-160, 160), (-90, 90), (-120, 120), (-90, 90),
    (-160, 160), (-160, 160), (0, 60),
]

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
            logger.info("✅ 已按物理 ID 加载舵机校准: [1,2,3,4,5,7,6]")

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
# 主标定流程
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("  Eye-in-Hand 手眼标定")
    print("=" * 70)
    print("\n📋 前置要求:")
    print("  1. 已完成相机内参标定 (camera_intrinsics.npz)")
    print("  2. 棋盘格固定在桌上不动（不能手持！）")
    print("  3. 机械臂在各姿态下都能看到棋盘格")
    print("\n📋 操作步骤:")
    print("  1. 将棋盘格贴在桌面上")
    print("  2. 机械臂移动到一个能看到棋盘格的姿态")
    print("  3. 按回车采集当前姿态")
    print("  4. 重复步骤2-3，共采集15-20个不同姿态")
    print("  5. 姿态尽量多样化（不同角度、高度、方向）")
    print("=" * 70)

    # 加载内参
    intrinsics_path = Path.home() / ".cache/lerobot/camera_intrinsics.npz"
    if not intrinsics_path.exists():
        logger.error(f"内参文件不存在: {intrinsics_path}")
        logger.error("请先运行 calibrate_camera_intrinsics.py 标定内参")
        sys.exit(1)

    data = np.load(intrinsics_path)
    K = data["K"]
    dist = data["dist"]
    fx, fy = data["fx"], data["fy"]
    cx, cy = data["cx"], data["cy"]
    logger.info(f"✅ 已加载内参: fx={fx:.1f}, fy={fy:.1f}, cx={cx:.1f}, cy={cy:.1f}")

    input("\n按回车开始连接硬件...")

    # 连接机械臂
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

    # 准备棋盘格3D点
    objp = np.zeros((CHESSBOARD_ROWS * CHESSBOARD_COLS, 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHESSBOARD_COLS, 0:CHESSBOARD_ROWS].T.reshape(-1, 2) * SQUARE_SIZE

    # 机器人模型（用于FK）
    robot = AlohaMiniRobotModel()

    # 存储数据
    R_gripper2base = []   # 末端到基座的旋转列表
    t_gripper2base = []   # 末端到基座的平移列表
    R_target2cam = []     # 目标到相机的旋转列表
    t_target2cam = []     # 目标到相机的平移列表

    pose_count = 0

    print(f"\n🚀 开始采集姿态，目标 {TARGET_POSES} 个...")
    print("提示: 每个姿态手动调整机械臂，确保棋盘格在视野内，然后按回车采集")
    print("      输入 done 结束采集并开始计算\n")

    while True:
        user_input = input(f"[{pose_count}/{TARGET_POSES}] 调整机械臂姿态后按回车采集 / 输入 done 结束: ").strip().lower()
        if user_input == 'done':
            break

        # 读取当前关节角
        q_deg = arm.get_joint_positions()
        q_rad = np.radians(q_deg[:6])  # 前6个关节转弧度

        # FK计算末端位姿 T_base2ee
        T_base2ee = robot.forward_kinematics(q_rad, return_all=False)
        R_base2ee = T_base2ee[:3, :3]
        t_base2ee = T_base2ee[:3, 3]

        # 拍棋盘格
        ret, frame = cap.read()
        if not ret or frame is None:
            logger.warning("摄像头读取失败，请重试")
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(
            gray, (CHESSBOARD_COLS, CHESSBOARD_ROWS),
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        )

        if not found:
            logger.warning("未检测到棋盘格，请调整姿态后重试")
            continue

        # 亚像素精化
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        # solvePnP 直接返回 T_target2cam：把标定板坐标变换到相机坐标。
        success, rvec, tvec = cv2.solvePnP(
            objp, corners_refined, K, dist,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            logger.warning("solvePnP 失败，请重试")
            continue

        # 转换为旋转矩阵
        R_target2cam_i, _ = cv2.Rodrigues(rvec)
        t_target2cam_i = tvec.flatten()

        # 对于eye-in-hand标定，我们需要：
        # R_gripper2base = R_base2ee (末端在基座下的旋转)
        # t_gripper2base = t_base2ee (末端在基座下的平移)
        R_gripper2base.append(R_base2ee)
        t_gripper2base.append(t_base2ee)
        R_target2cam.append(R_target2cam_i)
        t_target2cam.append(t_target2cam_i)

        pose_count += 1
        logger.info(f"✅ 姿态 {pose_count} 采集成功")
        logger.info(f"   关节角(度): {np.round(q_deg[:6], 1)}")
        logger.info(f"   末端位置(m): {np.round(t_base2ee, 4)}")

        # 保存调试图像
        display = frame.copy()
        cv2.drawChessboardCorners(display, (CHESSBOARD_COLS, CHESSBOARD_ROWS), corners_refined, True)
        cv2.imwrite(f"/tmp/handeye_pose_{pose_count:02d}.jpg", display)

    print(f"\n📊 采集完成: {pose_count} 个姿态")

    if pose_count < MIN_POSES:
        logger.error(f"姿态数量不足 ({pose_count} < {MIN_POSES})，无法标定")
        arm.disconnect()
        cap.release()
        sys.exit(1)

    # 执行手眼标定
    print("\n🔧 正在计算手眼标定...")

    methods = {
        "TSAI": cv2.CALIB_HAND_EYE_TSAI,
        "PARK": cv2.CALIB_HAND_EYE_PARK,
        "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
        "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
    }

    results = {}
    for name, method in methods.items():
        try:
            R_cam2ee, t_cam2ee = cv2.calibrateHandEye(
                R_gripper2base,
                t_gripper2base,
                R_target2cam,
                t_target2cam,
                method=method
            )
            T_cam2ee = np.eye(4)
            T_cam2ee[:3, :3] = R_cam2ee
            T_cam2ee[:3, 3] = t_cam2ee.flatten()

            # 验证：用当前结果预测每个姿态下标定板位置，和solvePnP结果比对
            errors = []
            for i in range(pose_count):
                # 预测固定标定板位姿：
                # T_target2base = T_ee2base @ T_cam2ee @ T_target2cam
                T_base2ee_i = np.eye(4)
                T_base2ee_i[:3, :3] = R_gripper2base[i]
                T_base2ee_i[:3, 3] = t_gripper2base[i]

                T_target2cam_i = np.eye(4)
                T_target2cam_i[:3, :3] = R_target2cam[i]
                T_target2cam_i[:3, 3] = t_target2cam[i]

                T_base2board_pred = T_base2ee_i @ T_cam2ee @ T_target2cam_i
                t_pred = T_base2board_pred[:3, 3]

                # 实际标定板在基座下的位置应该不变（它没动）
                # 用第一个姿态作为参考
                if i == 0:
                    t_ref = t_pred.copy()
                else:
                    err = np.linalg.norm(t_pred - t_ref)
                    errors.append(err)

            mean_err = np.mean(errors) if errors else 999.0
            results[name] = {
                "T_cam2ee": T_cam2ee,
                "T_ee2cam": np.linalg.inv(T_cam2ee),
                "error": mean_err,
            }
            print(f"  {name}: 平均重投影误差 {mean_err*1000:.2f} mm")
        except Exception as e:
            print(f"  {name}: 失败 ({e})")

    if not results:
        logger.error("所有标定方法均失败")
        sys.exit(1)

    # 选择误差最小的方法
    best_name = min(results, key=lambda k: results[k]["error"])
    best = results[best_name]

    T_cam2ee = best["T_cam2ee"]
    T_ee2cam = best["T_ee2cam"]
    R_cam2ee = T_cam2ee[:3, :3]
    t_cam2ee = T_cam2ee[:3, 3]

    # 保存结果
    save_path = Path.home() / ".cache/lerobot/hand_eye_calibration.npz"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        save_path,
        T_cam2ee=T_cam2ee,
        T_ee2cam=T_ee2cam,
        R_cam2ee=R_cam2ee,
        t_cam2ee=t_cam2ee.flatten(),
        num_poses=pose_count,
        best_method=best_name,
        best_error=best["error"],
    )

    print("\n" + "=" * 70)
    print(f"  手眼标定完成 (最优方法: {best_name})")
    print("=" * 70)
    print(f"  T_cam2ee (相机到末端):")
    print(f"    旋转:\n{R_cam2ee}")
    print(f"    平移: {t_cam2ee.flatten()} (m)")
    print(f"  T_ee2cam (末端到相机):")
    print(f"    旋转:\n{T_ee2cam[:3, :3]}")
    print(f"    平移: {T_ee2cam[:3, 3]} (m)")
    print(f"  姿态数量: {pose_count}")
    print(f"  保存路径: {save_path}")
    print("=" * 70)

    # 提示：如果误差太大，说明FK或内参可能有问题
    if best["error"] > 0.01:  # > 1cm
        print("\n⚠️ 警告: 标定板重投影误差较大 (>1cm)，建议检查:")
        print("  1. 棋盘格是否真正固定不动")
        print("  2. 机械臂DH参数/FK是否正确")
        print("  3. 相机内参是否准确")
        print("  4. 姿态变化是否足够大")

    arm.disconnect()
    cap.release()


if __name__ == "__main__":
    main()
