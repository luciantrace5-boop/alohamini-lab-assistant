#!/usr/bin/env python3
import sys
import os
import atexit
import argparse
import subprocess
from pathlib import Path
import numpy as np
import time

sys.path.insert(0, str(Path.home() / "lerobot_alohamini_lite/src"))
from lerobot.cerebellum.robot_model import AlohaMiniRobotModel

LEFT_ARM_PORT = "/dev/ttyACM0"
JOINT_NAMES = [
    "arm_left_shoulder_pan", "arm_left_shoulder_lift", "arm_left_elbow_flex",
    "arm_left_wrist_flex", "arm_left_wrist_roll", "arm_left_wrist_yaw",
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
class LeftArmInterface:
    def __init__(self, port=LEFT_ARM_PORT):
        self.port = port
        self.bus = None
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
                        id=data["id"], drive_mode=data["drive_mode"],
                        homing_offset=data["homing_offset"],
                        range_min=data["range_min"], range_max=data["range_max"],
                    )
        self.bus = FeetechMotorsBus(port=self.port, motors=motors, calibration=calibration)
        self.bus.connect()
        if calibration is None or any(name not in calibration for name in JOINT_NAMES):
            self.bus.disconnect()
            raise RuntimeError("缺少完整的ID1~7舵机校准，拒绝使用固定猜测范围")
        self.max_res = self.bus.model_resolution_table["sts3215"] - 1
        # 校准时set_half_turn_homings把用户摆好的物理中位写成int(4095/2)=2047。
        # range_min/max只表示活动端点，不能再用它们的平均值冒充物理零位。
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
        for name in JOINT_NAMES:
            self.bus.write("Operating_Mode", name, OperatingMode.POSITION.value)
    def lock_current_pose(self, hold):
        """把刚读取的姿态写为目标后开启扭矩，避免接管瞬间跳动。"""
        hold = np.asarray(hold, dtype=float).flatten()
        unsafe = [
            f"{JOINT_NAMES[i]}={hold[i]:.1f}°"
            for i, (lo, hi) in enumerate(self.joint_limits)
            if not lo <= hold[i] <= hi
        ]
        if unsafe:
            self.bus.disconnect()
            raise RuntimeError(
                "当前无扭矩姿态超出测试安全范围，请扶稳机械臂并手动调整后重试: "
                + ", ".join(unsafe)
            )
        hold_raw = {
            name: int(round(self.zero_raw + float(pos) * self.max_res / 360.0))
            for name, pos in zip(JOINT_NAMES, hold)
        }
        try:
            self.bus.sync_write("Goal_Position", hold_raw, normalize=False)
            # 不调用Feetech.enable_torque()：它还会逐个写Lock寄存器，任一舵机
            # 无回包就会中断后续ID。机械保持只需要Torque_Enable。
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
        print("当前姿态已锁定，扭矩使能确认: ID1~7 = 1")

    def release_torque(self):
        """尽最大努力关闭全部舵机扭矩；单个ID失败不能阻止其他ID松开。"""
        if not self.bus:
            return
        values = {name: 0 for name in JOINT_NAMES}
        try:
            self.bus.sync_write("Torque_Enable", values, normalize=False)
        except Exception as exc:
            print(f"警告：广播关闭扭矩失败，改为逐个重试: {exc}")
            for name in JOINT_NAMES:
                try:
                    self.bus.write("Torque_Enable", name, 0, num_retry=5)
                except Exception as motor_exc:
                    print(f"警告：{name}关闭扭矩失败: {motor_exc}")
        self.torque_locked = False

    def disconnect(self):
        if self.bus:
            try:
                self.release_torque()
                print("已向ID1~7发送扭矩关闭命令，机械臂已松开")
            finally:
                # 已经直接关闭Torque_Enable；禁止disconnect再次逐个写易超时的Lock。
                self.bus.disconnect(disable_torque=False)
                self.torque_locked = False
    def get_joint_positions(self):
        vals = []
        for name in JOINT_NAMES:
            raw = int(self.bus.read("Present_Position", name, normalize=False))
            vals.append((raw - self.zero_raw) * 360.0 / self.max_res)
        return np.array(vals, dtype=np.float32)
    def get_raw_goal_and_present(self, joint_index):
        name = JOINT_NAMES[joint_index]
        goal = int(self.bus.read("Goal_Position", name, normalize=False))
        present = int(self.bus.read("Present_Position", name, normalize=False))
        return goal, present
    def set_joint_positions(self, positions_deg, duration=0.5):
        positions_deg = np.asarray(positions_deg).flatten()
        for i, (lo, hi) in enumerate(self.joint_limits):
            positions_deg[i] = np.clip(positions_deg[i], lo, hi)
        cmd_raw = {
            name: int(round(self.zero_raw + float(pos) * self.max_res / 360.0))
            for name, pos in zip(JOINT_NAMES, positions_deg)
        }
        self.bus.sync_write("Goal_Position", cmd_raw, normalize=False)

import cv2
class SimpleCamera:
    def __init__(self, device="/dev/video0", width=640, height=480):
        self.device = device
        self.width = width
        self.height = height
        self.last_error = ""
        if not os.path.exists(device):
            raise RuntimeError(f"摄像头设备不存在: {device}")
    def read(self):
        tmp_path = f"/tmp/verify_jacobian_{os.getpid()}.mjpg"
        cmd = [
            "v4l2-ctl", "-d", self.device,
            "--set-fmt-video", f"width={self.width},height={self.height},pixelformat=MJPG",
            "--stream-mmap", "--stream-count=1", "--stream-to", tmp_path,
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, timeout=3)
            if result.returncode != 0 or not os.path.exists(tmp_path):
                self.last_error = f"v4l2-ctl返回码={result.returncode}"
                return False, None
            with open(tmp_path, "rb") as f:
                data = f.read()
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                self.last_error = "MJPG图像解码失败"
                return False, None
            self.last_error = ""
            return True, frame
        except subprocess.TimeoutExpired:
            self.last_error = "v4l2-ctl取帧超时(3秒)"
            return False, None
        except Exception as exc:
            self.last_error = f"取帧异常: {exc}"
            return False, None
    def release(self):
        pass

def detect_red(frame, reference=None):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, np.array([0, 80, 50]), np.array([15, 255, 255]))
    mask2 = cv2.inRange(hsv, np.array([165, 80, 50]), np.array([180, 255, 255]))
    mask = cv2.bitwise_or(mask1, mask2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 50:
            continue
        M = cv2.moments(contour)
        if M["m00"] <= 0:
            continue
        center = np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])
        candidates.append((area, center))
    if not candidates:
        return None
    if reference is None:
        return max(candidates, key=lambda item: item[0])[1]
    reference = np.asarray(reference, dtype=float)
    nearest = min(candidates, key=lambda item: np.linalg.norm(item[1] - reference))[1]
    # 不能再相对“程序刚启动时的位置”设置120像素硬门槛。承重关节缓慢
    # 下垂时整幅画面会累计漂移，目标仍然存在却会被旧门槛错误拒绝。
    return nearest


def capture_red(cam, reference=None, attempts=4):
    """允许WSL摄像头偶发取帧失败，并区分取帧失败与红色检测失败。"""
    last_frame = None
    got_frame = False
    errors = []
    for _ in range(attempts):
        ret, frame = cam.read()
        if not ret or frame is None:
            errors.append(cam.last_error or "未知取帧错误")
            time.sleep(0.1)
            continue
        got_frame = True
        last_frame = frame
        point = detect_red(frame, reference=reference)
        if point is not None:
            return point, frame, "ok"
        time.sleep(0.1)
    if got_frame:
        return None, last_frame, "已取得图像，但红色目标检测失败"
    detail = errors[-1] if errors else "未知取帧错误"
    return None, None, f"摄像头取帧失败：{detail}"


def choose_safe_delta(requested_delta, uv, jacobian_column, width=640, height=480):
    """缩小摆角，使理论上的正负端点都离画面边缘至少35像素。"""
    margin = 35.0
    pixel_per_degree = np.asarray(jacobian_column, dtype=float) * np.radians(1.0)
    limits = [float(requested_delta)]
    for coordinate, rate, size in zip(uv, pixel_per_degree, (width, height)):
        if abs(rate) < 1e-9:
            continue
        available = min(float(coordinate) - margin, size - margin - float(coordinate))
        if available <= 0.0:
            return 0.0
        limits.append(0.85 * available / abs(rate))
    return min(limits)

def save_debug_frame(frame, point, path):
    annotated = frame.copy()
    if point is not None:
        cv2.circle(annotated, (int(point[0]), int(point[1])), 12, (0, 255, 0), 2)
        cv2.putText(
            annotated, f"({point[0]:.1f},{point[1]:.1f})",
            (int(point[0]) + 14, int(point[1]) - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2,
        )
    cv2.imwrite(str(path), annotated)

def wait_for_joint(arm, joint_index, target_deg, timeout=2.5, tolerance=0.25):
    """等待舵机接近目标，返回最后一次实测角度；不假设固定0.6秒内已到位。"""
    deadline = time.time() + timeout
    measured = arm.get_joint_positions()
    while time.time() < deadline:
        measured = arm.get_joint_positions()
        if abs(float(measured[joint_index]) - float(target_deg)) <= tolerance:
            break
        time.sleep(0.1)
    time.sleep(0.2)
    return measured


def wait_for_pose(arm, target_deg, timeout=5.0, tolerance=0.25):
    """等待整个姿态稳定；返回实测角、耗时和是否真正到位。"""
    target_deg = np.asarray(target_deg, dtype=float)
    start = time.time()
    deadline = time.time() + timeout
    measured = arm.get_joint_positions()
    stable_reads = 0
    reached = False
    while time.time() < deadline:
        measured = arm.get_joint_positions()
        if np.max(np.abs(measured[:6] - target_deg[:6])) <= tolerance:
            stable_reads += 1
            if stable_reads >= 2:
                reached = True
                break
        else:
            stable_reads = 0
        time.sleep(0.1)
    time.sleep(0.2)
    return measured, time.time() - start, reached

def adjoint_matrix(T):
    R = T[:3, :3]
    p = T[:3, 3]
    Ad = np.zeros((6, 6))
    Ad[:3, :3] = R
    Ad[3:, 3:] = R
    pxR = np.array([[0, -p[2], p[1]], [p[2], 0, -p[0]], [-p[1], p[0], 0]]) @ R
    # twist 顺序为 [线速度, 角速度]
    Ad[:3, 3:] = pxR
    return Ad

def compute_theoretical_jacobian(q_deg, K, T_ee2cam, uv=None, Z=0.20):
    fx, fy = K[0,0], K[1,1]
    cx, cy = K[0,2], K[1,2]
    robot = AlohaMiniRobotModel()
    q_rad = np.radians(q_deg[:6])
    T_base2ee = robot.forward_kinematics(q_rad, return_all=False)
    J_robot = robot.geometric_jacobian(q_rad)
    R_ee2base = T_base2ee[:3, :3].T
    rotate_base_to_ee = np.zeros((6, 6))
    rotate_base_to_ee[:3, :3] = R_ee2base
    rotate_base_to_ee[3:, 3:] = R_ee2base
    J_robot_ee = rotate_base_to_ee @ J_robot
    Ad_ee2cam_mat = adjoint_matrix(T_ee2cam)
    if uv is None:
        uv = np.array([cx, cy])
    x = (uv[0] - cx) / fx
    y = (uv[1] - cy) / fy
    L = np.array([[-1.0/Z, 0.0, x/Z, x*y, -(1+x*x), y], [0.0, -1.0/Z, y/Z, 1+y*y, -x*y, -x]])
    L_pixel = np.diag([fx, fy]) @ L
    return L_pixel @ Ad_ee2cam_mat @ J_robot_ee

def main():
    short_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "wrist_yaw"]
    parser = argparse.ArgumentParser(description="AlohaMini解析图像雅可比实机验证")
    parser.add_argument(
        "--joint", choices=short_names,
        help="只验证指定关节；默认依次验证全部六个运动关节",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("  Jacobian 验证")
    print("=" * 70)
    intrinsics = np.load(Path.home() / ".cache/lerobot/camera_intrinsics.npz")
    K = intrinsics["K"]
    handeye = np.load(Path.home() / ".cache/lerobot/hand_eye_calibration.npz")
    T_ee2cam = handeye["T_ee2cam"]
    print(f"内参: fx={K[0,0]:.1f}, fy={K[1,1]:.1f}")
    arm = LeftArmInterface()
    arm.connect()
    cam = SimpleCamera()
    print("\n读取锁定参考姿态（仅用于无冲击接管，不作为测试初始角）...")
    hold_q = arm.get_joint_positions()
    arm.lock_current_pose(hold_q)
    # 在用户松手并确认以前，清理时至少可以恢复到锁定参考姿态。
    q0 = hold_q.copy()

    cleanup_state = {"done": False}
    def restore_and_disconnect():
        if cleanup_state["done"]:
            return
        cleanup_state["done"] = True
        try:
            print("\n安全清理：恢复测试前姿态...")
            arm.set_joint_positions(q0)
            time.sleep(0.5)
        except Exception as exc:
            print(f"警告：恢复初始姿态失败: {exc}")
        try:
            arm.disconnect()
        except Exception:
            pass
        try:
            cam.release()
        except Exception:
            pass
    atexit.register(restore_and_disconnect)
    input("\n姿态已经锁定，请慢慢松手；确认机械臂保持稳定后按回车寻找红色目标...")
    print("\n读取松手并稳定后的测试初始关节角...")
    q0 = arm.get_joint_positions()
    print(f"测试初始角度: {np.round(q0[:6], 1)}")
    print("\n寻找红色目标...")
    p0, frame, initial_status = capture_red(cam, attempts=10)
    if p0 is None:
        print(f"未检测到红色目标！原因：{initial_status}")
        restore_and_disconnect()
        return
    initial_frame = frame.copy()
    print(f"目标初始像素: ({p0[0]:.1f}, {p0[1]:.1f})")
    input("\n确认后按回车开始...")
    # 承重俯仰关节存在静摩擦/回差，±1°不足以形成有效实测跨度；roll对图像
    # 影响也很小，需要更大角度越过像素噪声。pan/yaw保持±1°。
    DELTAS = [1.0, 3.0, 3.0, 3.0, 5.0, 1.0]
    print("\n" + "=" * 70)
    print(f"  逐个关节自适应小角度摆动: {DELTAS} 度")
    print("=" * 70)
    results = []
    debug_dir = Path.home() / "lerobot_alohamini_lite" / "jacobian_debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    selected_indices = (
        [short_names.index(args.joint)] if args.joint else list(range(len(short_names)))
    )
    for i in selected_indices:
        name = short_names[i]
        print(f"\n--- 关节 {i+1}: {name} ---")
        # 每个关节开始前都在恢复姿态重新取基准帧，避免把一次偶发取帧失败
        # 或前一关节的回差误当成目标丢失。
        arm.set_joint_positions(q0)
        wait_for_pose(arm, q0)
        p_base, base_frame, base_status = capture_red(cam, reference=p0)
        if p_base is None:
            print(f"  无法取得基准目标：{base_status}，跳过")
            continue
        q_base_measured = arm.get_joint_positions()
        # 后续关节使用最近一次可靠位置作参照，不再永远绑定程序启动时的位置。
        p0 = p_base.copy()
        save_debug_frame(base_frame, p_base, debug_dir / f"{name}_initial.jpg")
        J_image_theory = compute_theoretical_jacobian(
            q_base_measured, K, T_ee2cam, uv=p_base
        )
        requested_delta = DELTAS[i]
        DELTA = choose_safe_delta(requested_delta, p_base, J_image_theory[:, i])
        if DELTA < 0.5:
            print("  目标离画面边缘太近，无法安全完成正负摆动；请先把目标移近画面中心")
            continue
        if DELTA < requested_delta - 0.05:
            print(
                f"  为防止目标出画面，摆角由 {requested_delta:.1f}° "
                f"自动缩小为 {DELTA:.2f}°"
            )
        lo, hi = arm.joint_limits[i]
        limit_margin = 0.25
        # 靠近端点时不要继续朝机械极限施力，直接以当前位置作为一端，
        # 只向校准范围内部做单侧差分。
        delta_plus = DELTA if q0[i] + DELTA <= hi - limit_margin else 0.0
        delta_minus = DELTA if q0[i] - DELTA >= lo + limit_margin else 0.0
        if delta_plus + delta_minus < 1.0:
            print("  校准范围内可用运动跨度不足1°，跳过该关节")
            continue
        if delta_plus < DELTA - 0.05 or delta_minus < DELTA - 0.05:
            print(
                "  接近校准端点，改用非对称安全摆动: "
                f"+{delta_plus:.2f}° / -{delta_minus:.2f}°"
            )
        du_command_theory = J_image_theory[0, i] * np.radians(delta_plus)
        dv_command_theory = J_image_theory[1, i] * np.radians(delta_plus)
        print(
            f"按单关节命令预测: +{delta_plus:.2f}° -> "
            f"du={du_command_theory:+.1f}, dv={dv_command_theory:+.1f}"
        )
        q_plus = q0.copy()
        q_plus[i] += delta_plus
        arm.set_joint_positions(q_plus)
        q_plus_waited, plus_wait, plus_reached = wait_for_pose(arm, q_plus)
        p_plus, frame_plus, plus_status = capture_red(cam, reference=p_base)
        # 摄像头取帧可能持续数秒，必须在照片完成后重读全部关节角。
        q_plus_measured = arm.get_joint_positions()
        plus_goal_raw, plus_present_raw = arm.get_raw_goal_and_present(i)
        print(
            f"正向端跟随: 命令={q_plus[i]:+.2f}°, "
            f"等待结束={q_plus_waited[i]:+.2f}°, 拍照时={q_plus_measured[i]:+.2f}°, "
            f"误差={q_plus_measured[i]-q_plus[i]:+.2f}°, "
            f"等待={plus_wait:.2f}s, 到位={'是' if plus_reached else '否'}, "
            f"raw Goal={plus_goal_raw}, Present={plus_present_raw}"
        )
        if frame_plus is not None:
            save_debug_frame(frame_plus, p_plus, debug_dir / f"{name}_plus.jpg")
        q_minus = q0.copy()
        q_minus[i] -= delta_minus
        arm.set_joint_positions(q_minus)
        q_minus_waited, minus_wait, minus_reached = wait_for_pose(arm, q_minus)
        p_minus, frame_minus, minus_status = capture_red(cam, reference=p_base)
        q_minus_measured = arm.get_joint_positions()
        minus_goal_raw, minus_present_raw = arm.get_raw_goal_and_present(i)
        print(
            f"反向端跟随: 命令={q_minus[i]:+.2f}°, "
            f"等待结束={q_minus_waited[i]:+.2f}°, 拍照时={q_minus_measured[i]:+.2f}°, "
            f"误差={q_minus_measured[i]-q_minus[i]:+.2f}°, "
            f"等待={minus_wait:.2f}s, 到位={'是' if minus_reached else '否'}, "
            f"raw Goal={minus_goal_raw}, Present={minus_present_raw}"
        )
        if frame_minus is not None:
            save_debug_frame(frame_minus, p_minus, debug_dir / f"{name}_minus.jpg")
        arm.set_joint_positions(q0)
        wait_for_pose(arm, q0)
        if p_plus is None or p_minus is None:
            print(
                "  无法完成测量，跳过。"
                f"正向端：{plus_status}；负向端：{minus_status}"
            )
            continue
        print(
            f"原始像素: p0=({p_base[0]:.1f},{p_base[1]:.1f}), "
            f"p+=({p_plus[0]:.1f},{p_plus[1]:.1f}), "
            f"p-=({p_minus[0]:.1f},{p_minus[1]:.1f})"
        )
        joint_span = q_plus_measured - q_minus_measured
        actual_span = joint_span[i]
        print(
            f"舵机实测跨度: {actual_span:+.2f}° "
            f"(期望 {delta_plus + delta_minus:.2f}°)"
        )
        other_indices = [j for j in range(6) if j != i]
        other_drift = float(np.max(np.abs(joint_span[other_indices])))
        print(f"其他关节在两张图之间的最大变化: {other_drift:.2f}°")
        if abs(actual_span) < 0.5:
            print("  舵机未完成足够运动，结果无效，跳过")
            continue
        # 用拍摄两张照片时“全部关节”的真实角度差预测像素跨度。
        # 这样承重关节下垂不会再被错算成当前被测关节的效果。
        q_mid = 0.5 * (q_plus_measured + q_minus_measured)
        uv_mid = 0.5 * (p_plus + p_minus)
        J_span = compute_theoretical_jacobian(q_mid, K, T_ee2cam, uv=uv_mid)
        theory_vec = J_span @ np.radians(joint_span)
        actual_vec = p_plus - p_minus
        du_theory, dv_theory = theory_vec
        du_actual, dv_actual = actual_vec
        print(
            f"按全部实测关节变化预测跨度: du={du_theory:+.1f}, dv={dv_theory:+.1f}"
        )
        print(f"图像实际跨度: du={du_actual:+.1f}, dv={dv_actual:+.1f}")
        theory_norm = float(np.linalg.norm(theory_vec))
        actual_norm = float(np.linalg.norm(actual_vec))
        if theory_norm < 2.0 or actual_norm < 2.0:
            print("对比结果: INCONCLUSIVE 像素位移仍过小")
            continue
        cosine = float(np.dot(theory_vec, actual_vec) / (theory_norm * actual_norm))
        magnitude_ratio = actual_norm / theory_norm
        match = cosine >= 0.70
        match_str = "OK" if match else "FAIL 方向不匹配！"
        print(f"对比结果: {match_str}")
        print(f"方向余弦={cosine:+.3f}, 幅值比={magnitude_ratio:.2f}")
        results.append({"joint": name, "du_theory": du_theory, "dv_theory": dv_theory,
                        "du_actual": du_actual, "dv_actual": dv_actual, "match": match,
                        "cosine": cosine, "magnitude_ratio": magnitude_ratio})
    print("\n" + "=" * 70)
    print("  汇总")
    print("=" * 70)
    print(f"{'关节':15s} {'du理论':>8s} {'du实际':>8s} {'dv理论':>8s} {'dv实际':>8s} {'状态':>6s}")
    for r in results:
        status = "OK" if r["match"] else "FAIL"
        print(f"{r['joint']:15s} {r['du_theory']:>+8.1f} {r['du_actual']:>+8.1f} {r['dv_theory']:>+8.1f} {r['dv_actual']:>+8.1f} {status:>6s}")
    restore_and_disconnect()
    print("\n完成")

if __name__ == "__main__":
    main()
