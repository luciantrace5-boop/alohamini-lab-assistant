#!/usr/bin/env python3
"""
相机内参标定脚本 (WSL兼容版)

使用v4l2-ctl抓图 + OpenCV棋盘格标定。

需要准备：
- 打印的棋盘格标定板（推荐9x6内部角点，每个格子25mm）
- 将棋盘格贴在硬纸板上，保持平整

使用方法：
1. 将棋盘格放在摄像头前
2. 运行脚本，按提示移动棋盘格到不同角度
3. 脚本自动收集图像后计算内参
4. 结果保存到 ~/.cache/lerobot/camera_intrinsics.npz

作者: Claude Code
日期: 2026-07-04
"""

import argparse
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
# The legacy camera_intrinsics.npz is consumed as the left/wrist camera by
# calibrate_lift_dual_camera.py. Current AlohaMini wiring maps that camera to
# /dev/video2; the chest camera is /dev/video0 and must use a separate output.
CAMERA_DEVICE = "/dev/video2"
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# 棋盘格参数（内部角点数）
CHESSBOARD_ROWS = 6      # 内部角点行数
CHESSBOARD_COLS = 9      # 内部角点列数
SQUARE_SIZE = 0.018  # 用户测量实际方格大小为18mm      # 每个格子边长，单位：米 (25mm)

MIN_IMAGES = 15          # 最少需要多少张图像
TARGET_IMAGES = 20       # 目标收集图像数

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
# 主标定流程
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Capture chessboard frames and calibrate one camera")
    parser.add_argument(
        "--device",
        default=CAMERA_DEVICE,
        help="V4L2 camera device (current left wrist: /dev/video2; chest: /dev/video0)",
    )
    parser.add_argument("--width", type=int, default=CAMERA_WIDTH)
    parser.add_argument("--height", type=int, default=CAMERA_HEIGHT)
    parser.add_argument(
        "--output",
        type=Path,
        help="Output .npz path (default: legacy camera_intrinsics.npz; use a distinct filename for the chest camera)",
    )
    args = parser.parse_args()
    if args.width <= 0 or args.height <= 0:
        parser.error("--width and --height must be positive")

    camera_device = args.device
    camera_width, camera_height = args.width, args.height

    print("=" * 70)
    print("  相机内参标定")
    print("=" * 70)
    print(f"\n配置:")
    print(f"  棋盘格: {CHESSBOARD_COLS}x{CHESSBOARD_ROWS} 内部角点")
    print(f"  格子大小: {SQUARE_SIZE*1000:.0f}mm")
    print(f"  摄像头设备: {camera_device}")
    print(f"  图像尺寸: {camera_width}x{camera_height}")
    print(f"  目标图像数: {TARGET_IMAGES}")
    print(f"  最少图像数: {MIN_IMAGES}")
    print("\n📋 操作步骤:")
    print("  1. 将打印的棋盘格贴在硬纸板上")
    print("  2. 手持棋盘格在摄像头前")
    print("  3. 每次按回车抓图，尽量变换角度和距离")
    print("  4. 确保棋盘格占画面1/4到1/2")
    print("  5. 收集足够图像后自动计算内参")
    print("=" * 70)

    input("\n按回车开始连接摄像头...")

    cap = V4L2Camera(camera_device, width=camera_width, height=camera_height)
    try:
        cap.connect()
    except Exception as e:
        logger.error(f"摄像头连接失败: {e}")
        sys.exit(1)

    # 预热
    for _ in range(5):
        cap.read()
        time.sleep(0.1)

    # 准备世界坐标系下的棋盘格角点（3D）
    objp = np.zeros((CHESSBOARD_ROWS * CHESSBOARD_COLS, 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHESSBOARD_COLS, 0:CHESSBOARD_ROWS].T.reshape(-1, 2) * SQUARE_SIZE

    # 存储所有图像的角点
    objpoints = []  # 3D点列表
    imgpoints = []  # 2D像素点列表
    captured_count = 0

    print(f"\n🚀 开始收集图像，目标 {TARGET_IMAGES} 张...")
    print("提示: 手持棋盘格，变换不同角度、距离、倾斜度")
    print("      检测到棋盘格后按回车保存，输入 done 结束\n")

    while captured_count < TARGET_IMAGES:
        ret, frame = cap.read()
        if not ret or frame is None:
            logger.warning("摄像头读取失败")
            time.sleep(0.3)
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(
            gray, (CHESSBOARD_COLS, CHESSBOARD_ROWS),
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        )

        # 保存预览
        display = frame.copy()
        if found:
            cv2.drawChessboardCorners(display, (CHESSBOARD_COLS, CHESSBOARD_ROWS), corners, found)
            status_color = (0, 255, 0)
            status_text = "DETECTED - Press ENTER to capture"
        else:
            status_color = (0, 0, 255)
            status_text = "NO CHESSBOARD - adjust position"

        cv2.putText(display, f"[{captured_count}/{TARGET_IMAGES}] {status_text}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 2)
        preview_path = "/tmp/calib_preview.jpg"
        cv2.imwrite(preview_path, display)

        if found:
            user_input = input(f"  检测到棋盘格！按回车保存 / 输入 done 结束收集: ").strip().lower()
            if user_input == 'done':
                break
            elif user_input == '':
                # 亚像素精化
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

                objpoints.append(objp.copy())
                imgpoints.append(corners_refined)
                captured_count += 1

                # 保存当前图像
                img_save_path = f"/tmp/calib_img_{captured_count:02d}.jpg"
                cv2.imwrite(img_save_path, frame)
                logger.info(f"✅ 已保存第 {captured_count} 张图像")
        else:
            input(f"  未检测到棋盘格，调整位置后按回车重试: ").strip()

    print(f"\n📊 收集完成: {captured_count} 张图像")

    if captured_count < MIN_IMAGES:
        logger.error(f"图像数量不足 ({captured_count} < {MIN_IMAGES})，无法标定")
        cap.release()
        sys.exit(1)

    # 执行标定
    print("\n🔧 正在计算内参...")
    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints,
        (camera_width, camera_height),
        None, None
    )

    if not ret:
        logger.error("标定失败")
        cap.release()
        sys.exit(1)

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    # 计算重投影误差
    total_error = 0
    for i in range(len(objpoints)):
        imgpoints2, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], K, dist)
        error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
        total_error += error
    mean_error = total_error / len(objpoints)

    # 保存结果
    save_path = args.output or Path.home() / ".cache/lerobot/camera_intrinsics.npz"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        save_path,
        K=K,
        dist=dist,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        width=camera_width,
        height=camera_height,
        mean_reprojection_error=mean_error,
        num_images=captured_count,
    )

    print("\n" + "=" * 70)
    print("  标定完成")
    print("=" * 70)
    print(f"  内参矩阵 K:")
    print(f"    [[{fx:.2f}, 0.00, {cx:.2f}]")
    print(f"     [0.00, {fy:.2f}, {cy:.2f}]")
    print(f"     [0.00, 0.00, 1.00]]")
    print(f"  畸变系数: {dist.flatten()}")
    print(f"  平均重投影误差: {mean_error:.3f} 像素")
    print(f"  图像数量: {captured_count}")
    print(f"  保存路径: {save_path}")
    print("=" * 70)

    cap.release()


if __name__ == "__main__":
    main()
