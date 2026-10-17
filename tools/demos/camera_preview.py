#!/usr/bin/env python3
r"""
实时摄像头预览（WSL兼容版）

独立运行，每秒抓取一帧并保存为 preview.jpg。
标定时可以后台运行这个脚本，用Windows图片查看器打开 preview.jpg 实时观察画面。

使用方法：
1. 终端1运行: PYTHONPATH=src python camera_preview.py
2. 终端2运行标定脚本
3. 在Windows文件管理器打开: \\wsl$\Ubuntu-22.04\home\lenovo\lerobot_alohamini_lite\preview.jpg
   或者用WSL路径: ~/lerobot_alohamini_lite/preview.jpg
4. 标定过程中实时观察画面，调整棋盘格位置

按 Ctrl+C 停止预览
"""

import os
import subprocess
import time

import cv2
import numpy as np

CAMERA_DEVICE = "/dev/video0"
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# 棋盘格配置（与标定脚本一致）
CHESSBOARD_ROWS = 6
CHESSBOARD_COLS = 9

OUTPUT_PATH = "/home/lenovo/lerobot_alohamini_lite/preview.jpg"


def read_frame():
    tmp_path = f"/tmp/preview_frame_{os.getpid()}.mjpg"
    cmd = [
        "v4l2-ctl", "-d", CAMERA_DEVICE,
        "--set-fmt-video", f"width={CAMERA_WIDTH},height={CAMERA_HEIGHT},pixelformat=MJPG",
        "--stream-mmap", "--stream-count=1", "--stream-to", tmp_path,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=3)
        if result.returncode != 0 or not os.path.exists(tmp_path) or os.path.getsize(tmp_path) < 100:
            return None
        with open(tmp_path, "rb") as f:
            data = f.read()
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        return frame
    except Exception:
        return None


def main():
    print("=" * 60)
    print("  摄像头实时预览")
    print("=" * 60)
    print(f"\n刷新间隔: 0.5秒")
    print(f"保存路径: {OUTPUT_PATH}")
    print(f"\n你可以在Windows上打开此文件实时观察")
    print(f"  WSL路径: ~/lerobot_alohamini_lite/preview.jpg")
    print(f"  Windows路径: //wsl$/Ubuntu-22.04/home/lenovo/lerobot_alohamini_lite/preview.jpg")
    print(f"\n提示: 用Windows照片应用打开后，标定时它会自动刷新")
    print("按 Ctrl+C 停止\n")
    print("=" * 60)

    try:
        while True:
            frame = read_frame()
            if frame is not None:
                # 尝试检测棋盘格并画出来
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                found, corners = cv2.findChessboardCorners(
                    gray, (CHESSBOARD_COLS, CHESSBOARD_ROWS),
                    cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
                )
                display = frame.copy()
                if found:
                    cv2.drawChessboardCorners(display, (CHESSBOARD_COLS, CHESSBOARD_ROWS), corners, found)
                    cv2.putText(display, "Chessboard FOUND", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                else:
                    cv2.putText(display, "No chessboard", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                cv2.imwrite(OUTPUT_PATH, display)
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n预览已停止")


if __name__ == "__main__":
    main()
