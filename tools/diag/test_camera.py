#!/usr/bin/env python3
"""快速测试WSL摄像头是否能被OpenCV读取."""

import cv2
from lerobot.cameras.opencv import OpenCVCamera
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig

print("=" * 50)
print("测试1: 直接用 cv2.VideoCapture 打开 /dev/video0")
print("=" * 50)

for target in ["/dev/video0", "/dev/video1", 0, 1]:
    cap = cv2.VideoCapture(target)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print(f"✅ {target}: 成功读取, 分辨率={frame.shape}")
        else:
            print(f"⚠️  {target}: 打开了但读取失败")
    else:
        print(f"❌ {target}: 无法打开")
    cap.release()

print("\n" + "=" * 50)
print("测试2: 用 lerobot 的 OpenCVCamera 读取")
print("=" * 50)

try:
    config = OpenCVCameraConfig(index_or_path="/dev/video0", warmup_s=1)
    camera = OpenCVCamera(config)
    camera.connect()

    frame = camera.read()
    print(f"✅ OpenCVCamera 成功读取, 分辨率={frame.shape}, dtype={frame.dtype}")

    # 保存一帧看看
    import numpy as np
    from PIL import Image
    img = Image.fromarray(frame)
    img.save("/home/lenovo/lerobot_alohamini_lite/test_camera_frame.png")
    print("📷 已保存测试图像到 test_camera_frame.png")

    camera.disconnect()
except Exception as e:
    print(f"❌ OpenCVCamera 失败: {e}")

print("\n测试完成!")
