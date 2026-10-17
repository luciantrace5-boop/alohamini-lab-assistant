#!/usr/bin/env python3
"""
WSL端ZMQ摄像头测试脚本
用法:
   source ~/miniconda/etc/profile.d/conda.sh
   conda activate lerobot_alohamini_lite
   python test_zmq_camera.py
"""

import logging

logging.basicConfig(level=logging.INFO)

from lerobot.cameras.zmq import ZMQCamera, ZMQCameraConfig

def main():
    # Windows主机IP，从WSL里通常可以通过这个获取:
    # ip route | grep default | awk '{print $3}'
    # 常见值: 172.x.x.x 或 10.x.x.x
    # 如果下面连不上，就在WSL里运行 `ip route | grep default` 看实际网关IP
    WINDOWS_HOST = "172.18.208.1"

    config = ZMQCameraConfig(
        host=WINDOWS_HOST,
        port=5555,
        camera_name="head_camera",
        width=640,
        height=480,
        timeout_ms=5000,
    )

    print(f"Connecting to ZMQ camera at {WINDOWS_HOST}:5555...")
    camera = ZMQCamera(config)
    camera.connect()

    print("Connected! Reading 10 frames...")
    for i in range(10):
        frame = camera.read()
        print(f"Frame {i+1}: shape={frame.shape}, dtype={frame.dtype}")

    camera.disconnect()
    print("Done!")


if __name__ == "__main__":
    main()
