#!/usr/bin/env python3
"""
快速识别哪个 /dev/videoX 是左臂手前摄像头。
分别打开 /dev/video0 和 /dev/video1，显示画面（5秒），并保存截图。
"""
import cv2
import time
import os

print("=" * 60)
print("摄像头识别工具")
print("=" * 60)
print("\n我会依次尝试打开 /dev/video0 和 /dev/video1")
print("每个摄像头会显示5秒画面，请确认哪个是左臂手前视角\n")

save_dir = "/home/lenovo/lerobot_alohamini_lite"

for idx in [0, 1]:
    dev = f"/dev/video{idx}"
    print(f"\n--- 测试 {dev} ---")
    cap = cv2.VideoCapture(dev)
    if not cap.isOpened():
        print(f"❌ 无法打开 {dev}")
        continue

    # 读取几帧预热
    for _ in range(5):
        ret, frame = cap.read()
        time.sleep(0.1)

    if not ret:
        print(f"⚠️ 打开了 {dev} 但无法读取帧")
        cap.release()
        continue

    print(f"✅ 成功读取, 分辨率={frame.shape}")

    # 保存截图
    save_path = os.path.join(save_dir, f"camera_test_video{idx}.png")
    cv2.imwrite(save_path, frame)
    print(f"📷 截图已保存: {save_path}")

    # 显示画面5秒
    print("正在显示画面（5秒）...")
    start = time.time()
    while time.time() - start < 5:
        ret, frame = cap.read()
        if ret:
            cv2.imshow(f"Camera {dev} - Press Q to skip", frame)
        if cv2.waitKey(30) & 0xFF == ord('q'):
            print("用户跳过")
            break

    cv2.destroyAllWindows()
    cap.release()

print("\n" + "=" * 60)
print("测试完成！")
print("请查看项目目录下的 camera_test_video0.png 和 camera_test_video1.png")
print("确认哪个是左臂手前摄像头，然后告诉我对应的 /dev/videoX")
print("=" * 60)
