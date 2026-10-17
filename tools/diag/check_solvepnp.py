#!/usr/bin/env python3
"""检查 solvePnP 输出的一致性"""
import numpy as np
import cv2
from pathlib import Path

# 读取内参
d = np.load(Path.home() / '.cache/lerobot/camera_intrinsics.npz')
K, dist = d['K'], d['dist']

# 棋盘格3D点
objp = np.zeros((6*9, 3), np.float32)
objp[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2) * 0.018

print("检查各姿态下 solvePnP 的相机到棋盘格距离:")
print("-" * 50)

for i in range(1, 21):
    img_path = f'/tmp/handeye_pose_{i:02d}.jpg'
    img = cv2.imread(img_path)
    if img is None:
        continue
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCorners(gray, (9, 6), None)
    if ret:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        success, rvec, tvec = cv2.solvePnP(objp, corners, K, dist)
        if success:
            dist_val = np.linalg.norm(tvec)
            print(f"姿态 {i:02d}: 距离 = {dist_val:.3f} m")

print("-" * 50)
print("如果距离忽大忽小 (比如 0.2m -> 0.8m -> 0.3m)，说明 solvePnP/内参可能有问题")
print("如果距离相对稳定 (比如都在 0.2~0.4m 范围内)，说明 solvePnP 是准的")
