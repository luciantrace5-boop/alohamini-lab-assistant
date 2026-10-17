#!/usr/bin/env python3
"""绿框里每一行的亮度，找中间那道缝。"""
import cv2
import numpy as np

img = cv2.imread("/tmp/approach_from_here/lift_raw.jpg")
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
x, y, bw, bh = 217, 303, 26, 8
roi = img[y : y + bh, x : x + bw]
v = hsv[y : y + bh, x : x + bw, 2]
print("bbox", x, y, x + bw, y + bh)
for i in range(bh):
    print(
        f"y={y+i:3d} V={float(v[i].mean()):5.1f} G={float(roi[i,:,1].mean()):5.1f}"
    )
