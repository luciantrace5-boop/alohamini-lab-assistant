#!/usr/bin/env python3
import cv2
import numpy as np

img = cv2.imread("/tmp/approach_from_here/lift_raw.jpg")
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
mask = cv2.inRange(hsv, (35, 40, 40), (95, 255, 255))
x, y, bw, bh = 216, 303, 27, 9
roi = mask[y : y + bh, x : x + bw]
for i in range(bh):
    print(f"y={y+i:3d} raw={int(np.count_nonzero(roi[i])):3d}")
