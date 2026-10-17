#!/usr/bin/env python3
"""腕图绿窗每一行的绿色像素，看下沿是不是被框多包了。"""
import cv2
import numpy as np

img = cv2.imread("/tmp/approach_from_here/wrist_raw.jpg")
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
mask = cv2.inRange(hsv, (35, 40, 40), (95, 255, 255))
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cnt = max(cnts, key=cv2.contourArea)
x, y, bw, bh = cv2.boundingRect(cnt)
print("bbox", [x, y, x + bw, y + bh], "wh", bw, bh)
raw = mask[y : y + bh, x : x + bw]
cl = closed[y : y + bh, x : x + bw]
for i in range(bh):
    print(
        f"y={y+i:3d} raw={int(np.count_nonzero(raw[i])) :3d} closed={int(np.count_nonzero(cl[i])):3d}"
    )
zoom = img[y - 30 : y + bh + 40, x - 30 : x + bw + 30].copy()
cv2.rectangle(zoom, (30, 30), (30 + bw, 30 + bh), (0, 255, 0), 1)
cv2.drawMarker(zoom, (30 + bw // 2, 30 + bh), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
cv2.imwrite("/tmp/approach_from_here/wrist_green_rows.jpg", zoom)
