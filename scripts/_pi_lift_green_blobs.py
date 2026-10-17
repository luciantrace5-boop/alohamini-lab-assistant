#!/usr/bin/env python3
"""看升降台原图里，模型点附近的绿色连通域。"""
import cv2
import numpy as np
from pathlib import Path

img = cv2.imread("/tmp/approach_from_here/lift_raw.jpg")
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
ranges = {
    "strict": ((35, 40, 40), (95, 255, 255)),
    "loose": ((25, 20, 20), (100, 255, 255)),
}
u, v = 227, 331
for name, (lo, hi) in ranges.items():
    mask = cv2.inRange(hsv, lo, hi)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rows = []
    for cnt in cnts:
        area = float(cv2.contourArea(cnt))
        if area < 8:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        du = 0 if x <= u <= x + bw else min(abs(u - x), abs(u - (x + bw)))
        dv = 0 if y <= v <= y + bh else min(abs(v - y), abs(v - (y + bh)))
        dist = (du * du + dv * dv) ** 0.5
        if dist < 80:
            rows.append((round(dist, 1), int(area), [x, y, x + bw, y + bh], bw, bh))
    rows.sort()
    print(name, rows[:8])
    cv2.imwrite(f"/tmp/approach_from_here/lift_mask_{name}.jpg", mask)
