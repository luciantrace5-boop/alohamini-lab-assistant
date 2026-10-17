#!/usr/bin/env python3
import cv2
import numpy as np

img = cv2.imread("/tmp/approach_from_here/lift_lock.jpg")
raw = cv2.imread("/tmp/approach_from_here/lift_raw.jpg")
h, w = img.shape[:2]
print("size", w, h)
b, g, r = cv2.split(img)
red = (r.astype(int) > 180) & (g.astype(int) < 90) & (b.astype(int) < 90)
ys, xs = np.where(red)
print(
    "red",
    len(xs),
    "bbox",
    int(xs.min()),
    int(ys.min()),
    int(xs.max()),
    int(ys.max()),
    "cen",
    round(float(xs.mean()), 1),
    round(float(ys.mean()), 1),
)
ann = (g.astype(int) > 180) & (r.astype(int) < 80) & (b.astype(int) < 80)
ys2, xs2 = np.where(ann)
if len(xs2):
    print("green_ann", int(xs2.min()), int(ys2.min()), int(xs2.max()), int(ys2.max()))
hsv = cv2.cvtColor(raw, cv2.COLOR_BGR2HSV)
mask = cv2.inRange(hsv, (35, 40, 40), (95, 255, 255))
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:6]:
    area = cv2.contourArea(c)
    if area < 30:
        continue
    x, y, bw, bh = cv2.boundingRect(c)
    m = cv2.moments(c)
    cx = m["m10"] / max(m["m00"], 1)
    cy = m["m01"] / max(m["m00"], 1)
    print(
        "raw_green area=%d bbox=(%d,%d,%d,%d) cen=(%.0f,%.0f)"
        % (area, x, y, x + bw, y + bh, cx, cy)
    )
u, v = 255, 308
y0, y1 = max(0, v - 100), min(h, v + 100)
x0, x1 = max(0, u - 120), min(w, u + 120)
cv2.imwrite("/tmp/approach_from_here/lift_crop.jpg", raw[y0:y1, x0:x1])
print("crop", x0, y0, x1, y1)
