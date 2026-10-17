#!/usr/bin/env python3
"""列出升降/腕原图里的绿色块，判断开关是否在画面内。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

OUT = Path("/tmp/approach_from_here")


def blobs(name: str, path: Path) -> None:
    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (35, 40, 40), (95, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"== {name} {w}x{h} green_px={int(mask.sum() // 255)}")
    ranked = sorted(cnts, key=cv2.contourArea, reverse=True)[:8]
    for c in ranked:
        area = cv2.contourArea(c)
        if area < 20:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        m = cv2.moments(c)
        cx = m["m10"] / max(m["m00"], 1e-6)
        cy = m["m01"] / max(m["m00"], 1e-6)
        print(
            f"  area={area:.0f} bbox=({x},{y},{x+bw},{y+bh}) "
            f"centroid=({cx:.0f},{cy:.0f}) size={bw}x{bh}"
        )


if __name__ == "__main__":
    blobs("lift", OUT / "lift_raw.jpg")
    blobs("wrist", OUT / "wrist_raw.jpg")
