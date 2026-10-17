#!/usr/bin/env python3
"""用上次锁定的原图，看腕图模板峰和升降射线的极线差多少。"""
from __future__ import annotations

import cv2
import numpy as np

from target_range import (
    LIFT_K_PATH,
    LEFT_K_PATH,
    _load_camera,
    lift_camera_pose,
    pixel_to_ray,
    wrist_camera_pose,
)

Q = np.array([15.65, 107.87, -21.8, -91.34, -0.97, 4.57, -21.19], dtype=float)
LIFT_UV = (259.0, 319.8)
LIFT_BOX = (242, 297, 276, 351)
BAD_WRIST = (286.5, 254.6)


def project_wrist(p_base: np.ndarray, T_w: np.ndarray, K: np.ndarray):
    p_cam = np.linalg.inv(T_w) @ np.append(p_base, 1.0)
    if p_cam[2] <= 0.02:
        return None
    u = K[0, 0] * p_cam[0] / p_cam[2] + K[0, 2]
    v = K[1, 1] * p_cam[1] / p_cam[2] + K[1, 2]
    return float(u), float(v), float(p_cam[2])


def main() -> None:
    lift = cv2.imread("/tmp/approach_from_here/lift_raw.jpg")
    wrist = cv2.imread("/tmp/approach_from_here/wrist_raw.jpg")
    x0, y0, x1, y1 = LIFT_BOX
    patch = lift[y0:y1, x0:x1]
    gray_w = cv2.cvtColor(wrist, cv2.COLOR_BGR2GRAY)
    gray_p = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    search_h = int(wrist.shape[0] * 0.62)
    src_w = gray_w[:search_h]
    peaks = []
    for scale in (0.7, 1.0, 1.35, 1.6, 2.0, 2.5, 3.0):
        tw = max(12, int(gray_p.shape[1] * scale))
        th = max(12, int(gray_p.shape[0] * scale))
        if tw >= src_w.shape[1] or th >= src_w.shape[0]:
            continue
        tmpl = cv2.resize(gray_p, (tw, th), interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(src_w, tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_v, _, max_l = cv2.minMaxLoc(res)
        cu = max_l[0] + tw * 0.5
        cv = max_l[1] + th * 0.5
        rel_u = (LIFT_UV[0] - x0) / (x1 - x0)
        rel_v = (LIFT_UV[1] - y0) / (y1 - y0)
        au = max_l[0] + rel_u * tw
        av = max_l[1] + rel_v * th
        peaks.append((float(max_v), scale, (au, av), (cu, cv), (tw, th)))
    R, o, tag = lift_camera_pose()
    print("lift_pose", tag, "origin", np.round(o, 3))
    K_l, d_l = _load_camera(LIFT_K_PATH)
    K_w, _d_w = _load_camera(LEFT_K_PATH)
    T_w, _, _ = wrist_camera_pose(Q)
    ray = R @ pixel_to_ray(K_l, d_l, LIFT_UV)
    line = []
    for t in np.linspace(0.12, 0.9, 40):
        uvz = project_wrist(o + t * ray, T_w, K_w)
        if uvz is not None:
            line.append(uvz)
    print("epipolar samples", len(line), "first", None if not line else np.round(line[0][:2], 1), "last", None if not line else np.round(line[-1][:2], 1))
    near = [p for p in line if 150 < p[0] < 450 and 120 < p[1] < 400]
    print("epipolar near switch", [np.round(p[:2], 1).tolist() for p in near[::3]])

    def line_dist(uv) -> float:
        if len(line) < 2:
            return -1.0
        pts = np.array([[p[0], p[1]] for p in line])
        d = np.linalg.norm(pts - np.array(uv)[None, :], axis=1)
        return float(d.min())

    print("bad_wrist dist_px", round(line_dist(BAD_WRIST), 1))
    hsv = cv2.cvtColor(wrist, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (35, 80, 40), (95, 255, 255))
    mask[int(wrist.shape[0] * 0.72) :, :] = 0
    n, _labels, stats, cent = cv2.connectedComponentsWithStats(mask)
    best = None
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 200:
            continue
        if best is None or area > best[0]:
            best = (area, cent[i], stats[i])
    if best:
        area, c, st = best
        green_uv = (float(c[0]), float(c[1]))
        print(
            "green",
            "area",
            area,
            "cent",
            np.round(c, 1),
            "box",
            int(st[0]),
            int(st[1]),
            int(st[0] + st[2]),
            int(st[1] + st[3]),
            "epi",
            round(line_dist(green_uv), 1),
        )

        def ncc_at(uv, tw, th) -> float:
            x = int(round(uv[0] - tw / 2))
            y = int(round(uv[1] - th / 2))
            if x < 0 or y < 0 or x + tw > src_w.shape[1] or y + th > src_w.shape[0]:
                return -1.0
            tmpl = cv2.resize(gray_p, (tw, th), interpolation=cv2.INTER_AREA)
            crop = src_w[y : y + th, x : x + tw]
            a = tmpl.astype(np.float32)
            b = crop.astype(np.float32)
            a -= a.mean()
            b -= b.mean()
            denom = float(np.linalg.norm(a) * np.linalg.norm(b))
            if denom < 1e-6:
                return -1.0
            return float(np.dot(a.ravel(), b.ravel()) / denom)

        gw, gh = int(st[2]), int(st[3])
        print("ncc green native", round(ncc_at(green_uv, gw, gh), 3), "size", gw, gh)
        print("ncc green liftbox", round(ncc_at(green_uv, gray_p.shape[1], gray_p.shape[0]), 3))
        print("ncc false 0.7", round(ncc_at((284.5, 260.5), 23, 37), 3))
        print("ncc epi~257,221", round(ncc_at((256.6, 220.8), gray_p.shape[1], gray_p.shape[0]), 3))
        cu, cv = int(round(LIFT_UV[0])), int(round(LIFT_UV[1]))
        for half in (12, 18, 24, 36):
            xa, ya = max(0, cu - half), max(0, cv - half)
            xb, yb = min(lift.shape[1], cu + half), min(lift.shape[0], cv + half)
            tight = cv2.cvtColor(lift[ya:yb, xa:xb], cv2.COLOR_BGR2GRAY)
            best_s, best_uv = -1.0, None
            for scale in (1.0, 1.4, 1.8, 2.2, 2.8):
                tw = max(12, int(tight.shape[1] * scale))
                th = max(12, int(tight.shape[0] * scale))
                if tw >= src_w.shape[1] or th >= src_w.shape[0]:
                    continue
                tmpl = cv2.resize(tight, (tw, th), interpolation=cv2.INTER_AREA)
                res = cv2.matchTemplate(src_w, tmpl, cv2.TM_CCOEFF_NORMED)
                _, max_v, _, max_l = cv2.minMaxLoc(res)
                if max_v > best_s:
                    best_s = float(max_v)
                    best_uv = (max_l[0] + tw * 0.5, max_l[1] + th * 0.5, scale)
            print("tight", half, "best", round(best_s, 3), "uv", None if best_uv is None else np.round(best_uv[:2], 1), "scale", None if best_uv is None else best_uv[2], "epi", None if best_uv is None else round(line_dist(best_uv[:2]), 1))
        gray_l = cv2.cvtColor(lift, cv2.COLOR_BGR2GRAY)
        orb = cv2.ORB_create(nfeatures=2000)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        for ctx in (80, 120, 160, 220):
            xa, ya = max(0, cu - ctx), max(0, cv - ctx)
            xb, yb = min(lift.shape[1], cu + ctx), min(lift.shape[0], cv + ctx)
            patch = gray_l[ya:yb, xa:xb]
            kp1, des1 = orb.detectAndCompute(patch, None)
            kp2, des2 = orb.detectAndCompute(src_w, None)
            if des1 is None or des2 is None:
                print("orb", ctx, "no des")
                continue
            pairs = bf.knnMatch(des1, des2, k=2)
            good = []
            for pair in pairs:
                if len(pair) < 2:
                    continue
                m, n = pair
                if m.distance < 0.75 * n.distance:
                    good.append(m)
            if len(good) < 8:
                print("orb", ctx, "few", len(good))
                continue
            src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
            if H is None or mask is None:
                print("orb", ctx, "no H", len(good))
                continue
            inl = int(mask.ravel().sum())
            pt = H @ np.array([cu - xa, cv - ya, 1.0], dtype=float)
            wu, wv = float(pt[0] / pt[2]), float(pt[1] / pt[2])
            print(
                "orb",
                ctx,
                "inliers",
                inl,
                "/",
                len(good),
                "uv",
                round(wu, 1),
                round(wv, 1),
                "to_green",
                round(float(np.hypot(wu - green_uv[0], wv - green_uv[1])), 1),
            )
    for score, scale, aim, center, wh in sorted(peaks, reverse=True):
        print(
            f"scale {scale:.2f} score {score:.3f} aim {np.round(aim,1)} "
            f"center {np.round(center,1)} wh {wh} epi {line_dist(aim):.1f}px"
        )


if __name__ == "__main__":
    main()
