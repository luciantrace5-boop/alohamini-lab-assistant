#!/usr/bin/env python3
"""升降台相机外参标定（相对左臂 ID1 / base）。

原理
====
升降相机相对 base 固定（高度变化只加 Z 平移）。左臂锁死后，腕相机相对
升降相机也是一段**固定**的立体外参。棋盘在两路同时可见时：

    p_lift = R @ p_wrist + t          # OpenCV stereoCalibrate 约定
    T_base_lift = T_base_wrist @ inv(T_lift_wrist)

其中 T_base_wrist = FK(q) @ T_cam2ee（手眼）。棋盘位姿在相对外参里消掉，
因此应**平移棋盘**（或小倾角），不要指望靠「多倾角平均」消误差。

角点顺序
========
OpenCV 可能把同一块板的角点折线反向。每相机 2 种序 → 每帧 4 假设。
这是**离散**自由度；它只能造成 2/4 个离散簇，**不能**造成「每个倾角
一团不同散布」。若最佳序下 spread 仍随倾角连续变大，原因在别处：

  1. 两路不是同时曝光（手持板在两次 grab 之间动了）← 旧脚本串行 capture_jpeg
  2. 内参/畸变在大倾角下 PnP 漂（尤其 fx≠fy、高畸变）
  3. 格长 SQUARE_M 与实物不符（主要拉坏尺度；与倾角耦合时也会散）
  4. 手眼/FK 在锁臂时只造成**常值偏差**， alone 不会造成多帧散布

本脚本做法
==========
  - 双路 VideoCapture + grab/retrieve 近同步
  - 用立体重投影误差选角点序（不再用「平移凑一团」当主判据）
  - 主求解：cv2.stereoCalibrate(CALIB_FIX_INTRINSIC) 联合多帧
  - 副诊断：逐帧 PnP 合成 T_base_lift 的平移散布 + 升降重投影 RMSE
  - 可选试升降图像竖直翻转（与 model 口述/缓冲不一致时）

用法
====
  python calib/calibrate_lift_dual_camera.py intrinsics --out ~/lift_intrinsics_new.npz
  python calib/calibrate_lift_dual_camera.py base --samples 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

COLS, ROWS, SQUARE_M = 9, 6, 0.018  # 实物卷尺实测；纸面印的 25mm 勿信
LEFT_K_PATH = Path.home() / ".cache/lerobot/camera_intrinsics.npz"
LIFT_K_PATH = Path.home() / ".cache/lerobot/lift_camera_intrinsics.npz"
HANDEYE_PATH = Path.home() / ".cache/lerobot/hand_eye_calibration.npz"
OUTPUT_PATH = Path.home() / ".config/alohamini/lift_camera_base_calibration.json"
_CB_FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE

LEAD_MM_PER_REV = 84.0
DIR_SIGN = -1
TICKS_PER_REV = 4096
# 逐帧 PnP spread 只作诊断（弯纸/倾角会到 100mm+）；主门槛是 stereo_rms。
DEFAULT_MAX_SPREAD_MM = 200.0
DEFAULT_MAX_STEREO_RMS_PX = 5.0
DEFAULT_MAX_MODEL_DELTA_MM = 200.0
# 口述安装位姿，仅用于角点序消歧（不是最终外参）
MODEL_T_BASE_LIFT_M = np.array([0.030, -0.165, -0.100], dtype=float)
ORDER_VARIANTS = (
    ("as_is", "as_is"),
    ("as_is", "reversed"),
    ("reversed", "as_is"),
    ("reversed", "reversed"),
)


def board_points() -> np.ndarray:
    p = np.zeros((COLS * ROWS, 3), np.float32)
    p[:, :2] = np.mgrid[0:COLS, 0:ROWS].T.reshape(-1, 2) * SQUARE_M
    return p


def load_intrinsics(path: Path):
    if not path.exists():
        raise RuntimeError(f"缺少内参文件：{path}")
    d = np.load(path)
    return np.asarray(d["K"], float), np.asarray(d["dist"], float).reshape(-1)


def _subpix(gray: np.ndarray, c: np.ndarray) -> np.ndarray:
    return cv2.cornerSubPix(
        gray,
        c,
        (11, 11),
        (-1, -1),
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001),
    )


def detect_corners(img: np.ndarray):
    """检测内角点。棋盘占画面较小时，640×480 上 classic 会失败，需放大再检。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pattern = (COLS, ROWS)

    ok, c = cv2.findChessboardCorners(gray, pattern, _CB_FLAGS)
    if ok:
        return _subpix(gray, c)

    if hasattr(cv2, "findChessboardCornersSB"):
        ok, c = cv2.findChessboardCornersSB(gray, pattern)
        if ok:
            return _subpix(gray, np.asarray(c, np.float32))

    # 板远/小：2× 放大后再检，坐标折回原图
    for scale in (2.0, 3.0):
        big = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        ok, c = cv2.findChessboardCorners(big, pattern, _CB_FLAGS)
        if not ok and hasattr(cv2, "findChessboardCornersSB"):
            ok, c = cv2.findChessboardCornersSB(big, pattern)
        if not ok:
            continue
        c = np.asarray(c, np.float32) / scale
        return _subpix(gray, c)

    # 行列对调误配时给诊断（不作为成功返回）
    ok_swap, _ = cv2.findChessboardCorners(gray, (ROWS, COLS), _CB_FLAGS)
    if not ok_swap:
        big = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        ok_swap, _ = cv2.findChessboardCorners(big, (ROWS, COLS), _CB_FLAGS)
    if ok_swap:
        print(
            f"提示：在 {ROWS}x{COLS}（行列对调）上能检出，当前配置是 {COLS}x{ROWS}。"
            "请确认内角点定义或加 --cols/--rows。"
        )
    return None


def pnp(c, K, dist) -> np.ndarray:
    ok, r, t = cv2.solvePnP(board_points(), c, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise RuntimeError("solvePnP 失败")
    R, _ = cv2.Rodrigues(r)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t.ravel()
    return T


def _draw_corners(img: np.ndarray, c: np.ndarray, title: str) -> np.ndarray:
    out = img.copy()
    c = np.asarray(c).reshape(-1, 2)
    cv2.drawChessboardCorners(out, (COLS, ROWS), c.reshape(-1, 1, 2).astype(np.float32), True)
    if len(c) >= 2:
        p0 = tuple(np.round(c[0]).astype(int))
        p1 = tuple(np.round(c[-1]).astype(int))
        cv2.circle(out, p0, 8, (0, 0, 255), 2)
        cv2.circle(out, p1, 8, (255, 0, 0), 2)
        cv2.putText(out, "0", (p0[0] + 6, p0[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(out, "N", (p1[0] + 6, p1[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    cv2.putText(out, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return out


def order_variants(c: np.ndarray) -> list[tuple[str, np.ndarray]]:
    c = np.asarray(c, np.float32)
    return [("as_is", c), ("reversed", c[::-1])]


def se3_from_Rt(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, float).ravel()
    return T


def chordal_mean_R(Rs: list[np.ndarray]) -> np.ndarray:
    Rsum = sum(Rs)
    u, _, vt = np.linalg.svd(Rsum)
    R = u @ vt
    if np.linalg.det(R) < 0:
        u[:, -1] *= -1
        R = u @ vt
    return R


class DualCapture:
    """近同步双路采集：先两侧 grab，再 retrieve，避免串行 JPEG 暖机间隔。"""

    def __init__(self, left_dev: str, lift_dev: str, width: int, height: int):
        self.left = cv2.VideoCapture(left_dev, cv2.CAP_V4L2)
        self.lift = cv2.VideoCapture(lift_dev, cv2.CAP_V4L2)
        for cap, name in ((self.left, left_dev), (self.lift, lift_dev)):
            if not cap.isOpened():
                self.close()
                raise RuntimeError(f"无法打开 {name}")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        # 暖机
        for _ in range(6):
            self.left.read()
            self.lift.read()

    def grab(self) -> tuple[np.ndarray, np.ndarray]:
        if not (self.left.grab() and self.lift.grab()):
            raise RuntimeError("grab 失败")
        ok1, left = self.left.retrieve()
        ok2, lift = self.lift.retrieve()
        if not ok1 or not ok2 or left is None or lift is None:
            raise RuntimeError("retrieve 失败")
        return left, lift

    def close(self) -> None:
        for cap in (self.left, self.lift):
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass


def lift_tick(port: str) -> int:
    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus

    bus = FeetechMotorsBus(
        port=port, motors={"lift_axis": Motor(11, "sts3215", MotorNormMode.DEGREES)}
    )
    try:
        bus.connect()
        return int(bus.read("Present_Position", "lift_axis", normalize=False))
    finally:
        bus.disconnect(disable_torque=False)


def left_arm_snapshot(port: str) -> tuple[list[float], list[int], np.ndarray]:
    from teach_left_arm_safe_limits import connect_read_only, read_pose
    from lerobot.cerebellum.robot_model import AlohaMiniRobotModel

    if not HANDEYE_PATH.exists():
        raise RuntimeError(f"缺少左臂手眼外参：{HANDEYE_PATH}")
    bus = None
    try:
        bus, _ = connect_read_only(port)
        degrees, torques = read_pose(bus)
        T_base_ee = AlohaMiniRobotModel().forward_kinematics(
            np.radians(np.asarray(degrees, float))
        )
        T_base_cam = T_base_ee @ np.asarray(np.load(HANDEYE_PATH)["T_cam2ee"], float)
        return [float(x) for x in degrees], [int(x) for x in torques], T_base_cam
    finally:
        if bus is not None:
            bus.disconnect(disable_torque=False)


def lock_left_arm_at_user_pose(port: str) -> list[float]:
    from test_analytic_ibvs import LeftArmInterface
    from lift_camera_to_left_view import prepare_hold_pose

    print("=== 锁定左臂 ===")
    print("请把左臂挪到标定用的固定姿态（腕相机能看到桌面/棋盘区域即可）。")
    print("请确认：升降高度已固定；线缆不会被扯到。")
    print("若有 lekiwi_host / 其它占串口程序，请先停掉。")
    input("扶住手臂摆好后按回车（先不要松手），程序将开启扭矩： ")

    arm = LeftArmInterface(port)
    arm.connect()
    try:
        measured = arm.get_joint_positions().astype(float)
        print(f"扶手时读角(°): {[round(float(x), 1) for x in measured]}")
        q, notes = prepare_hold_pose(measured, arm.joint_limits)
        if notes:
            print("当前姿态略超限位，先收到行程内再锁定: " + "; ".join(notes))
        arm.lock_current_pose(q)
        print("扭矩已开。请慢慢松手，等手臂只靠舵机站住、不再下垂。")
        input("确认已稳住、不再掉落后按回车，再读取最终关节角： ")

        settled = arm.get_joint_positions().astype(float)
        q2, notes2 = prepare_hold_pose(settled, arm.joint_limits)
        if notes2:
            print("松手后姿态略超限位，收到行程内: " + "; ".join(notes2))
        peak = float(np.max(np.abs(q2 - q)))
        print(
            f"松手稳住后读角(°): {[round(float(x), 1) for x in settled]}；"
            f"相对扶手时偏移峰值 {peak:.1f}°"
        )
        if peak > 0.3:
            print("以松手后稳住的姿态重新写入 Goal（避免 Goal 仍停在扶手角）。")
            arm.lock_current_pose(q2)
            time.sleep(0.35)
            settled = arm.get_joint_positions().astype(float)
            q2, _ = prepare_hold_pose(settled, arm.joint_limits)

        arm.bus.disconnect(disable_torque=False)
        arm.bus = None
        arm._connected = False
        arm.torque_locked = False
        degrees = [float(x) for x in settled]
    except BaseException:
        try:
            arm.disconnect()
        except Exception:
            pass
        raise

    _, torques, _ = left_arm_snapshot(port)
    print(f"锁定后扭矩 ID1~7: {torques}")
    if not all(int(t) == 1 for t in torques):
        raise RuntimeError(f"锁定后扭矩未全部开启：{torques}")
    print("左臂已锁定。标定过程中请勿扳动手臂；结束后会再问你是否松开。")
    return degrees


def maybe_release_left_arm(port: str) -> None:
    ans = input("标定结束。是否松开左臂扭矩？先扶住大臂，再输入 RELEASE 确认（其它键跳过）： ").strip()
    if ans != "RELEASE":
        print("保持扭矩开启。需要松开时请扶住手臂后再处理。")
        return
    from test_analytic_ibvs import LeftArmInterface

    arm = LeftArmInterface(port)
    arm.connect()
    try:
        arm.release_torque()
    finally:
        if arm.bus is not None:
            arm.bus.disconnect(disable_torque=False)
            arm.bus = None
            arm._connected = False
    print("已发送松开命令。")


def _apply_order(c: np.ndarray, lab: str) -> np.ndarray:
    c = np.asarray(c, np.float32)
    return c if lab == "as_is" else c[::-1]


def per_frame_T_base_lift(
    cl, cg, K_left, d_left, K_lift, d_lift, T_base_wrist: np.ndarray
) -> np.ndarray:
    return T_base_wrist @ pnp(cl, K_left, d_left) @ np.linalg.inv(pnp(cg, K_lift, d_lift))


def stereo_rms_for_orders(
    samples: list[dict],
    order_labels: list[tuple[str, str]],
    K_left,
    d_left,
    K_lift,
    d_lift,
    image_size: tuple[int, int],
) -> tuple[float, np.ndarray, np.ndarray]:
    """用给定每帧角点序跑 stereoCalibrate，返回 (rms_px, R, t)."""
    obj = [board_points()] * len(samples)
    img_l, img_g = [], []
    for s, (l_lab, g_lab) in zip(samples, order_labels):
        img_l.append(_apply_order(s["cl"], l_lab))
        img_g.append(_apply_order(s["cg"], g_lab))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-7)
    rms, _, _, _, _, R, t, _, _ = cv2.stereoCalibrate(
        obj,
        img_l,
        img_g,
        K_left.copy(),
        d_left.copy(),
        K_lift.copy(),
        d_lift.copy(),
        image_size,
        flags=cv2.CALIB_FIX_INTRINSIC,
        criteria=criteria,
    )
    return float(rms), np.asarray(R, float), np.asarray(t, float).reshape(3)


def _pnp_reproj_px(T_cam_board: np.ndarray, corners: np.ndarray, K, dist) -> float:
    rvec, _ = cv2.Rodrigues(T_cam_board[:3, :3])
    proj, _ = cv2.projectPoints(
        board_points(), rvec, T_cam_board[:3, 3].astype(np.float64), K, dist
    )
    e = proj.reshape(-1, 2) - np.asarray(corners, float).reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum(e * e, axis=1))))


def pick_orders_and_stereo(
    samples: list[dict],
    K_left,
    d_left,
    K_lift,
    d_lift,
    image_size: tuple[int, int],
    T_wrist_mean: np.ndarray,
) -> dict:
    """角点序消歧。

    旧版「逐帧贪心最小化 stereo RMS」会在错误相对序上卡住（本次 rms≈29px、
    各帧 L/G 序乱跳）。正确做法：

    1) 全局同一相对序（4 种）整表 stereoCalibrate——两相机对 objectPoints 的
       对应关系应在所有帧一致（或整帧一起反）；
    2) 逐帧选距口述安装位姿最近的序，再 stereo 精炼；
    取 stereo_rms 更小且平移不太离谱的那个。
    """
    candidates: list[dict] = []

    # --- A: 全局恒定序 ---
    for variant in ORDER_VARIANTS:
        orders = [variant] * len(samples)
        try:
            rms, R, t = stereo_rms_for_orders(
                samples, orders, K_left, d_left, K_lift, d_lift, image_size
            )
        except cv2.error:
            continue
        T_lift_wrist = se3_from_Rt(R, t)
        T_bl = T_wrist_mean @ np.linalg.inv(T_lift_wrist)
        dist_model = float(np.linalg.norm(T_bl[:3, 3] - MODEL_T_BASE_LIFT_M))
        candidates.append(
            {
                "name": f"global:{variant[0]}|{variant[1]}",
                "rms": rms,
                "R": R,
                "t": t,
                "orders": orders,
                "dist_model_m": dist_model,
                "T_base_lift": T_bl,
            }
        )
        print(
            f"  序试探 global L={variant[0]} G={variant[1]}: "
            f"stereo_rms={rms:.3f}px  t_bl_mm={(T_bl[:3,3]*1000).round(1).tolist()}  "
            f"|Δmodel|={dist_model*1000:.0f}mm"
        )

    # --- B: 逐帧贴近 model ---
    per_orders: list[tuple[str, str]] = []
    per_dists = []
    for s in samples:
        best_v, best_d = None, 1e9
        for variant in ORDER_VARIANTS:
            cl = _apply_order(s["cl"], variant[0])
            cg = _apply_order(s["cg"], variant[1])
            T_i = per_frame_T_base_lift(
                cl, cg, K_left, d_left, K_lift, d_lift, s["T_base_wrist"]
            )
            d = float(np.linalg.norm(T_i[:3, 3] - MODEL_T_BASE_LIFT_M))
            if d < best_d:
                best_d, best_v = d, variant
        assert best_v is not None
        per_orders.append(best_v)
        per_dists.append(best_d)
    try:
        rms, R, t = stereo_rms_for_orders(
            samples, per_orders, K_left, d_left, K_lift, d_lift, image_size
        )
        T_lift_wrist = se3_from_Rt(R, t)
        T_bl = T_wrist_mean @ np.linalg.inv(T_lift_wrist)
        dist_model = float(np.linalg.norm(T_bl[:3, 3] - MODEL_T_BASE_LIFT_M))
        candidates.append(
            {
                "name": "per_frame_near_model",
                "rms": rms,
                "R": R,
                "t": t,
                "orders": per_orders,
                "dist_model_m": dist_model,
                "T_base_lift": T_bl,
            }
        )
        print(
            f"  序试探 per_frame_near_model: stereo_rms={rms:.3f}px  "
            f"t_bl_mm={(T_bl[:3,3]*1000).round(1).tolist()}  "
            f"|Δmodel|={dist_model*1000:.0f}mm  "
            f"per_frame_|Δmodel|_mm={[round(d*1000) for d in per_dists]}"
        )
    except cv2.error as e:
        print(f"  序试探 per_frame_near_model: FAIL {e}")

    if not candidates:
        raise RuntimeError("stereoCalibrate 失败：请检查角点/内参/棋盘是否同可见")

    # 优先：rms 小且距 model < 250mm；否则退回最小 rms
    near = [c for c in candidates if c["dist_model_m"] < 0.25]
    pool = near if near else candidates
    best = min(pool, key=lambda c: (c["rms"], c["dist_model_m"]))
    print(f"  => 采用 {best['name']}  (rms={best['rms']:.3f}px)")
    return best


def diagnose_intrinsics(K_left, K_lift) -> list[str]:
    notes = []
    fl = float(K_left[0, 0] / max(K_left[1, 1], 1e-9))
    fg = float(K_lift[0, 0] / max(K_lift[1, 1], 1e-9))
    if abs(fl - 1.0) > 0.05:
        notes.append(f"腕相机 fx/fy={fl:.3f}，倾角 PnP 易漂")
    if abs(fg - 1.0) > 0.05:
        notes.append(f"升降相机 fx/fy={fg:.3f}，倾角 PnP 易漂")
    return notes


def run_intrinsics(a):
    global SQUARE_M, COLS, ROWS
    COLS, ROWS = int(a.cols), int(a.rows)
    if a.square_mm is not None:
        SQUARE_M = float(a.square_mm) / 1000.0
    obj, img = [], []
    print(f"升降台相机内参：棋盘格 {COLS}x{ROWS} 内部角点，格长 {SQUARE_M*1000:.1f} mm。")
    print("手持棋盘格，使其覆盖画面不同位置、距离和倾角；不要只在画面中央正对相机。")
    while len(obj) < a.samples:
        input(f"[{len(obj)}/{a.samples}] 摆好后按回车抓取，输入 Ctrl+C 可取消： ")
        from vision_scene_analyzer import capture_jpeg

        b = capture_jpeg(a.lift_device, a.width, a.height)
        im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            print("解码失败")
            continue
        c = detect_corners(im)
        if c is None:
            print("未检测到完整棋盘格，请调整后重试。")
            continue
        obj.append(board_points())
        img.append(c)
        print("已采集。")
    ok, K, dist, rv, tv = cv2.calibrateCamera(obj, img, (a.width, a.height), None, None)
    if not ok:
        raise RuntimeError("OpenCV 内参标定失败")
    err = np.mean(
        [
            cv2.norm(
                img[i],
                cv2.projectPoints(obj[i], rv[i], tv[i], K, dist)[0],
                cv2.NORM_L2,
            )
            / len(img[i])
            for i in range(len(obj))
        ]
    )
    out = Path(a.out).expanduser() if getattr(a, "out", None) else LIFT_K_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.resolve() == LIFT_K_PATH.resolve():
        print(f"将覆盖正在使用的内参：{LIFT_K_PATH}")
    else:
        print(f"只写入 {out}，不覆盖 {LIFT_K_PATH}")
    np.savez(
        out,
        K=K,
        dist=dist,
        width=a.width,
        height=a.height,
        square_size_m=SQUARE_M,
        num_images=len(obj),
        mean_reprojection_error=float(err),
    )
    report = {
        "saved": str(out),
        "live_file_unchanged": str(LIFT_K_PATH),
        "overwrote_live": out.resolve() == LIFT_K_PATH.resolve(),
        "mean_reprojection_error_px": float(err),
        "fx_fy_cx_cy": [float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])],
        "dist": np.asarray(dist, float).reshape(-1).tolist(),
    }
    if LIFT_K_PATH.is_file() and out.resolve() != LIFT_K_PATH.resolve():
        old = np.load(LIFT_K_PATH)
        old_k = np.asarray(old["K"], float)
        report["previous_fx_fy_cx_cy"] = [
            float(old_k[0, 0]),
            float(old_k[1, 1]),
            float(old_k[0, 2]),
            float(old_k[1, 2]),
        ]
        if "mean_reprojection_error" in old.files:
            report["previous_mean_reprojection_error_px"] = float(old["mean_reprojection_error"])
    print(json.dumps(report, ensure_ascii=False, indent=2))


def _prepare_lift_image(img: np.ndarray, flip_v: bool) -> np.ndarray:
    return cv2.flip(img, 0) if flip_v else img


def run_base(a):
    global SQUARE_M, COLS, ROWS
    COLS, ROWS = int(a.cols), int(a.rows)
    if a.square_mm is not None:
        SQUARE_M = float(a.square_mm) / 1000.0

    lift_k_path = Path(a.lift_k).expanduser() if getattr(a, "lift_k", None) else LIFT_K_PATH
    out_path = Path(a.out).expanduser() if getattr(a, "out", None) else OUTPUT_PATH
    K_left, d_left = load_intrinsics(LEFT_K_PATH)
    K_lift, d_lift = load_intrinsics(lift_k_path)
    for note in diagnose_intrinsics(K_left, K_lift):
        print(f"注意：{note}")
    hand = np.asarray(np.load(HANDEYE_PATH)["T_cam2ee"], float)
    t_mm = (hand[:3, 3] * 1000).round(1).tolist()
    print(f"腕手眼平移 mm（文件内旋转原样使用）: {t_mm}  来自 {HANDEYE_PATH}")
    print(f"升降内参: {lift_k_path}")
    if out_path.resolve() == OUTPUT_PATH.resolve():
        print(f"将写入正在使用的升降外参：{OUTPUT_PATH}")
    else:
        print(f"测试结果只写入 {out_path}，不覆盖 {OUTPUT_PATH}")

    degrees = lock_left_arm_at_user_pose(a.left_port)
    if a.no_lift_tick:
        tick0 = None
        print("不读升降 tick。相机与机械臂一起升降，本次只标当前高度下的相对位置。标定中不要动升降。")
    else:
        tick0 = lift_tick(a.right_port)
        print(f"升降台原始 tick: {tick0}（整段标定不要动升降）")
    print(
        f"棋盘：内角点 {COLS}x{ROWS}，格长 {SQUARE_M*1000:.1f} mm（卷尺实测；纸面印 25mm 勿信）。"
    )
    print("硬性要求：棋盘必须贴在硬板/桌面上保持平整——手持弯曲的纸会让 PnP/立体直接炸。")
    print("采集时只平移 + 小倾角；两路都要看见完整棋盘；按回车瞬间不要晃。")
    input("确认升降高度固定、棋盘已贴平后按回车开始采集： ")

    dbg_dir = Path("/tmp/lift_calib_dbg")
    dbg_dir.mkdir(parents=True, exist_ok=True)
    print(f"调试图写入 {dbg_dir}")

    caps = DualCapture(a.left_device, a.lift_device, a.width, a.height)
    samples: list[dict] = []
    try:
        while len(samples) < a.samples:
            input(f"[{len(samples)}/{a.samples}] 两路均完整可见且板静止后按回车： ")
            left, lift_raw = caps.grab()
            # 先不翻转检测；翻转在联合求解阶段整组试
            cl = detect_corners(left)
            cg = detect_corners(lift_raw)
            if cl is None or cg is None:
                which = "左臂相机" if cl is None else "升降台相机"
                miss = left if cl is None else lift_raw
                fail_path = dbg_dir / f"fail_{len(samples)}_{which}.jpg"
                cv2.imwrite(str(fail_path), miss)
                print(
                    f"{which} 未检测到完整棋盘格 {COLS}x{ROWS}。已存 {fail_path}\n"
                    f"  请让整板进入画面、占画面约 ≥1/4；纸面标注格长请用 "
                    f"--square-mm（当前 {SQUARE_M*1000:.1f}mm）。"
                )
                continue

            degrees_i, torques_i, T_base_wrist = left_arm_snapshot(a.left_port)
            if not all(int(t) == 1 for t in torques_i):
                print(f"警告：扭矩读回不完整 {torques_i}，本次作废。")
                continue
            peak = max(
                abs(degrees_i[j] - degrees[j]) for j in range(min(len(degrees), len(degrees_i)))
            )
            if peak > 2.0:
                print(f"左臂相对锁定姿态已动约 {peak:.1f}°，本次作废。")
                continue
            if tick0 is not None:
                tick_i = lift_tick(a.right_port)
                wrap = abs((tick_i - tick0 + TICKS_PER_REV // 2) % TICKS_PER_REV - TICKS_PER_REV // 2)
                if wrap > 15:
                    print(f"升降 tick 从 {tick0} 变到 {tick_i}，本次作废。")
                    continue

            idx = len(samples)
            # 原图必须留着（涂色调试图不能再拿去检测）
            cv2.imwrite(str(dbg_dir / f"cap{idx:02d}_wrist_raw.jpg"), left)
            cv2.imwrite(str(dbg_dir / f"cap{idx:02d}_lift_raw.jpg"), lift_raw)
            cv2.imwrite(str(dbg_dir / f"cap{idx:02d}_wrist.jpg"), _draw_corners(left, cl, "wrist"))
            cv2.imwrite(str(dbg_dir / f"cap{idx:02d}_lift.jpg"), _draw_corners(lift_raw, cg, "lift"))
            # 单帧 PnP 重投影：纸面弯曲时会很大
            el = _pnp_reproj_px(pnp(cl, K_left, d_left), cl, K_left, d_left)
            eg = _pnp_reproj_px(pnp(cg, K_lift, d_lift), cg, K_lift, d_lift)
            if el > 2.5 or eg > 2.5:
                print(
                    f"警告：本帧 PnP 重投影偏大 wrist={el:.2f}px lift={eg:.2f}px——"
                    "棋盘可能不平整或过斜，建议作废重摆（仍先收下，最终看 stereo_rms）。"
                )
            samples.append(
                {
                    "cl": np.asarray(cl, np.float32),
                    "cg": np.asarray(cg, np.float32),
                    "T_base_wrist": T_base_wrist.copy(),
                    "left_img": left,
                    "lift_img": lift_raw,
                    "pnp_reproj_px": (el, eg),
                }
            )
            print(
                f"已采集 {len(samples)}/{a.samples}（近同步）；"
                f"PnP reproj wrist={el:.2f}px lift={eg:.2f}px"
            )
    finally:
        caps.close()

    # 腕位姿取各帧平均（锁臂时应几乎相同）
    T_wrist_mean = np.eye(4)
    T_wrist_mean[:3, :3] = chordal_mean_R([s["T_base_wrist"][:3, :3] for s in samples])
    T_wrist_mean[:3, 3] = np.mean([s["T_base_wrist"][:3, 3] for s in samples], axis=0)

    image_size = (a.width, a.height)
    # 默认同时试翻转：口述约定与 video2 缓冲曾不一致
    flip_candidates = [False, True] if a.try_lift_flip else [False]
    solved = None
    print("=== 角点序 / 翻转 试探 ===")
    for flip_v in flip_candidates:
        trial_samples = []
        ok = True
        for s in samples:
            lift_img = _prepare_lift_image(s["lift_img"], flip_v)
            cg = detect_corners(lift_img) if flip_v else s["cg"]
            if cg is None:
                ok = False
                break
            trial_samples.append({**s, "cg": np.asarray(cg, np.float32), "lift_flip_v": flip_v})
        if not ok:
            print(f"lift_flip_v={flip_v}: 重检测失败，跳过")
            continue
        print(f"lift_flip_v={flip_v}:")
        try:
            stereo = pick_orders_and_stereo(
                trial_samples,
                K_left,
                d_left,
                K_lift,
                d_lift,
                image_size,
                T_wrist_mean,
            )
        except RuntimeError as e:
            print(f"  FAIL {e}")
            continue
        stereo["lift_flip_v"] = flip_v
        stereo["samples"] = trial_samples
        # 综合：rms 为主，距 model 为辅
        stereo["_rank"] = (stereo["rms"], stereo.get("dist_model_m", 9e9))
        if solved is None or stereo["_rank"] < solved["_rank"]:
            solved = stereo

    if solved is None:
        raise RuntimeError("全部 stereo 求解失败")

    R, t = solved["R"], solved["t"]
    T_lift_wrist = se3_from_Rt(R, t)
    # pick_orders 已算过 T_base_lift；与腕均值合成保持一致
    T_base_lift = np.asarray(solved.get("T_base_lift"), float)
    if T_base_lift.shape != (4, 4):
        T_base_lift = T_wrist_mean @ np.linalg.inv(T_lift_wrist)
    print(
        f"=== 最终采用 lift_flip_v={solved['lift_flip_v']} name={solved.get('name')} "
        f"rms={solved['rms']:.3f}px ==="
    )

    # 逐帧 PnP 合成诊断（用已选角点序）
    per_t = []
    per_reproj = []
    sample_meta = []
    for s, (l_lab, g_lab) in zip(solved["samples"], solved["orders"]):
        cl = s["cl"] if l_lab == "as_is" else s["cl"][::-1]
        cg = s["cg"] if g_lab == "as_is" else s["cg"][::-1]
        T_i = per_frame_T_base_lift(cl, cg, K_left, d_left, K_lift, d_lift, s["T_base_wrist"])
        per_t.append(T_i[:3, 3].copy())

        # 腕 PnP → base 角点 → 用联合 T_base_lift 投到升降，量像素误差
        T_wb = pnp(cl, K_left, d_left)
        X_base = (s["T_base_wrist"] @ T_wb @ np.hstack([board_points(), np.ones((COLS * ROWS, 1))]).T).T[
            :, :3
        ]
        X_lift = (np.linalg.inv(T_base_lift) @ np.hstack([X_base, np.ones((len(X_base), 1))]).T).T[:, :3]
        rvec, _ = cv2.Rodrigues(np.eye(3))
        tvec = np.zeros(3)
        # projectPoints 要的是「点在相机系」时 rvec=0,tvec=0
        proj, _ = cv2.projectPoints(X_lift.astype(np.float32), rvec, tvec, K_lift, d_lift)
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - cg.reshape(-1, 2)) ** 2, axis=1))))
        per_reproj.append(err)
        sample_meta.append(
            {
                "corner_order": f"L:{l_lab}|G:{g_lab}",
                "t_base_lift_m": T_i[:3, 3].tolist(),
                "lift_reproj_rmse_px": err,
            }
        )

    per_t = np.asarray(per_t)
    spread_mm = float(np.max(np.linalg.norm(per_t - per_t.mean(0), axis=1)) * 1000)
    mean_reproj = float(np.mean(per_reproj))

    tick = None if a.no_lift_tick else lift_tick(a.right_port)
    z_model = {
        "axis_in_base": [0.0, 0.0, 1.0],
        "lead_mm_per_rev": LEAD_MM_PER_REV,
        "dir_sign": DIR_SIGN,
        "ticks_per_rev": TICKS_PER_REV,
        "note": (
            "本次未读升降 tick。相机与机械臂一起升降，平移是当前高度下相对 ID1 的位置。"
            if a.no_lift_tick
            else "运行时 T(h)=Trans(axis*Δz)@T(h_calib)；Δz 由当前 tick 与标定 tick 换算"
        ),
    }
    payload = {
        "schema_version": 5,
        "solver": "stereoCalibrate_FIX_INTRINSIC",
        "checkerboard": {"inner_corners": [COLS, ROWS], "square_size_m": SQUARE_M},
        "samples": len(samples),
        "sample_meta": sample_meta,
        "lift_raw_tick": tick,
        "left_arm_joint_deg": degrees,
        "T_base_lift_camera": T_base_lift.tolist(),
        "T_lift_from_wrist": T_lift_wrist.tolist(),
        "stereo_rms_px": solved["rms"],
        "mean_lift_reproj_rmse_px": mean_reproj,
        "translation_spread_max_mm": spread_mm,
        "lift_image_flip_vertical": bool(solved["lift_flip_v"]),
        "lift_z_model": z_model,
        "warning": (
            "主结果来自 stereoCalibrate；translation_spread 只是逐帧 PnP 诊断。"
            "换高度用 tick 差做 Z 平移，不必重跑 base。"
        ),
    }

    print(
        json.dumps(
            {
                "lift_raw_tick": tick,
                "stereo_rms_px": solved["rms"],
                "mean_lift_reproj_rmse_px": mean_reproj,
                "translation_spread_max_mm": spread_mm,
                "lift_image_flip_vertical": bool(solved["lift_flip_v"]),
                "corner_orders": [m["corner_order"] for m in sample_meta],
                "per_sample_t_mm": [
                    (np.asarray(m["t_base_lift_m"]) * 1000).round(1).tolist() for m in sample_meta
                ],
                "T_base_lift_t_mm": (T_base_lift[:3, 3] * 1000).round(1).tolist(),
                "model_t_mm": [30.0, -165.0, -100.0],
                "max_spread_allowed_mm": a.max_spread_mm,
                "max_stereo_rms_px": a.max_stereo_rms_px,
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    dist_model_mm = float(np.linalg.norm(T_base_lift[:3, 3] - MODEL_T_BASE_LIFT_M) * 1000)
    if spread_mm > a.max_spread_mm:
        print(
            f"注意：逐帧 PnP spread={spread_mm:.1f}mm（诊断项，主结果仍信 stereo）；"
            "棋盘更平/更小倾角可压低。",
            file=sys.stderr,
        )
    reject = []
    if solved["rms"] > a.max_stereo_rms_px:
        reject.append(f"stereo_rms={solved['rms']:.3f}px > {a.max_stereo_rms_px}px")
    if dist_model_mm > a.max_model_delta_mm:
        reject.append(
            f"|T-model|={dist_model_mm:.0f}mm > {a.max_model_delta_mm:.0f}mm（几何离谱）"
        )
    if reject and out_path.resolve() == OUTPUT_PATH.resolve():
        print("拒绝保存：" + "；".join(reject) + "。旧文件未改写。", file=sys.stderr)
        print(
            "请把棋盘贴平、减小倾角后重采；或检查内参。逐帧 spread 不再作为拒绝条件。",
            file=sys.stderr,
        )
        maybe_release_left_arm(a.left_port)
        raise SystemExit(2)
    if reject:
        print("质量门未过：" + "；".join(reject) + f"。仍写入测试文件 {out_path}，正在使用的外参不改。")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict = {"calibrations": []}
    if a.append and out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
    existing.setdefault("calibrations", []).append(payload)
    existing["T_base_lift_camera"] = T_base_lift.tolist()
    existing["lift_raw_tick"] = tick
    existing["left_arm_joint_deg"] = degrees
    existing["lift_z_model"] = z_model
    existing["translation_spread_max_mm"] = spread_mm
    existing["stereo_rms_px"] = solved["rms"]
    existing["model_delta_mm"] = dist_model_mm
    existing["lift_image_flip_vertical"] = bool(solved["lift_flip_v"])
    existing["updated_at"] = time.time()
    existing["accepted"] = not bool(reject)
    payload["model_delta_mm"] = dist_model_mm
    out_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "saved": str(out_path),
                "live_file_unchanged": str(OUTPUT_PATH),
                "overwrote_live": out_path.resolve() == OUTPUT_PATH.resolve(),
                "accepted": not bool(reject),
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    if solved["lift_flip_v"]:
        print(
            "警告：最优解使用了升降图像竖直翻转。运行时测距若未同样翻转，"
            "需要在取流处统一约定（本标定文件已记录 lift_image_flip_vertical=true）。"
        )
    maybe_release_left_arm(a.left_port)


def main():
    p = argparse.ArgumentParser(description="升降台相机双目外参标定（stereoCalibrate）")
    p.add_argument("mode", choices=("intrinsics", "base"))
    p.add_argument("--lift-device", default="/dev/video2")
    p.add_argument("--left-device", default="/dev/video0")
    p.add_argument("--left-port", default="/dev/ttyACM0")
    p.add_argument("--right-port", default="/dev/ttyACM1")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument(
        "--out",
        default=None,
        help="输出路径。内参模式写 npz；base 模式写 json。给出则不覆盖正在使用的标定",
    )
    p.add_argument(
        "--lift-k",
        default=None,
        help="升降相机内参 npz。给出则不改 ~/.cache/lerobot/lift_camera_intrinsics.npz",
    )
    p.add_argument("--cols", type=int, default=COLS, help="内角点列数（宽向）")
    p.add_argument("--rows", type=int, default=ROWS, help="内角点行数（高向）")
    p.add_argument(
        "--square-mm",
        type=float,
        default=None,
        help="方格边长 mm（默认 18，以卷尺实测为准）",
    )
    p.add_argument(
        "--max-spread-mm",
        type=float,
        default=DEFAULT_MAX_SPREAD_MM,
        help="逐帧 PnP spread 仅告警阈值，不再拒绝保存",
    )
    p.add_argument("--max-stereo-rms-px", type=float, default=DEFAULT_MAX_STEREO_RMS_PX)
    p.add_argument(
        "--max-model-delta-mm",
        type=float,
        default=DEFAULT_MAX_MODEL_DELTA_MM,
        help="相对口述安装平移的最大偏离，超过则拒绝",
    )
    p.add_argument(
        "--try-lift-flip",
        action="store_true",
        default=True,
        help="尝试升降图像竖直翻转（默认开）",
    )
    p.add_argument(
        "--no-try-lift-flip",
        action="store_false",
        dest="try_lift_flip",
        help="禁止尝试升降竖直翻转",
    )
    p.add_argument("--append", action="store_true")
    p.add_argument(
        "--no-lift-tick",
        action="store_true",
        help="不读升降电机。相机与机械臂一起升降时，只标当前高度下的相对位置",
    )
    a = p.parse_args()
    if a.mode == "intrinsics":
        run_intrinsics(a)
    else:
        run_base(a)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n已取消。")
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        raise SystemExit(1)
