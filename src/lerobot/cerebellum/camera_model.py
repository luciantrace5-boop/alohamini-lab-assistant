#!/usr/bin/env python3
"""
相机模型与手眼标定

PinholeCamera: 针孔相机模型，负责 3D↔2D 投影转换
HandEyeCalibration: 手眼标定，求解相机坐标系到机械臂基座坐标系的变换矩阵
"""

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class PinholeCamera:
    """针孔相机模型

    Attributes:
        fx, fy: 焦距 (像素)
        cx, cy: 主点/光心 (像素)
        width, height: 图像分辨率
    """
    fx: float = 600.0
    fy: float = 600.0
    cx: float = 320.0
    cy: float = 240.0
    width: int = 640
    height: int = 480

    @property
    def K(self) -> np.ndarray:
        """内参矩阵 (3x3)"""
        return np.array([
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0],
        ])

    def project(self, points_3d: np.ndarray) -> np.ndarray:
        """将3D点投影到像素坐标

        Args:
            points_3d: shape (N, 3) 或 (3,)，相机坐标系下的3D点

        Returns:
            pixels: shape (N, 2) 或 (2,)，像素坐标 (u, v)
        """
        pts = np.atleast_2d(np.asarray(points_3d))
        # 透视投影
        uv = (pts[:, :2] / pts[:, 2:3]) @ np.diag([self.fx, self.fy]) + np.array([self.cx, self.cy])
        return uv.squeeze()

    def backproject(self, uv: np.ndarray, depth: float) -> np.ndarray:
        """从像素坐标反投影到3D射线上的点

        Args:
            uv: shape (2,) 或 (N, 2)，像素坐标
            depth: 深度值 (m)

        Returns:
            points_3d: shape (N, 3)，相机坐标系下的3D点
        """
        uv = np.atleast_2d(np.asarray(uv))
        x = (uv[:, 0] - self.cx) * depth / self.fx
        y = (uv[:, 1] - self.cy) * depth / self.fy
        z = np.full_like(x, depth)
        pts = np.stack([x, y, z], axis=-1)
        return pts.squeeze()

    def get_ray_direction(self, uv: np.ndarray) -> np.ndarray:
        """获取像素坐标对应的相机坐标系下的单位射线方向

        Args:
            uv: shape (2,) 或 (N, 2)，像素坐标

        Returns:
            directions: shape (N, 3)，单位向量
        """
        uv = np.atleast_2d(np.asarray(uv))
        dirs = np.zeros((uv.shape[0], 3))
        dirs[:, 0] = (uv[:, 0] - self.cx) / self.fx
        dirs[:, 1] = (uv[:, 1] - self.cy) / self.fy
        dirs[:, 2] = 1.0
        # 归一化
        dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
        return dirs.squeeze()


class HandEyeCalibration:
    """手眼标定 (Eye-on-Base / Eye-to-Hand)

    求解相机坐标系 {C} 到机械臂基座坐标系 {B} 的变换矩阵 X = T_cam2base

    使用 Tsai-Lenz 或 Daniilidis 方法求解 AX = XB
    其中:
        A = T_base^{i-1} → T_base^i   (机械臂运动)
        B = T_cam^{i-1} → T_cam^i     (相机观测到的标定板运动)
        X = T_cam2base                (待求)

    对于 Eye-on-Base（相机固定在基座旁），A是机械臂末端运动，B是标定板在相机中的运动。
    这里我们采用简化的直接标定法：已知机械臂末端位姿和棋盘格角点像素坐标，优化重投影误差。
    """

    def __init__(self, camera: PinholeCamera):
        self.camera = camera
        self.T_cam2base: np.ndarray | None = None

    def calibrate_from_poses(
        self,
        end_effector_poses: list[np.ndarray],  # list of T_base2ee (4x4)
        image_points: list[np.ndarray],        # list of (N, 2) 像素坐标
        object_points: np.ndarray,             # (N, 3) 棋盘格角点在标定板坐标系下的坐标
    ) -> np.ndarray:
        """基于已知末端位姿和图像点进行手眼标定

        假设标定板固定在机械臂末端（Eye-on-Hand / 眼在手上），
        则 object_points 经过 T_base2ee 和 T_ee2cam 变换后投影到图像。
        这里简化为：相机固定在基座旁（Eye-to-Base），标定板在末端。

        实际上对于 Eye-to-Base，相机不随机械臂动，只需要解一次 T_cam2base。
        方法是：已知棋盘格角点的世界坐标（通过机械臂FK得到），和它们在图像中的像素坐标，
        用 solvePnP 求解 T_base2cam，然后取逆得到 T_cam2base。
        """
        import cv2

        # 收集所有数据点
        all_obj_pts = []
        all_img_pts = []

        for T_base2ee, img_pts in zip(end_effector_poses, image_points):
            # 标定板角点在基座坐标系下的坐标
            # 假设标定板固定在末端，标定板坐标系到末端坐标系的变换已知（或简化假设重合）
            # 这里简化：标定板Z=0平面在末端坐标系下，角点坐标直接乘 T_base2ee
            obj_pts_base = (T_base2ee[:3, :3] @ object_points.T).T + T_base2ee[:3, 3]
            all_obj_pts.append(obj_pts_base)
            all_img_pts.append(img_pts)

        all_obj_pts = np.vstack(all_obj_pts).astype(np.float32)
        all_img_pts = np.vstack(all_img_pts).astype(np.float32)

        K = self.camera.K.astype(np.float64)
        distCoeffs = np.zeros((4, 1))  # 假设无畸变

        success, rvec, tvec = cv2.solvePnP(
            all_obj_pts, all_img_pts, K, distCoeffs, flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            raise RuntimeError("solvePnP failed for hand-eye calibration")

        # rvec, tvec 是 T_base2cam 的旋转和平移
        R_base2cam, _ = cv2.Rodrigues(rvec)
        T_base2cam = np.eye(4)
        T_base2cam[:3, :3] = R_base2cam
        T_base2cam[:3, 3] = tvec.flatten()

        self.T_cam2base = np.linalg.inv(T_base2cam)
        logger.info(f"Hand-eye calibration done. T_cam2base:\n{self.T_cam2base}")
        return self.T_cam2base

    def pixel_to_base(self, uv: np.ndarray, depth: float) -> np.ndarray:
        """将像素坐标 + 深度 转换为基座坐标系下的3D点

        Args:
            uv: (2,) 像素坐标
            depth: 深度 (m)，点到相机光心的距离

        Returns:
            point_base: (3,) 基座坐标系下的3D点
        """
        if self.T_cam2base is None:
            raise RuntimeError("Hand-eye calibration not performed yet. Call calibrate_from_poses() first.")

        # 相机坐标系下的3D点
        pt_cam = self.camera.backproject(uv, depth)
        pt_cam_h = np.append(pt_cam, 1.0)
        # 转换到基座坐标系
        pt_base_h = self.T_cam2base @ pt_cam_h
        return pt_base_h[:3]

    def base_to_pixel(self, point_base: np.ndarray) -> np.ndarray:
        """将基座坐标系下的3D点投影到像素坐标

        Args:
            point_base: (3,) 基座坐标系下的3D点

        Returns:
            uv: (2,) 像素坐标
        """
        if self.T_cam2base is None:
            raise RuntimeError("Hand-eye calibration not performed yet.")

        T_base2cam = np.linalg.inv(self.T_cam2base)
        pt_base_h = np.append(point_base, 1.0)
        pt_cam_h = T_base2cam @ pt_base_h
        pt_cam = pt_cam_h[:3]
        return self.camera.project(pt_cam)

    def save(self, path: str):
        """保存标定结果"""
        np.save(path, self.T_cam2base)
        logger.info(f"Saved hand-eye calibration to {path}")

    def load(self, path: str):
        """加载标定结果"""
        self.T_cam2base = np.load(path)
        logger.info(f"Loaded hand-eye calibration from {path}")
        return self.T_cam2base
