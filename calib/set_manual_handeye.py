#!/usr/bin/env python3
"""根据实物侧视图写入 eye-in-hand 外参。

坐标约定：
- EE +X：沿爪子向前；侧视图平面为 EE XZ。
- OpenCV 相机：+X 向图像右、+Y 向图像下、+Z 为光轴向前。
- 相机位于爪子末端后上方，光轴与手掌中线相交于爪尖前方 4 cm 的空中。
- 摄像头最外侧透镜中心到上述空中交点的距离为 17.5 cm。
- 摄像头参考点到手掌中线的垂直距离为 6.5 cm。
- 光轴与手掌中线（也是 ID5 翻掌轴）的夹角由上述两长度推导。
- 暂用最外侧透镜中心近似相机光心。
- ID6 只改变开合宽度，不改变 EE 或相机位姿。

变换命名遵循 ``T_source2destination``：
- T_cam2ee: 相机坐标 -> EE 坐标（^ee T_cam）
- T_ee2cam: EE 坐标 -> 相机坐标（^cam T_ee）
"""

from pathlib import Path

import numpy as np


CAMERA_TO_INTERSECTION_M = 0.175
CAMERA_TO_HAND_LINE_PERP_M = 0.065
OPTICAL_INTERSECTION_BEYOND_TIP_M = 0.040


def build_handeye_transform(
    distance_m: float = CAMERA_TO_INTERSECTION_M,
    perpendicular_m: float = CAMERA_TO_HAND_LINE_PERP_M,
    intersection_beyond_tip_m: float = OPTICAL_INTERSECTION_BEYOND_TIP_M,
) -> tuple[np.ndarray, np.ndarray]:
    """构造与手画安装图一致的 T_cam2ee 和 T_ee2cam。"""
    if not 0.0 < perpendicular_m < distance_m:
        raise ValueError("垂线长度必须大于0且小于摄像头到交点距离")
    tilt = np.arcsin(perpendicular_m / distance_m)

    # OpenCV相机+Z光轴在EE侧视图中相对手掌+X向下倾斜推导角度。
    z_cam_in_ee = np.array([np.cos(tilt), 0.0, -np.sin(tilt)])

    # 相机保持正装：图像 +Y 指向物理下方。图像 +X 因而指向 EE -Y。
    x_cam_in_ee = np.array([0.0, -1.0, 0.0])
    y_cam_in_ee = np.cross(z_cam_in_ee, x_cam_in_ee)

    R_cam2ee = np.column_stack(
        [x_cam_in_ee, y_cam_in_ee, z_cam_in_ee]
    )

    # 光轴与手掌中线的交点P位于爪尖外侧4cm的空中；175mm就是C到P
    # 沿光轴的距离，且其垂直分量必须严格等于65mm。
    p_intersection_in_ee = np.array([intersection_beyond_tip_m, 0.0, 0.0])
    p_cam_in_ee = p_intersection_in_ee - distance_m * z_cam_in_ee

    T_cam2ee = np.eye(4)
    T_cam2ee[:3, :3] = R_cam2ee
    T_cam2ee[:3, 3] = p_cam_in_ee
    T_ee2cam = np.linalg.inv(T_cam2ee)

    # 几何自检：P必须位于光轴上；爪尖则不在光轴上。
    intersection_in_cam = T_ee2cam @ np.r_[p_intersection_in_ee, 1.0]
    if not np.allclose(
        intersection_in_cam[:3], [0.0, 0.0, distance_m], atol=1e-10
    ):
        raise ValueError(
            "手眼几何不一致：爪尖前方4cm的交点不在相机+Z光轴上，"
            f"实际为 {intersection_in_cam[:3]}"
        )
    if not np.isclose(np.linalg.norm(intersection_in_cam[:3]), distance_m, atol=1e-10):
        raise ValueError("摄像头参考点到空中交点的距离不是给定的17.5cm")
    if not np.isclose(p_cam_in_ee[2], perpendicular_m, atol=1e-10):
        raise ValueError("摄像头参考点到手掌中线的垂距不是给定的6.5cm")
    if not np.allclose(R_cam2ee.T @ R_cam2ee, np.eye(3), atol=1e-10):
        raise ValueError("相机旋转矩阵不正交")
    if not np.isclose(np.linalg.det(R_cam2ee), 1.0, atol=1e-10):
        raise ValueError("相机旋转矩阵不是右手坐标系")

    return T_cam2ee, T_ee2cam


def main() -> None:
    T_cam2ee, T_ee2cam = build_handeye_transform()
    intersection_ee = np.array([OPTICAL_INTERSECTION_BEYOND_TIP_M, 0.0, 0.0, 1.0])
    intersection_cam = T_ee2cam @ intersection_ee
    optical_distance_m = float(intersection_cam[2])
    save_path = Path.home() / ".cache/lerobot/hand_eye_calibration.npz"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez(
        save_path,
        T_cam2ee=T_cam2ee,
        T_ee2cam=T_ee2cam,
        R_cam2ee=T_cam2ee[:3, :3],
        t_cam2ee=T_cam2ee[:3, 3],
        method="manual_geometry_lens_center_air_intersection_40mm_beyond_tip",
        dist_m=CAMERA_TO_INTERSECTION_M,
        angle_deg=np.degrees(np.arcsin(
            CAMERA_TO_HAND_LINE_PERP_M / CAMERA_TO_INTERSECTION_M
        )),
        camera_to_hand_line_perpendicular_m=CAMERA_TO_HAND_LINE_PERP_M,
        optical_axis_intersection_beyond_tip_m=OPTICAL_INTERSECTION_BEYOND_TIP_M,
        camera_to_intersection_distance_m=optical_distance_m,
        distance_reference="front_lens_center_to_air_intersection",
        camera_origin_assumption="front_lens_center_approximates_optical_center",
        angle_reference="hand_centerline_ID5_roll_axis",
        ee_forward_axis="+X",
        gripper_opening_plane="EE_XY",
        camera_optical_axis="+Z",
        active_motor_ids=np.array([1, 2, 3, 4, 5, 7]),
        gripper_motor_id=6,
    )

    print("=" * 64)
    print("手眼外参已按相机—爪子侧视安装图写入")
    print("T_cam2ee (camera -> EE):")
    print(T_cam2ee)
    print("\nT_ee2cam (EE -> camera):")
    print(T_ee2cam)
    tip_in_camera = T_ee2cam[:3, 3]
    print(f"\n爪尖在相机坐标中: {tip_in_camera} m（不在光轴上）")
    print(f"光轴/手掌中线交点在相机坐标中: {intersection_cam[:3]} m")
    print(f"透镜中心到空中交点的距离: {optical_distance_m:.6f} m")
    print(f"透镜中心到手掌中线的垂距: {abs(T_cam2ee[2, 3]):.6f} m")
    print(
        "光轴与手掌中线夹角(推导值): "
        f"{np.degrees(np.arcsin(CAMERA_TO_HAND_LINE_PERP_M / CAMERA_TO_INTERSECTION_M)):.4f}°"
    )
    print(f"透镜中心到爪尖直线距离(推导值): {np.linalg.norm(T_cam2ee[:3, 3]):.6f} m")
    print(f"保存路径: {save_path}")
    print("=" * 64)


if __name__ == "__main__":
    main()
