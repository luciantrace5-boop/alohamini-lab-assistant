"""Convert a calibrated camera-frame target into a map-frame nav goal.

This module deliberately does not publish commands. Callers must supply a
fresh camera observation, a calibrated camera-to-base transform, and a fresh
base pose in the same map frame used by the navigation stack.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _vector(values: Sequence[object], size: int, name: str) -> list[float]:
    if isinstance(values, (str, bytes)) or len(values) != size:
        raise ValueError(f"{name} must contain exactly {size} values")
    return [_finite(value, f"{name}[{index}]") for index, value in enumerate(values)]


def _matrix4(values: Sequence[Sequence[object]]) -> list[list[float]]:
    if isinstance(values, (str, bytes)) or len(values) != 4:
        raise ValueError("T_base_camera must be a 4x4 matrix")
    matrix = [_vector(row, 4, f"T_base_camera[{index}]") for index, row in enumerate(values)]
    if any(abs(matrix[3][i] - expected) > 1e-6 for i, expected in enumerate((0.0, 0.0, 0.0, 1.0))):
        raise ValueError("T_base_camera must have homogeneous bottom row [0, 0, 0, 1]")

    rotation = [row[:3] for row in matrix[:3]]
    for i in range(3):
        for j in range(3):
            dot = sum(rotation[k][i] * rotation[k][j] for k in range(3))
            if abs(dot - (1.0 if i == j else 0.0)) > 1e-3:
                raise ValueError("T_base_camera rotation must be orthonormal")
    determinant = (
        rotation[0][0] * (rotation[1][1] * rotation[2][2] - rotation[1][2] * rotation[2][1])
        - rotation[0][1] * (rotation[1][0] * rotation[2][2] - rotation[1][2] * rotation[2][0])
        + rotation[0][2] * (rotation[1][0] * rotation[2][1] - rotation[1][1] * rotation[2][0])
    )
    if abs(determinant - 1.0) > 1e-3:
        raise ValueError("T_base_camera rotation must be right-handed (determinant +1)")
    return matrix


def _ros_stamp_seconds(value: object, name: str) -> float:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must provide ROS sec and nanosec")
    sec = value.get("sec")
    nanosec = value.get("nanosec")
    if isinstance(sec, bool) or not isinstance(sec, int) or sec < 0:
        raise ValueError(f"{name}.sec must be a non-negative integer")
    if isinstance(nanosec, bool) or not isinstance(nanosec, int) or not 0 <= nanosec < 1_000_000_000:
        raise ValueError(f"{name}.nanosec must be an integer in [0, 1e9)")
    return sec + nanosec / 1_000_000_000.0


def known_width_bbox_to_camera_point(
    *,
    bbox_xyxy: Sequence[object],
    image_size: Sequence[object],
    fx: object,
    fy: object,
    cx: object,
    cy: object,
    object_width_m: object,
    confidence: object,
    orientation_confirmed: bool,
    distortion_corrected: bool,
    min_confidence: float = 0.70,
    edge_uncertainty_px: float = 2.0,
) -> dict[str, object]:
    """Estimate a target point from a detector box and known front-facing width.

    This is a pinhole-camera estimate, not stereo depth. It is only valid when
    the input frame has been rectified, ``object_width_m`` describes the
    visible horizontal face, and the object's orientation is close enough to
    front-facing that foreshortening is small.
    The returned interval accounts for pixel-edge uncertainty only; it does
    not account for physical-size uncertainty, object rotation, or detector
    bias. Callers must keep this as non-actionable until those errors are
    bounded for the specific target and camera.
    """
    if orientation_confirmed is not True:
        raise ValueError("target front-facing orientation must be confirmed")
    if distortion_corrected is not True:
        raise ValueError("input image must be undistorted/rectified using this camera's calibration")
    if isinstance(bbox_xyxy, (str, bytes)) or len(bbox_xyxy) != 4:
        raise ValueError("bbox_xyxy must contain x1, y1, x2, y2")
    x1, y1, x2, y2 = (
        _finite(value, f"bbox_xyxy[{index}]") for index, value in enumerate(bbox_xyxy)
    )
    if isinstance(image_size, (str, bytes)) or len(image_size) != 2:
        raise ValueError("image_size must contain width and height")
    image_width, image_height = (
        _finite(value, f"image_size[{index}]") for index, value in enumerate(image_size)
    )
    focal_x = _finite(fx, "fx")
    focal_y = _finite(fy, "fy")
    principal_x = _finite(cx, "cx")
    principal_y = _finite(cy, "cy")
    object_width = _finite(object_width_m, "object_width_m")
    confidence_value = _finite(confidence, "confidence")
    min_conf = _finite(min_confidence, "min_confidence")
    edge_error = _finite(edge_uncertainty_px, "edge_uncertainty_px")

    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be positive")
    if not (0 < focal_x and 0 < focal_y and object_width > 0):
        raise ValueError("focal lengths and known object width must be positive")
    if not 0 <= confidence_value <= 1 or not 0 <= min_conf <= 1 or confidence_value < min_conf:
        raise ValueError("target confidence is below the range-estimation threshold")
    if edge_error < 0:
        raise ValueError("edge_uncertainty_px must be non-negative")
    if not (0 <= x1 < x2 <= image_width and 0 <= y1 < y2 <= image_height):
        raise ValueError("bbox must be a non-empty rectangle inside the image")

    pixel_width = x2 - x1
    if pixel_width <= 2.0 * edge_error:
        raise ValueError("bbox is too narrow for the configured pixel-edge uncertainty")
    center_x, center_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    z = focal_x * object_width / pixel_width
    min_pixel_width = pixel_width - 2.0 * edge_error
    max_pixel_width = pixel_width + 2.0 * edge_error
    z_interval = [focal_x * object_width / max_pixel_width, focal_x * object_width / min_pixel_width]
    point = [(center_x - principal_x) * z / focal_x, (center_y - principal_y) * z / focal_y, z]
    return {
        "target_camera_m": point,
        "range_m": math.sqrt(sum(component * component for component in point)),
        "z_interval_m": z_interval,
        "method": "known_width_pinhole",
        "actionable": False,
        "uncertainties_not_included": ["physical_size", "target_yaw_foreshortening", "detector_box_bias"],
    }


def odometry_pose_to_map(
    *,
    odom_pose: Mapping[str, object],
    map_to_odom: Mapping[str, object],
    max_pose_age_s: float = 1.5,
    max_tf_age_s: float = 1.5,
    max_sample_skew_s: float = 0.10,
) -> dict[str, object]:
    """Transform a planar odometry pose using an explicit ``map -> odom`` TF.

    Both poses are represented by ``x``, ``y``, and ``yaw`` in meters/radians.
    ``odom_pose`` must also carry its source ``frame_age_s`` and ROS ``stamp``;
    the returned map pose preserves both so it can be passed directly to
    ``camera_target_to_map_goal``. Frame IDs are checked so a different
    odometry frame cannot be silently treated as the navigation map. A static
    transform must be explicitly marked ``is_static=True``. A dynamic
    transform must carry its own age and timestamp and be synchronized with
    the odometry sample.
    """
    if not isinstance(odom_pose, Mapping) or odom_pose.get("frame_id") != "odom":
        raise ValueError("odom_pose.frame_id must be 'odom'")
    if not isinstance(map_to_odom, Mapping):
        raise ValueError("map_to_odom must be a mapping")
    if map_to_odom.get("parent_frame_id") != "map" or map_to_odom.get("child_frame_id") != "odom":
        raise ValueError("map_to_odom must describe the 'map' parent and 'odom' child frames")

    ox, oy, oyaw = (_finite(odom_pose.get(key), f"odom_pose.{key}") for key in ("x", "y", "yaw"))
    tx, ty, tyaw = (_finite(map_to_odom.get(key), f"map_to_odom.{key}") for key in ("x", "y", "yaw"))
    pose_age = _finite(odom_pose.get("frame_age_s"), "odom_pose.frame_age_s")
    max_pose_age = _finite(max_pose_age_s, "max_pose_age_s")
    if max_pose_age <= 0.0 or pose_age < 0.0 or pose_age > max_pose_age:
        raise ValueError("odometry pose is stale")
    stamp = odom_pose.get("stamp")
    odom_stamp_s = _ros_stamp_seconds(stamp, "odom_pose.stamp")
    transform_age = 0.0
    if map_to_odom.get("is_static") is not True:
        transform_age = _finite(map_to_odom.get("frame_age_s"), "map_to_odom.frame_age_s")
        max_tf_age = _finite(max_tf_age_s, "max_tf_age_s")
        max_skew = _finite(max_sample_skew_s, "max_sample_skew_s")
        if max_tf_age <= 0.0 or transform_age < 0.0 or transform_age > max_tf_age:
            raise ValueError("map-to-odom transform is stale")
        if max_skew < 0.0:
            raise ValueError("max_sample_skew_s must be non-negative")
        tf_stamp_s = _ros_stamp_seconds(map_to_odom.get("stamp"), "map_to_odom.stamp")
        if abs(tf_stamp_s - odom_stamp_s) > max_skew:
            raise ValueError("map-to-odom transform and odometry timestamps are not synchronized")
    cosine, sine = math.cos(tyaw), math.sin(tyaw)
    return {
        "frame_id": "map",
        "x": tx + cosine * ox - sine * oy,
        "y": ty + sine * ox + cosine * oy,
        "yaw": math.atan2(math.sin(tyaw + oyaw), math.cos(tyaw + oyaw)),
        "frame_age_s": max(pose_age, transform_age),
        "stamp": stamp,
    }


def camera_target_to_map_goal(
    *,
    target_camera_measurement: Mapping[str, object],
    camera_frame_id: str,
    T_base_camera: Sequence[Sequence[object]],
    calibration_confirmed: bool,
    base_pose_map: Mapping[str, object],
    min_confidence: float = 0.70,
    max_frame_age_s: float = 1.0,
    max_pose_age_s: float = 1.5,
    max_sample_skew_s: float = 0.10,
    min_range_m: float = 0.08,
    max_range_m: float = 8.0,
    stand_off_m: float = 0.50,
) -> dict:
    """Return a rosbridge ``PoseStamped`` publish envelope for a map goal.

    ``T_base_camera`` transforms optical camera coordinates into chassis
    ``base_link`` coordinates. ``base_pose_map`` must be a fresh pose from the
    same map frame as the navigation node and carry its own ``frame_age_s``
    and ROS ``stamp``. The camera measurement must carry its own ``confidence``,
    ``frame_age_s``, and source ROS ``stamp``. The source stamps must be within
    ``max_sample_skew_s`` so a moving base cannot combine mismatched samples.
    ``camera_frame_id`` must identify
    the optical frame represented by the actionable ``target_camera_measurement``
    and the calibration. Raw vectors, estimates marked non-actionable (such as
    the known-width monocular estimate), and the existing ``target_id1_m``
    arm-frame result are not accepted.
    """
    if not isinstance(target_camera_measurement, Mapping):
        raise ValueError("target_camera_measurement must be a validated measurement mapping")
    if target_camera_measurement.get("actionable") is not True:
        raise ValueError("target range measurement is not marked actionable")
    if not isinstance(camera_frame_id, str) or not camera_frame_id.strip():
        raise ValueError("camera_frame_id must be a non-empty calibrated optical-frame name")
    measurement_frame = target_camera_measurement.get("frame_id")
    if measurement_frame != camera_frame_id:
        raise ValueError("measurement frame_id must match camera_frame_id")
    method = target_camera_measurement.get("method")
    if not isinstance(method, str) or not method.strip():
        raise ValueError("actionable target measurement must identify its range method")
    if target_camera_measurement.get("quality") != "ok":
        raise ValueError("target measurement quality must be 'ok'")
    target = _vector(target_camera_measurement.get("target_camera_m"), 3, "target_camera_m")
    if camera_frame_id.strip().lower() in {"id1", "left_id1", "target_id1"}:
        raise ValueError("arm ID1 coordinates cannot be used as camera optical coordinates")
    if calibration_confirmed is not True:
        raise ValueError("camera-to-base calibration must be explicitly confirmed")
    transform = _matrix4(T_base_camera)
    if not isinstance(base_pose_map, Mapping):
        raise ValueError("base_pose_map must be a mapping")
    if not isinstance(base_pose_map.get("frame_id"), str) or base_pose_map.get("frame_id") != "map":
        raise ValueError("base_pose_map.frame_id must be 'map'")
    x, y, yaw = (_finite(base_pose_map.get(key), f"base_pose_map.{key}") for key in ("x", "y", "yaw"))
    confidence_value = _finite(target_camera_measurement.get("confidence"), "measurement.confidence")
    frame_age = _finite(target_camera_measurement.get("frame_age_s"), "measurement.frame_age_s")
    pose_age = _finite(base_pose_map.get("frame_age_s"), "base_pose_map.frame_age_s")
    min_conf = _finite(min_confidence, "min_confidence")
    max_frame_age = _finite(max_frame_age_s, "max_frame_age_s")
    max_pose_age = _finite(max_pose_age_s, "max_pose_age_s")
    max_sample_skew = _finite(max_sample_skew_s, "max_sample_skew_s")
    min_range = _finite(min_range_m, "min_range_m")
    max_range = _finite(max_range_m, "max_range_m")
    stand_off = _finite(stand_off_m, "stand_off_m")

    if not 0.0 <= confidence_value <= 1.0 or not 0.0 <= min_conf <= 1.0 or confidence_value < min_conf:
        raise ValueError("target confidence is below the navigation threshold")
    if max_frame_age <= 0.0 or frame_age < 0.0 or frame_age > max_frame_age:
        raise ValueError("camera observation is stale")
    if max_pose_age <= 0.0 or pose_age < 0.0 or pose_age > max_pose_age:
        raise ValueError("base map pose is stale")
    if max_sample_skew < 0.0:
        raise ValueError("max_sample_skew_s must be non-negative")
    camera_stamp_s = _ros_stamp_seconds(target_camera_measurement.get("stamp"), "measurement.stamp")
    pose_stamp_s = _ros_stamp_seconds(base_pose_map.get("stamp"), "base_pose_map.stamp")
    if abs(camera_stamp_s - pose_stamp_s) > max_sample_skew:
        raise ValueError("camera observation and map pose timestamps are not synchronized")
    if min_range <= 0.0 or max_range <= min_range or stand_off < 0.0:
        raise ValueError("range limits are invalid")
    if target[2] <= 0.0:
        raise ValueError("target must be in front of the optical camera (+Z)")
    distance = math.sqrt(sum(component * component for component in target))
    measured_range = _finite(target_camera_measurement.get("range_m"), "measurement.range_m")
    if measured_range <= 0.0 or abs(measured_range - distance) > max(0.001, 0.01 * distance):
        raise ValueError("measurement.range_m does not match target_camera_m")
    if not min_range <= distance <= max_range:
        raise ValueError("target range is outside the configured navigation limits")
    if stand_off >= distance:
        raise ValueError("stand-off distance must be smaller than the target range")
    stamp = target_camera_measurement.get("stamp")
    sec = stamp["sec"]
    nanosec = stamp["nanosec"]

    point_base = [
        sum(transform[row][column] * target[column] for column in range(3)) + transform[row][3]
        for row in range(3)
    ]
    cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
    target_map_x = x + cos_yaw * point_base[0] - sin_yaw * point_base[1]
    target_map_y = y + sin_yaw * point_base[0] + cos_yaw * point_base[1]
    bearing = math.atan2(target_map_y - y, target_map_x - x)
    map_x = target_map_x - stand_off * math.cos(bearing)
    map_y = target_map_y - stand_off * math.sin(bearing)
    goal_yaw = bearing
    half_yaw = goal_yaw / 2.0

    return {
        "topic": "/detected_target_pose",
        "type": "geometry_msgs/PoseStamped",
        "msg": {
            "header": {"stamp": {"sec": sec, "nanosec": nanosec}, "frame_id": "map"},
            "pose": {
                "position": {"x": map_x, "y": map_y, "z": 0.0},
                "orientation": {"x": 0.0, "y": 0.0, "z": math.sin(half_yaw), "w": math.cos(half_yaw)},
            },
        },
    }


def id1_target_to_map_goal(
    *,
    target_id1_measurement: Mapping[str, object],
    T_base_id1: Sequence[Sequence[object]],
    calibration_confirmed: bool,
    base_pose_map: Mapping[str, object],
    min_confidence: float = 0.70,
    max_frame_age_s: float = 8.0,
    max_pose_age_s: float = 8.0,
    max_sample_skew_s: float = 0.10,
    min_range_m: float = 0.08,
    max_range_m: float = 8.0,
    stand_off_m: float = 0.50,
) -> dict[str, object]:
    """Convert a stereo target in the left arm ID1 frame to a map goal.

    ``T_base_id1`` must be a measured fixed transform from the AlohaMini
    chassis ``base_link`` frame to the left shoulder-pan (ID1) frame. The
    existing arm stereo estimator already reports ``target_id1_m``; this
    adapter never assumes that ID1 and chassis origins are identical.
    """
    if not isinstance(target_id1_measurement, Mapping):
        raise ValueError("target_id1_measurement must be a mapping")
    if target_id1_measurement.get("actionable") is not True:
        raise ValueError("ID1 target measurement is not marked actionable")
    if target_id1_measurement.get("frame_id") != "left_id1":
        raise ValueError("measurement frame_id must be 'left_id1'")
    if target_id1_measurement.get("quality") != "ok":
        raise ValueError("ID1 target measurement quality must be 'ok'")
    method = target_id1_measurement.get("method")
    if not isinstance(method, str) or not method.strip():
        raise ValueError("ID1 target measurement must identify its method")
    target = _vector(target_id1_measurement.get("target_id1_m"), 3, "target_id1_m")
    if calibration_confirmed is not True:
        raise ValueError("base_link-to-ID1 calibration must be explicitly confirmed")
    transform = _matrix4(T_base_id1)
    if not isinstance(base_pose_map, Mapping) or base_pose_map.get("frame_id") != "map":
        raise ValueError("base_pose_map.frame_id must be 'map'")
    x, y, yaw = (_finite(base_pose_map.get(key), f"base_pose_map.{key}") for key in ("x", "y", "yaw"))
    confidence = _finite(target_id1_measurement.get("confidence"), "measurement.confidence")
    frame_age = _finite(target_id1_measurement.get("frame_age_s"), "measurement.frame_age_s")
    pose_age = _finite(base_pose_map.get("frame_age_s"), "base_pose_map.frame_age_s")
    min_conf = _finite(min_confidence, "min_confidence")
    max_frame_age = _finite(max_frame_age_s, "max_frame_age_s")
    max_pose_age = _finite(max_pose_age_s, "max_pose_age_s")
    max_skew = _finite(max_sample_skew_s, "max_sample_skew_s")
    min_range = _finite(min_range_m, "min_range_m")
    max_range = _finite(max_range_m, "max_range_m")
    stand_off = _finite(stand_off_m, "stand_off_m")
    if not (0.0 <= min_conf <= 1.0 and 0.0 <= confidence <= 1.0 and confidence >= min_conf):
        raise ValueError("target confidence is below the navigation threshold")
    if max_frame_age <= 0.0 or not 0.0 <= frame_age <= max_frame_age:
        raise ValueError("stereo target measurement is stale")
    if max_pose_age <= 0.0 or not 0.0 <= pose_age <= max_pose_age:
        raise ValueError("base map pose sample is stale")
    pair_skew = _finite(target_id1_measurement.get("capture_pair_skew_s"), "capture_pair_skew_s")
    if pair_skew < 0.0 or pair_skew > max_skew:
        raise ValueError("stereo camera samples are not synchronized")
    if max_skew < 0.0:
        raise ValueError("max_sample_skew_s must be non-negative")
    measurement_stamp = target_id1_measurement.get("stamp")
    pose_stamp = base_pose_map.get("stamp")
    measurement_stamp_s = _ros_stamp_seconds(measurement_stamp, "measurement.stamp")
    pose_stamp_s = _ros_stamp_seconds(pose_stamp, "base_pose_map.stamp")
    if abs(measurement_stamp_s - pose_stamp_s) > max_skew:
        raise ValueError("stereo measurement and base pose timestamps are not synchronized")
    measured_range = _finite(target_id1_measurement.get("range_m"), "measurement.range_m")
    actual_range = math.sqrt(sum(component * component for component in target))
    if measured_range <= 0.0 or abs(measured_range - actual_range) > max(0.001, 0.01 * actual_range):
        raise ValueError("measurement.range_m does not match target_id1_m")
    if min_range <= 0.0 or max_range <= min_range or not min_range <= actual_range <= max_range:
        raise ValueError("target range is outside configured navigation limits")
    if stand_off < 0.0 or stand_off >= actual_range:
        raise ValueError("stand-off distance must be non-negative and less than target range")
    sec = measurement_stamp["sec"]
    nanosec = measurement_stamp["nanosec"]

    point_base = [
        sum(transform[row][column] * target[column] for column in range(3)) + transform[row][3]
        for row in range(3)
    ]
    cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
    target_map_x = x + cos_yaw * point_base[0] - sin_yaw * point_base[1]
    target_map_y = y + sin_yaw * point_base[0] + cos_yaw * point_base[1]
    dx, dy = target_map_x - x, target_map_y - y
    horizontal_distance = math.hypot(dx, dy)
    if horizontal_distance <= 1e-6:
        raise ValueError("target has no horizontal direction from the base")
    bearing = math.atan2(dy, dx)
    map_x = target_map_x - stand_off * math.cos(bearing)
    map_y = target_map_y - stand_off * math.sin(bearing)
    half_yaw = bearing / 2.0
    return {
        "topic": "/detected_target_pose",
        "type": "geometry_msgs/PoseStamped",
        "msg": {
            "header": {"stamp": {"sec": sec, "nanosec": nanosec}, "frame_id": "map"},
            "pose": {
                "position": {"x": map_x, "y": map_y, "z": 0.0},
                "orientation": {
                    "x": 0.0, "y": 0.0,
                    "z": math.sin(half_yaw), "w": math.cos(half_yaw),
                },
            },
        },
    }
