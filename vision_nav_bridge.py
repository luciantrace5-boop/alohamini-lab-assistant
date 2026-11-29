"""Submit one calibrated vision goal through ROSBridge and monitor navigation.

This adapter intentionally accepts only a fully qualified actionable camera
measurement. It does not infer depth, camera extrinsics, map pose, or motion
direction. Those inputs must already be calibrated and validated.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping, Sequence
from typing import Any

from vision_nav_goal import camera_target_to_map_goal, id1_target_to_map_goal

ACTIVE_STATES = {
    "PLANNING",
    "MOVING",
    "OBSTACLE_AVOIDING",
    "RECOVERING",
    "ALIGNING",
}


class RosbridgeNavigationError(RuntimeError):
    pass


def _stamp_seconds(stamp: Mapping[str, object]) -> float:
    sec, nanosec = stamp.get("sec"), stamp.get("nanosec")
    if (isinstance(sec, bool) or not isinstance(sec, int) or sec < 0
            or isinstance(nanosec, bool) or not isinstance(nanosec, int)
            or not 0 <= nanosec < 1_000_000_000):
        raise RosbridgeNavigationError("/base_pose_map has an invalid ROS timestamp")
    return sec + nanosec / 1_000_000_000.0


def _pose_from_message(msg: Mapping[str, Any], *, max_age_s: float) -> dict[str, Any]:
    header = msg.get("header")
    pose = msg.get("pose")
    if not isinstance(header, Mapping) or header.get("frame_id") != "map":
        raise RosbridgeNavigationError("/base_pose_map must use frame_id=map")
    if not isinstance(pose, Mapping):
        raise RosbridgeNavigationError("/base_pose_map has no pose")
    position = pose.get("position")
    orientation = pose.get("orientation")
    if not isinstance(position, Mapping) or not isinstance(orientation, Mapping):
        raise RosbridgeNavigationError("/base_pose_map position/orientation is missing")
    try:
        x = float(position["x"])
        y = float(position["y"])
        qx = float(orientation["x"])
        qy = float(orientation["y"])
        qz = float(orientation["z"])
        qw = float(orientation["w"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RosbridgeNavigationError("/base_pose_map contains invalid coordinates") from exc
    if not all(math.isfinite(value) for value in (x, y, qx, qy, qz, qw)):
        raise RosbridgeNavigationError("/base_pose_map contains non-finite coordinates")
    quaternion_norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if abs(quaternion_norm - 1.0) > 1e-3:
        raise RosbridgeNavigationError("/base_pose_map quaternion is not normalized")
    stamp = header.get("stamp")
    if not isinstance(stamp, Mapping):
        raise RosbridgeNavigationError("/base_pose_map has no source timestamp")
    age_s = time.time() - _stamp_seconds(stamp)
    if not math.isfinite(age_s) or age_s < -0.05 or age_s > max_age_s:
        raise RosbridgeNavigationError("/base_pose_map is stale or host clocks are not synchronized")
    yaw = math.atan2(
        2.0 * (qw * qz + qx * qy),
        1.0 - 2.0 * (qy * qy + qz * qz),
    )
    return {
        "frame_id": "map",
        "x": x,
        "y": y,
        "yaw": yaw,
        "frame_age_s": age_s,
        "stamp": dict(stamp),
    }


class RosbridgeNavigationSession:
    """One-goal client with readiness checks and a watchdog-refresh heartbeat.

    The ROS navigation node must be the sole controller of the physical base.
    If this client loses the websocket, it stops refreshing the goal; the nav
    node's goal watchdog is expected to stop the base.
    """

    def __init__(
        self,
        url: str,
        *,
        connect_timeout_s: float = 5.0,
        readiness_timeout_s: float = 4.0,
        goal_timeout_s: float = 120.0,
        max_pose_age_s: float = 1.5,
        goal_measurement_max_age_s: float = 8.0,
        goal_refresh_s: float = 0.5,
    ) -> None:
        self.url = str(url).strip()
        self.connect_timeout_s = float(connect_timeout_s)
        self.readiness_timeout_s = float(readiness_timeout_s)
        self.goal_timeout_s = float(goal_timeout_s)
        self.max_pose_age_s = float(max_pose_age_s)
        self.goal_measurement_max_age_s = float(goal_measurement_max_age_s)
        self.goal_refresh_s = float(goal_refresh_s)
        if not self.url.startswith(("ws://", "wss://")):
            raise ValueError("ROSBridge URL must start with ws:// or wss://")
        for name, value in (
            ("connect_timeout_s", self.connect_timeout_s),
            ("readiness_timeout_s", self.readiness_timeout_s),
            ("goal_timeout_s", self.goal_timeout_s),
            ("max_pose_age_s", self.max_pose_age_s),
            ("goal_measurement_max_age_s", self.goal_measurement_max_age_s),
            ("goal_refresh_s", self.goal_refresh_s),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
        self._ws = None
        self._base_pose: dict[str, Any] | None = None
        self._base_pose_received_at: float | None = None
        self._nav_status: str | None = None
        self._nav_status_received_at: float | None = None

    def __enter__(self) -> "RosbridgeNavigationSession":
        try:
            import websocket
        except ImportError as exc:
            raise RosbridgeNavigationError(
                "Install websocket-client to use the ROSBridge navigation adapter"
            ) from exc
        try:
            self._ws = websocket.create_connection(
                self.url, timeout=self.connect_timeout_s, enable_multithread=True
            )
            self._ws.settimeout(0.2)
            self._send({
                "op": "subscribe",
                "id": "vision_nav_base_pose",
                "topic": "/base_pose_map",
                "type": "geometry_msgs/msg/PoseStamped",
                "queue_length": 1,
            })
            self._send({
                "op": "subscribe",
                "id": "vision_nav_status",
                "topic": "/nav_status",
                "type": "std_msgs/msg/String",
                "queue_length": 1,
            })
        except Exception as exc:
            self.close()
            raise RosbridgeNavigationError(f"Could not connect/subscribe to ROSBridge: {exc}") from exc
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def close(self) -> None:
        ws, self._ws = self._ws, None
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass

    def _send(self, message: Mapping[str, Any]) -> None:
        if self._ws is None:
            raise RosbridgeNavigationError("ROSBridge connection is closed")
        try:
            self._ws.send(json.dumps(message, separators=(",", ":")))
        except Exception as exc:
            raise RosbridgeNavigationError(f"ROSBridge send failed: {exc}") from exc

    def _receive_one(self, wait_s: float) -> None:
        if self._ws is None:
            raise RosbridgeNavigationError("ROSBridge connection is closed")
        self._ws.settimeout(max(0.01, float(wait_s)))
        try:
            raw = self._ws.recv()
        except Exception as exc:
            try:
                import websocket
                if isinstance(exc, websocket.WebSocketTimeoutException):
                    return
            except ImportError:
                pass
            raise RosbridgeNavigationError(f"ROSBridge receive failed: {exc}") from exc
        if not raw:
            raise RosbridgeNavigationError("ROSBridge closed the connection")
        try:
            packet = json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            return
        if not isinstance(packet, Mapping) or packet.get("op") != "publish":
            return
        topic = packet.get("topic")
        msg = packet.get("msg")
        if not isinstance(msg, Mapping):
            return
        if topic == "/base_pose_map":
            self._base_pose = _pose_from_message(msg, max_age_s=self.max_pose_age_s)
            self._base_pose_received_at = time.monotonic()
        elif topic == "/nav_status":
            value = msg.get("data")
            self._nav_status = value if isinstance(value, str) else None
            self._nav_status_received_at = time.monotonic()

    def _drain_feedback(self, window_s: float = 0.15) -> None:
        """Process queued pose/status updates after a potentially slow vision call."""
        deadline = time.monotonic() + max(0.0, float(window_s))
        while time.monotonic() < deadline:
            self._receive_one(min(0.02, max(0.01, deadline - time.monotonic())))

    def _require_current_idle_pose(self) -> dict[str, Any]:
        self._drain_feedback()
        now = time.monotonic()
        if self._nav_status != "IDLE":
            raise RosbridgeNavigationError(
                f"Navigation is not idle ({self._nav_status}); refusing a competing goal"
            )
        if (self._nav_status_received_at is None
                or now - self._nav_status_received_at > 2.5):
            raise RosbridgeNavigationError("Navigation status heartbeat is stale")
        if (self._base_pose is None or self._base_pose_received_at is None
                or now - self._base_pose_received_at > self.max_pose_age_s):
            raise RosbridgeNavigationError("No fresh map pose immediately before goal submission")
        return self._base_pose

    @staticmethod
    def _require_stationary_since_capture(
        capture_pose: Mapping[str, Any], current_pose: Mapping[str, Any]
    ) -> None:
        if capture_pose.get("frame_id") != "map":
            raise RosbridgeNavigationError("Camera capture pose must be expressed in map")
        try:
            capture_x, capture_y, capture_yaw = (
                float(capture_pose[key]) for key in ("x", "y", "yaw")
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise RosbridgeNavigationError("Camera capture pose snapshot is malformed") from exc
        if not all(math.isfinite(value) for value in (capture_x, capture_y, capture_yaw)):
            raise RosbridgeNavigationError("Camera capture pose snapshot is non-finite")
        translation = math.hypot(current_pose["x"] - capture_x, current_pose["y"] - capture_y)
        rotation = abs(math.atan2(
            math.sin(current_pose["yaw"] - capture_yaw),
            math.cos(current_pose["yaw"] - capture_yaw),
        ))
        if translation > 0.02 or rotation > math.radians(2.0):
            raise RosbridgeNavigationError(
                "Base moved after camera capture; refusing a goal from the old visual measurement"
            )

    def wait_until_ready(self) -> dict[str, Any]:
        """Wait for a fresh map pose and idle navigator before camera capture."""
        deadline = time.monotonic() + self.readiness_timeout_s
        while time.monotonic() < deadline:
            if (self._base_pose is not None and self._nav_status == "IDLE"
                    and self._base_pose_received_at is not None
                    and time.monotonic() - self._base_pose_received_at <= self.max_pose_age_s):
                return self._base_pose
            if self._nav_status in ACTIVE_STATES:
                raise RosbridgeNavigationError(
                    f"Navigation is already active ({self._nav_status}); refusing a competing goal"
                )
            if self._nav_status in {"FAILED", "ARRIVED", "OBSTACLE_AVOIDING"}:
                raise RosbridgeNavigationError(
                    f"Navigation is not idle ({self._nav_status}); refusing a new goal"
                )
            self._receive_one(min(0.2, max(0.01, deadline - time.monotonic())))
        raise RosbridgeNavigationError(
            "Timed out waiting for a fresh /base_pose_map and /nav_status=IDLE"
        )

    def navigate_camera_measurement(
        self,
        *,
        target_camera_measurement: Mapping[str, object],
        camera_frame_id: str,
        T_base_camera: Sequence[Sequence[object]],
        calibration_confirmed: bool,
        base_pose_map_snapshot: Mapping[str, object],
        stand_off_m: float = 0.50,
    ) -> dict[str, Any]:
        """Submit a camera goal tied to the map pose captured with that frame."""
        current_pose = self._require_current_idle_pose()
        self._require_stationary_since_capture(base_pose_map_snapshot, current_pose)
        goal = camera_target_to_map_goal(
            target_camera_measurement=target_camera_measurement,
            camera_frame_id=camera_frame_id,
            T_base_camera=T_base_camera,
            calibration_confirmed=calibration_confirmed,
            base_pose_map=base_pose_map_snapshot,
            max_frame_age_s=self.goal_measurement_max_age_s,
            max_pose_age_s=self.goal_measurement_max_age_s,
            stand_off_m=stand_off_m,
        )
        return self._publish_and_monitor(goal)

    def navigate_id1_measurement(
        self,
        *,
        target_id1_measurement: Mapping[str, object],
        T_base_id1: Sequence[Sequence[object]],
        calibration_confirmed: bool,
        stand_off_m: float = 0.50,
    ) -> dict[str, Any]:
        """Navigate from the existing lift/wrist stereo measurement in ID1 frame."""
        latest_pose = self._require_current_idle_pose()
        snapshot = target_id1_measurement.get("base_pose_map_snapshot")
        if not isinstance(snapshot, Mapping):
            raise RosbridgeNavigationError(
                "Stereo navigation measurement lacks the map-pose snapshot taken before camera capture"
            )
        self._require_stationary_since_capture(snapshot, latest_pose)
        goal = id1_target_to_map_goal(
            target_id1_measurement=target_id1_measurement,
            T_base_id1=T_base_id1,
            calibration_confirmed=calibration_confirmed,
            base_pose_map=snapshot,
            max_frame_age_s=self.goal_measurement_max_age_s,
            max_pose_age_s=self.goal_measurement_max_age_s,
            stand_off_m=stand_off_m,
        )
        return self._publish_and_monitor(goal)

    def _publish_and_monitor(self, goal: Mapping[str, Any]) -> dict[str, Any]:
        publish_goal = {
            "op": "publish",
            "topic": goal["topic"],
            "type": "geometry_msgs/msg/PoseStamped",
            "msg": goal["msg"],
        }
        self._send(publish_goal)
        started = time.monotonic()
        next_refresh = started + self.goal_refresh_s
        active_seen = False
        while time.monotonic() - started < self.goal_timeout_s:
            now = time.monotonic()
            if (self._base_pose_received_at is None
                    or now - self._base_pose_received_at > self.max_pose_age_s):
                raise RosbridgeNavigationError(
                    "Lost fresh /base_pose_map while navigating; stopped goal refresh"
                )
            if (self._nav_status_received_at is None
                    or now - self._nav_status_received_at > 2.5):
                raise RosbridgeNavigationError(
                    "Lost fresh /nav_status heartbeat; stopped goal refresh"
                )
            if self._nav_status not in ACTIVE_STATES | {"IDLE", "ARRIVED", "FAILED"}:
                raise RosbridgeNavigationError(
                    f"Unknown navigation state {self._nav_status!r}; stopped goal refresh"
                )
            if self._nav_status == "ARRIVED":
                return {"status": "ARRIVED", "goal": goal["msg"]}
            if self._nav_status == "FAILED":
                return {"status": "FAILED", "goal": goal["msg"]}
            if self._nav_status in ACTIVE_STATES:
                active_seen = True
            elif self._nav_status == "IDLE" and active_seen:
                return {"status": "CANCELLED", "goal": goal["msg"]}
            if now >= next_refresh:
                self._send(publish_goal)
                next_refresh = now + self.goal_refresh_s
            self._receive_one(0.2)
        raise RosbridgeNavigationError(
            "Navigation exceeded goal_timeout_s; stopped goal refresh so the nav watchdog can halt"
        )
