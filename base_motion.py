"""Semantic base-motion adapter shared by vision skills.

Vision code requests a semantic turn (left/right). This module owns the low-level
mapping to LeKiwi's signed yaw command so perception does not encode motor signs.
The LeKiwi adapter remains locked until physical direction mappings are confirmed.
"""
from __future__ import annotations

import os
from typing import Any, Literal, Protocol

TurnDirection = Literal["turn_left", "turn_right"]


class BaseController(Protocol):
    def validate_turn_mapping(self) -> None: ...

    def turn(self, direction: TurnDirection, degrees: float, *, manage_host: bool = False) -> dict[str, Any]: ...

    def turn_signed(self, delta_deg: float, *, manage_host: bool = False) -> dict[str, Any]: ...

    def forward(self, distance_m: float, *, speed_mps: float | None = None) -> dict[str, Any]: ...


class LeKiwiBaseController:
    """Thin adapter over the existing bounded LeKiwi command helpers."""

    def validate_turn_mapping(self) -> None:
        confirmed = os.environ.get("CHASSIS_YAW_MAPPING_CONFIRMED", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        if not confirmed:
            raise RuntimeError(
                "CHASSIS_YAW_MAPPING_CONFIRMED is not enabled; refusing to start the base host "
                "or send a turn until physical left/right mapping is confirmed."
            )
        try:
            left_sign = int(os.environ.get("CHASSIS_YAW_LEFT_SIGN", ""))
        except ValueError as exc:
            raise RuntimeError(
                "Set CHASSIS_YAW_LEFT_SIGN explicitly to 1 or -1 after physical calibration."
            ) from exc
        if left_sign not in {-1, 1}:
            raise ValueError("CHASSIS_YAW_LEFT_SIGN must be -1 or 1")

    def turn(
        self,
        direction: TurnDirection,
        degrees: float,
        *,
        manage_host: bool = False,
    ) -> dict[str, Any]:
        direction = str(direction)
        if direction not in {"turn_left", "turn_right"}:
            raise ValueError(f"unknown semantic turn direction: {direction!r}")
        magnitude = abs(float(degrees))
        if magnitude == 0:
            return {"ok": True, "skipped": True, "decision": direction, "delta_deg": 0.0}
        self.validate_turn_mapping()
        signed_delta = magnitude * (1 if direction == "turn_left" else -1)

        from chassis_yaw import chassis_yaw

        result = chassis_yaw(signed_delta, manage_lekiwi=manage_host)
        if result.get("ok") is not True:
            raise RuntimeError(
                "底盘偏航未能确认全部停止帧已发送；当前底盘状态不确定，停止后续视觉运动。"
            )
        return {**result, "decision": direction, "requested_degrees": magnitude}

    def turn_signed(self, delta_deg: float, *, manage_host: bool = False) -> dict[str, Any]:
        delta = float(delta_deg)
        direction: TurnDirection = "turn_left" if delta >= 0 else "turn_right"
        return self.turn(direction, abs(delta), manage_host=manage_host)

    def forward(
        self,
        distance_m: float,
        *,
        speed_mps: float | None = None,
    ) -> dict[str, Any]:
        from chassis_forward import chassis_forward

        result = chassis_forward(distance_m, speed_mps=speed_mps)
        if result.get("ok") is not True:
            raise RuntimeError(
                "底盘前进未能确认全部停止帧已发送；当前底盘状态不确定，停止后续视觉运动。"
            )
        return result


BASE_CONTROLLER: BaseController = LeKiwiBaseController()
