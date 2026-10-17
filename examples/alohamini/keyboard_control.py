#!/usr/bin/env python3
import argparse
import json
import math
import select
import sys
import termios
import time
import tty
from dataclasses import dataclass

import zmq
from wave import WaveController


@dataclass
class KeyState:
    forward: bool = False
    backward: bool = False
    rotate_left: bool = False
    rotate_right: bool = False
    lift_up: bool = False
    lift_down: bool = False
    wave: bool = False
    stop: bool = False
    quit: bool = False


DEFAULT_FORWARD_SPEED = 0.12
DEFAULT_ROTATE_SPEED = 40.0
DEFAULT_LIFT_STEP_MM = 50.0
BASE_FREQ_HZ = 15


def setup_terminal():
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    tty_settings = termios.tcgetattr(fd)
    tty_settings[3] = tty_settings[3] & ~(termios.ICANON | termios.ECHO)
    termios.tcsetattr(fd, termios.TCSADRAIN, tty_settings)
    return old_settings


def restore_terminal(old_settings):
    fd = sys.stdin.fileno()
    termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


class AlohaMiniKeyboardClient:
    def __init__(self, remote_ip: str, cmd_port: int, obs_port: int, speed: float, rot_speed: float, lift_step: float):
        self.remote_ip = remote_ip
        self.cmd_port = cmd_port
        self.obs_port = obs_port
        self.speed = speed
        self.rot_speed = rot_speed
        self.lift_step = lift_step
        self.last_state: dict[str, float] = {}
        self.current_lift_target: float | None = None
        self.wave = WaveController()
        self.start_time = time.monotonic()

        context = zmq.Context()
        self.cmd_socket = context.socket(zmq.PUSH)
        self.cmd_socket.connect(f"tcp://{remote_ip}:{cmd_port}")
        self.obs_socket = context.socket(zmq.PULL)
        self.obs_socket.connect(f"tcp://{remote_ip}:{obs_port}")
        self.poller = zmq.Poller()
        self.poller.register(self.obs_socket, zmq.POLLIN)

    def poll_observation(self, timeout_ms: int = 5) -> None:
        socks = dict(self.poller.poll(timeout_ms))
        if self.obs_socket not in socks:
            return
        last_msg = None
        while True:
            try:
                msg = self.obs_socket.recv_string(zmq.NOBLOCK)
                last_msg = msg
            except zmq.Again:
                break
        if last_msg is None:
            return
        try:
            obs = json.loads(last_msg)
        except json.JSONDecodeError:
            return
        for key, value in obs.items():
            if isinstance(value, (int, float)):
                self.last_state[key] = float(value)

    def get_state(self, key: str, default: float = 0.0) -> float:
        return float(self.last_state.get(key, default))

    @staticmethod
    def _step_toward(current: float, target: float, max_delta: float = 100.0) -> float:
        delta = target - current
        if abs(delta) <= max_delta:
            return target
        return current + math.copysign(max_delta, delta)

    def send_action(self, action: dict[str, float]) -> None:
        self.cmd_socket.send_string(json.dumps(action))

    def build_action(self, keys: KeyState) -> dict[str, float]:
        if self.current_lift_target is None:
            self.current_lift_target = self.get_state("lift_axis.height_mm", 0.0)

        if keys.lift_up:
            self.current_lift_target = self.get_state("lift_axis.height_mm", self.current_lift_target) + self.lift_step
        elif keys.lift_down:
            self.current_lift_target = self.get_state("lift_axis.height_mm", self.current_lift_target) - self.lift_step

        if self.current_lift_target is None:
            self.current_lift_target = 0.0
        try:
            self.current_lift_target = max(0.0, float(self.current_lift_target))
        except Exception:
            self.current_lift_target = 0.0

        action: dict[str, float] = {
            "x.vel": 0.0,
            "y.vel": 0.0,
            "theta.vel": 0.0,
            "lift_axis.height_mm": self.current_lift_target,
        }

        if keys.forward:
            action["x.vel"] = self.speed
        elif keys.backward:
            action["x.vel"] = -self.speed

        if keys.rotate_left:
            action["theta.vel"] = self.rot_speed
        elif keys.rotate_right:
            action["theta.vel"] = -self.rot_speed

        # wave controller handles its own progression; fetch targets when active
        if self.wave.active:
            wave_targets = self.wave.update(self.last_state)
            action.update(wave_targets)

        return action

    # wave progression handled by WaveController

    def print_status(self, keys: KeyState) -> None:
        status = [f"x={self.get_state('x.vel', 0.0):.2f}", f"theta={self.get_state('theta.vel', 0.0):.1f}", f"lift={self.get_state('lift_axis.height_mm', 0.0):.1f}mm"]
        status.append(f"wave={'on' if self.wave.active else 'off'}")
        print("[CMD] ", status, "keys=", end="")
        parts = []
        if keys.forward: parts.append("W")
        if keys.backward: parts.append("S")
        if keys.rotate_left: parts.append("A")
        if keys.rotate_right: parts.append("D")
        if keys.lift_up: parts.append("U")
        if keys.lift_down: parts.append("J")
        if keys.wave: parts.append("H")
        print("+".join(parts) if parts else "idle", end="\r", flush=True)


def print_help():
    print("\nAlohaMini local keyboard client")
    print("--------------------------------")
    print("w/s : base forward/back (x axis)")
    print("a/d : base rotate left/right")
    print("u/j : lift up/down by 50 mm")
    print("h   : start left-hand wave gesture")
    print("SPACE: stop base movement")
    print("q   : quit")
    print("p   : print current observation state")
    print("--------------------------------")


def read_key(timeout: float = 0.1) -> str | None:
    dr, _, _ = select.select([sys.stdin], [], [], timeout)
    if not dr:
        return None
    ch = sys.stdin.read(1)
    return ch


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyboard client for local AlohaMini Host")
    parser.add_argument("--remote_ip", default="127.0.0.1", help="AlohaMini host IP")
    parser.add_argument("--cmd_port", type=int, default=5555, help="ZMQ command port")
    parser.add_argument("--obs_port", type=int, default=5556, help="ZMQ observation port")
    parser.add_argument("--speed", type=float, default=DEFAULT_FORWARD_SPEED, help="Forward/back speed (m/s)")
    parser.add_argument("--rot_speed", type=float, default=DEFAULT_ROTATE_SPEED, help="Rotation speed (deg/s)")
    parser.add_argument("--lift_step", type=float, default=DEFAULT_LIFT_STEP_MM, help="Lift step size in mm")
    args = parser.parse_args()

    client = AlohaMiniKeyboardClient(
        remote_ip=args.remote_ip,
        cmd_port=args.cmd_port,
        obs_port=args.obs_port,
        speed=args.speed,
        rot_speed=args.rot_speed,
        lift_step=args.lift_step,
    )

    print_help()
    print("Press keys in this terminal window.")
    old_settings = setup_terminal()
    keys = KeyState()
    last_print = 0.0

    try:
        while True:
            client.poll_observation(timeout_ms=10)
            key = read_key(1.0 / BASE_FREQ_HZ)
            if key is not None:
                if key in ("q", "Q"):
                    break
                if key in ("w", "W"):
                    keys.forward = True
                    keys.backward = False
                elif key in ("s", "S"):
                    keys.backward = True
                    keys.forward = False
                elif key in ("a", "A"):
                    keys.rotate_left = True
                    keys.rotate_right = False
                elif key in ("d", "D"):
                    keys.rotate_right = True
                    keys.rotate_left = False
                elif key in ("u", "U"):
                    keys.lift_up = True
                    keys.lift_down = False
                elif key in ("j", "J"):
                    keys.lift_down = True
                    keys.lift_up = False
                elif key in ("h", "H"):
                    keys.wave = True
                    origin = {
                        "arm_left_shoulder_pan.pos": client.get_state("arm_left_shoulder_pan.pos", 0.0),
                        "arm_left_shoulder_lift.pos": client.get_state("arm_left_shoulder_lift.pos", 0.0),
                        "arm_left_elbow_flex.pos": client.get_state("arm_left_elbow_flex.pos", 0.0),
                        "arm_left_wrist_flex.pos": client.get_state("arm_left_wrist_flex.pos", 0.0),
                        "arm_left_wrist_yaw.pos": client.get_state("arm_left_wrist_yaw.pos", 0.0),
                        "arm_left_wrist_roll.pos": client.get_state("arm_left_wrist_roll.pos", 0.0),
                    }
                    client.wave.start(origin)
                elif key == " ":
                    keys = KeyState()
                elif key in ("p", "P"):
                    print("\nLatest state:")
                    for k, v in sorted(client.last_state.items()):
                        print(f"  {k}: {v}")
                    print_help()
                else:
                    keys = KeyState()
            else:
                keys.lift_up = False
                keys.lift_down = False

            action = client.build_action(keys)
            client.send_action(action)

            now = time.monotonic()
            if now - last_print >= 0.5:
                client.print_status(keys)
                last_print = now
    finally:
        restore_terminal(old_settings)
        print("\nExiting keyboard client.")


if __name__ == "__main__":
    main()
