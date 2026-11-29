#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import base64
import argparse
import json
import logging
import time
import sys

import cv2
import zmq

from .config_lekiwi import LeKiwiConfig, LeKiwiHostConfig
from .lekiwi import LeKiwi


class LeKiwiHost:
    def __init__(self, config: LeKiwiHostConfig):
        self.zmq_context = zmq.Context()
        self.zmq_cmd_socket = self.zmq_context.socket(zmq.PULL)
        self.zmq_cmd_socket.setsockopt(zmq.CONFLATE, 1)
        self.zmq_cmd_socket.bind(f"tcp://*:{config.port_zmq_cmd}")

        self.zmq_observation_socket = self.zmq_context.socket(zmq.PUSH)
        self.zmq_observation_socket.setsockopt(zmq.CONFLATE, 1)
        self.zmq_observation_socket.bind(f"tcp://*:{config.port_zmq_observations}")

        self.connection_time_s = config.connection_time_s
        self.watchdog_timeout_ms = config.watchdog_timeout_ms
        self.max_loop_freq_hz = config.max_loop_freq_hz

    def disconnect(self):
        self.zmq_observation_socket.close()
        self.zmq_cmd_socket.close()
        self.zmq_context.term()
 

def _stop_base(robot) -> bool:
    try:
        robot.stop_base()
        return True
    except Exception:
        logging.exception("Failed to request base stop")
        return False


def _stop_base_and_lift(robot) -> bool:
    """Attempt both stops; a failed write leaves the watchdog eligible to retry."""
    stopped = True
    lift = getattr(robot, "lift", None)
    if lift is not None and bool(getattr(lift, "enabled", True)):
        try:
            stop_lift = getattr(lift, "stop", None)
            if not callable(stop_lift):
                raise RuntimeError("Lift is enabled but exposes no stop method")
            stop_lift()
        except Exception:
            logging.exception("Failed to request lift stop")
            stopped = False
    return _stop_base(robot) and stopped


def _shutdown_robot_and_host(robot, host) -> None:
    """Request both motion stops before releasing robot and host resources."""
    if robot is not None:
        for attempt in range(3):
            if _stop_base_and_lift(robot):
                break
            if attempt < 2:
                time.sleep(0.1)
        else:
            logging.critical("Base/lift stop requests failed during shutdown")
        try:
            robot.disconnect()
        except Exception:
            logging.exception("Failed to disconnect robot")
    if host is not None:
        try:
            host.disconnect()
        except Exception:
            logging.exception("Failed to disconnect host")


def main():
    parser = argparse.ArgumentParser(description="Run AlohaMini LeKiwi host process")
    parser.add_argument(
        "--robot_model",
        type=str,
        default="alohamini1",
        choices=["alohamini1", "alohamini2", "alohamini2pro", "alohamini2lite"],
        help=(
            "Robot model — drives follower arm profile, base motors, lift motor, and lead screw pitch.\n"
            "  alohamini1   : so-arm-5dof,         base sts3215, lift sts3215, lead=84 mm/rev\n"
            "  alohamini2   : am-follower-6dof,    base sts3215, lift sts3095, lead=131 mm/rev\n"
            "  alohamini2pro: am-follower-6dof-hd, base sts3250, lift sts3095, lead=131 mm/rev\n"
            "  alohamini2lite: am-follower-6dof-lite, base sts3215, lift sts3215, lead=84 mm/rev"
        ),
    )
    arm_mode = parser.add_mutually_exclusive_group()
    arm_mode.add_argument(
        "--no_follower",
        action="store_true",
        help=(
            "Do not connect follower arms. The base remains active, but the lift axis "
            "is also disabled because it shares the right bus with the follower arms. "
            "Use together with --no_leader on the teleoperate side."
        ),
    )
    arm_mode.add_argument(
        "--left_arm_only",
        action="store_true",
        help=(
            "Connect only the left follower arm (and the base) on the left bus; skip the "
            "right bus entirely, leaving the right follower arm and the right-bus lift axis "
            "disconnected. Use when the right bus (ACM0) has no servo response but the left "
            "arm (ACM1) does. Mutually exclusive with --no_follower."
        ),
    )
    args = parser.parse_args()

    robot = None
    host = None
    try:
        logging.info("Configuring LeKiwi")
        robot_config = LeKiwiConfig()
        robot_config.id = "AlohaMiniRobot"
        robot_config.robot_model = args.robot_model
        robot_config.no_follower = args.no_follower
        robot_config.left_arm_only = args.left_arm_only
        if args.left_arm_only:
            logging.info(
                "left_arm_only mode: only the left follower arm and base are active; "
                "the right bus is not created, so the right arm and lift axis stay disconnected."
            )
        elif args.no_follower:
            logging.info(
                "no_follower mode: follower arms and the right-bus lift axis are disabled; "
                "only the base remains active."
            )
        robot = LeKiwi(robot_config)

        logging.info("Connecting AlohaMini")
        robot.connect()

        logging.info("Starting HostAgent")
        host_config = LeKiwiHostConfig()
        host = LeKiwiHost(host_config)

        last_cmd_time = time.monotonic()
        last_base_cmd_time = last_cmd_time
        watchdog_active = False
        base_watchdog_active = False
        last_stop_attempt_time = float("-inf")
        logging.info("Waiting for commands...")

        # Business logic
        start = time.perf_counter()
        duration = 0

        while duration < host.connection_time_s:
            loop_start_time = time.monotonic()
            try:
                msg = host.zmq_cmd_socket.recv_string(zmq.NOBLOCK)
                data = dict(json.loads(msg))
                print(f"[HOST] Received: {data}")   # debug
                _action_sent = robot.send_action(data)
                command_time = time.monotonic()
                last_cmd_time = command_time
                watchdog_active = False
                if any(key in data for key in ("x.vel", "y.vel", "theta.vel")):
                    last_base_cmd_time = command_time
                    base_watchdog_active = False
            except zmq.Again:
                pass
            except Exception as e:
                logging.exception("Message fetching failed: %s", e)

            now = time.monotonic()
            watchdog_expired = now - last_cmd_time > host.watchdog_timeout_ms / 1000
            base_watchdog_expired = now - last_base_cmd_time > host.watchdog_timeout_ms / 1000
            retry_due = now - last_stop_attempt_time >= 0.25
            if watchdog_expired and not watchdog_active and retry_due:
                logging.warning(
                    f"Command not received for more than {host.watchdog_timeout_ms} milliseconds. "
                    "Requesting base and lift stop."
                )
                last_stop_attempt_time = now
                watchdog_active = _stop_base_and_lift(robot)
                base_watchdog_active = watchdog_active
            elif base_watchdog_expired and not base_watchdog_active and retry_due:
                logging.warning(
                    f"Base command not received for more than {host.watchdog_timeout_ms} milliseconds. "
                    "Requesting base stop."
                )
                last_stop_attempt_time = now
                base_watchdog_active = _stop_base(robot)

            # Watchdog cancellation runs first so an expired command cannot restart.
            try:
                robot.lift.update()
            except Exception:
                logging.exception("Lift target update failed; stop requested")

            last_observation = robot.get_observation()

            # Encode ndarrays to base64 strings
            for cam_key, _ in robot.cameras.items():
                ret, buffer = cv2.imencode(
                    ".jpg", last_observation[cam_key], [int(cv2.IMWRITE_JPEG_QUALITY), 90]
                )
                if ret:
                    last_observation[cam_key] = base64.b64encode(buffer).decode("utf-8")
                else:
                    last_observation[cam_key] = ""

            # Send the observation to the remote agent
            try:
                host.zmq_observation_socket.send_string(json.dumps(last_observation), flags=zmq.NOBLOCK)
            except zmq.Again:
                logging.info("Dropping observation, no client connected")

            # Ensure a short sleep to avoid overloading the CPU.
            elapsed = time.monotonic() - loop_start_time

            time.sleep(max(1 / host.max_loop_freq_hz - elapsed, 0))
            duration = time.perf_counter() - start
        print("Cycle time reached.")

    except KeyboardInterrupt:
        print("Keyboard interrupt received. Exiting...")
    finally:
        print("Shutting down AlohaMini Host.")
        _shutdown_robot_and_host(robot, host)

    logging.info("Finished AlohaMini cleanly")


if __name__ == "__main__":
    main()
