"""
Cerebellum: Classical robot control layer for AlohaMini.

Provides inverse kinematics, visual servoing, hand-eye calibration,
and robot hardware abstraction (simulation + real).
"""

from .robot_model import AlohaMiniRobotModel, DHLink
from .ik_solver import IKSolver
from .camera_model import PinholeCamera, HandEyeCalibration
from .visual_servo import IBVSController
from .robot_interface import SimRobotInterface, RealRobotInterface

__all__ = [
    "AlohaMiniRobotModel",
    "DHLink",
    "IKSolver",
    "PinholeCamera",
    "HandEyeCalibration",
    "IBVSController",
    "SimRobotInterface",
    "RealRobotInterface",
]
