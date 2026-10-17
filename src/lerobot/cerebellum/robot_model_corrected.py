#!/usr/bin/env python3
"""兼容旧导入名。

真实控制和可视化必须共用 robot_model.py 中按 2026-07-17 实测草图建立的模型，
避免这个历史文件继续保留另一套猜测 DH 参数。
"""

from .robot_model import AlohaMiniRobotModel, DHLink

__all__ = ["AlohaMiniRobotModel", "DHLink"]
