#!/usr/bin/env python3
from test_analytic_ibvs import LeftArmInterface
from lab.verbs import _step_close_gripper

assert hasattr(LeftArmInterface, "set_joint_position")
assert hasattr(LeftArmInterface, "get_joint_position")
print("ok", _step_close_gripper.__name__)
