#!/usr/bin/env python3
from raise_and_wave_left_arm import LeftArmInterface
from test_analytic_ibvs import LEFT_ARM_PORT

arm = LeftArmInterface(LEFT_ARM_PORT)
arm.connect()
arm.disconnect()
print("torque_released")
