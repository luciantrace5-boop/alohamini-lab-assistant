#!/usr/bin/env python3
import numpy as np
from raise_and_wave_left_arm import LeftArmInterface
from test_analytic_ibvs import JOINT_NAMES, LEFT_ARM_PORT

arm = LeftArmInterface(LEFT_ARM_PORT)
arm.connect()
try:
    q = np.asarray(arm.get_joint_positions(), dtype=float).reshape(-1)
    print("port", LEFT_ARM_PORT)
    print("names", list(JOINT_NAMES))
    for name, deg in zip(JOINT_NAMES, q):
        print(f"  {name}: {deg:.3f} deg")
    # model order: gripper is last index 6
    grip_name = None
    for n in JOINT_NAMES:
        if "grip" in n.lower():
            grip_name = n
            break
    if grip_name is None:
        grip_name = JOINT_NAMES[-1]
    grip_i = list(JOINT_NAMES).index(grip_name)
    grip_deg = float(q[grip_i])
    grip_rad = np.radians(grip_deg)
    L = 0.090
    lateral_m = abs(grip_rad) * L
    print("---")
    print(f"gripper_name={grip_name} idx={grip_i}")
    print(f"gripper_deg={grip_deg:.4f}")
    print(f"gripper_rad={grip_rad:.6f}")
    print(f"L_m={L}")
    print(f"lateral_mm=|rad|*L*1000={lateral_m*1000:.2f}")
    print(f"CLAW_RIGHT_TIP_Y_EE_M suggestion (right=-Y): {-lateral_m:.6f}")
finally:
    arm.disconnect()
    print("disconnected")
