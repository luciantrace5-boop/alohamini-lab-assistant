"""Shared calibration constants for AlohaMini examples and tests.

Place curated, machine-specific midpoint values here so example scripts
can import a single source of truth.
"""

POSITION_TOLERANCE = 100.0

# Midpoints computed from your calibration file:
# /home/lenovo/.cache/huggingface/lerobot/calibration/robots/alohamini/AlohaMiniRobot.json
# Computed as (range_min + range_max) / 2 for available joints.
JOINT_MIDPOINTS = {
    "shoulder_pan": 1932,
    "shoulder_lift": 2045,
    "elbow_flex": 2011,
    "wrist_flex": 2118,
    # `wrist_yaw` not present in the calibration JSON; keep sensible default.
    "wrist_yaw": 2000,
    "wrist_roll": 2048,
    "gripper": 2626,
}
