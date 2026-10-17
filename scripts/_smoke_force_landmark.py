#!/usr/bin/env python3
from lab.verbs import force_power_rocker_landmark

t, _ = force_power_rocker_landmark(
    "红色POWER翘板靠近ON可按区", verb="打开", intent="open", user_text="打开"
)
assert "绿色" not in t, t
t2, _ = force_power_rocker_landmark(
    "红色方形按钮本体中心", verb="打开", intent="open", user_text="平按"
)
assert t2 == "红色方形按钮本体中心"
print("ok", t, "|", t2)
