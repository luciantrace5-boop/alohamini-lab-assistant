#!/usr/bin/env python3
from lab.verbs import force_power_rocker_landmark, _is_power_rocker_task, _is_flat_button_task

# 笼统「光源打开开关」不再强制翘板
t1, i1 = force_power_rocker_landmark(
    "光源开关", verb="打开", intent="open", user_text="我现在有一个光源，帮我打开开关"
)
assert not _is_power_rocker_task("我现在有一个光源，帮我打开开关")
assert t1 == "光源开关", t1

# 明确平按：保留中心地标
t2, _ = force_power_rocker_landmark(
    "光源开关按钮本体中心",
    verb="打开",
    intent="open",
    user_text="平的开关，按中间",
)
assert _is_flat_button_task("平的开关，按中间")
assert "本体中心" in t2

# 明确翘板仍强制
t3, i3 = force_power_rocker_landmark(
    "开关", verb="打开", intent="open", user_text="打开光纤光源绿色POWER翘板"
)
assert _is_power_rocker_task("打开光纤光源绿色POWER翘板")
assert "翘板" in t3 and "ON" in t3.upper()
assert i3 == "open"
print("ok")
