#!/usr/bin/env python3
from lab.verbs import force_power_rocker_landmark

cases = [
    ("", "打开", None, "帮我打开光纤光源的POWER开关"),
    ("POWER开关", "打开", "open", "打开POWER开关"),
    ("POWER开关", "关闭", "close", "关闭POWER开关"),
    ("旋钮", "拧", None, "拧一下旋钮"),
]
for t, v, i, u in cases:
    lm, intent = force_power_rocker_landmark(t, verb=v, intent=i, user_text=u)
    print(f"{u!r} -> {lm!r} intent={intent}")
