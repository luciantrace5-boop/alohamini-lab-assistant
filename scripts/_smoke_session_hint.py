#!/usr/bin/env python3
from lab_qa_agent import LabQaAgent, _session_state_hint

a = LabQaAgent.__new__(LabQaAgent)
a.observe_ready = False
a.observe_parent = ""
a.last_observe_error = "观察位运动/复核失败（returncode=1）"
a.detections = {
    "光纤光源": {
        "found": True,
        "camera": "lift",
        "side": "中间",
        "pixel_center": [298.0, 230.0],
    }
}
text = _session_state_hint(a)
assert "曾找到" in text
assert "没找到过" in text or "禁止说" in text
print(text)
print("ok")
