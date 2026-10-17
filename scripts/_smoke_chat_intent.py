#!/usr/bin/env python3
from lab_qa_agent import LabChatSession, user_wants_act

cases = [
    ("帮我找一下光纤光源", False),
    ("帮我找光纤光源的开关", False),
    ("你帮我把光纤光源的开关打开吧", True),
    ("帮我打开POWER", True),
    ("打开吧", True),
]
for text, expect in cases:
    got = user_wants_act(text)
    assert got is expect, (text, got, expect)
print("intent_ok", LabChatSession.__name__)
