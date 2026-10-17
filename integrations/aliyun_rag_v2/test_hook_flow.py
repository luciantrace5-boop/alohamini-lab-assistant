"""Exercise actual patched scheduler functions in a hardware-free namespace."""
import ast
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import time
from types import MethodType, SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aliyun_rag_v2.rag_context import KnowledgeTurn, isolate_knowledge, knowledge_messages
from install_hook import transform


class HookFlowTests(unittest.TestCase):
    def test_actual_scheduler_retrieves_then_answers_without_hardware(self):
        base = Path(__file__).parent
        target = base / "integration_work/lab_qa_agent_current.py"
        if not target.exists():
            target = base.parents[1] / "lab_qa_agent.py"
        source = target.read_text(encoding="utf-8")
        if "from integrations.aliyun_rag_v2.rag_context import" not in source:
            source = transform(source)
        tree = ast.parse(source)
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in
                     {"handle_utterance", "_scheduler_user_message", "_strip_prior_live_images"}]
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "LabQaAgent")
        run_skill = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "run_skill")
        calls = []
        def fake_chat(messages):
            calls.append(messages)
            if len(calls) % 2:
                return {"say": "不可抢答", "skills": [{"name": "knowledge", "query": "实验原理"}, {"name": "act"}]}
            self.assertTrue(any(part.get("type") == "image_url" for part in messages[-1]["content"]))
            return {"say": "依据本轮讲义解释。", "skills": [{"name": "done"}]}
        def make_state():
            return KnowledgeTurn(lambda query: {"chunks": [{"text": "正文", "document": "讲义", "pages": [1],
                "image_urls": ["https://example.oss-cn-hangzhou.aliyuncs.com/a.png"]}]})
        scope = {"json": json, "sys": sys, "time": time, "os": os,
                 "KnowledgeTurn": make_state, "knowledge_messages": knowledge_messages,
                 "isolate_knowledge": isolate_knowledge, "SYSTEM_PROMPT": "test",
                 "MAX_TURNS": 4, "AUTO_LIVE_VIEWS": False, "_chat": fake_chat,
                 "user_wants_act": lambda text: False, "say_asks_user": lambda text: False,
                 "_skill_followup_hint": lambda text: "", "_session_state_hint": lambda agent: ""}
        future = ast.parse("from __future__ import annotations").body
        exec(compile(ast.Module(body=future + functions + [run_skill], type_ignores=[]), "<isolated-hook>", "exec"), scope)
        agent = SimpleNamespace(frames={}, pending_images=[], begin_user_turn=lambda *a, **k: None)
        agent.run_skill = MethodType(scope["run_skill"], agent)
        events = []
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            result = scope["handle_utterance"](agent, "原理是什么", event_sink=events)
        self.assertEqual(result, ["依据本轮讲义解释。"])
        self.assertEqual([e["skill"]["name"] for e in events if e["kind"] == "skill"], ["knowledge", "done"])
        old_id = agent.knowledge_state.turn_id
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            scope["handle_utterance"](agent, "另一个实验呢", keep_context=True)
        self.assertNotEqual(old_id, agent.knowledge_state.turn_id)


if __name__ == "__main__":
    unittest.main()
