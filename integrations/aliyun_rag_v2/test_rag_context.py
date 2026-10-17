import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aliyun_rag_v2.rag_context import KnowledgeTurn, isolate_knowledge, knowledge_messages, reference_url
from install_hook import transform


def fixture(query):
    return {"chunks": [{"text": "实验内容", "document": "讲义", "pages": [3], "score": .6,
        "image_urls": ["http://example.oss-cn-hangzhou.aliyuncs.com/page.png?Signature=private"]}]}


class ContextTests(unittest.TestCase):
    def test_images_are_separate_and_not_in_tool_logs(self):
        state = KnowledgeTurn(fixture)
        result = state.retrieve("问题")
        self.assertEqual(result["reference_images"], 1)
        self.assertNotIn("Signature", json.dumps(result))
        messages = [{"role": "user", "content": "问题"}]
        enriched = knowledge_messages(messages, state)
        self.assertEqual(len(messages), 1)
        self.assertEqual(enriched[-1]["content"][-1]["type"], "image_url")

    def test_duplicate_query_cached_and_total_bounded(self):
        state = KnowledgeTurn(fixture)
        first = state.retrieve("a")
        self.assertEqual(state.retrieve("a"), first)
        state.retrieve("b")
        self.assertEqual(state.retrieve("c")["status"], "limit")
        self.assertEqual(state.calls, 2)

    def test_new_turn_has_no_old_evidence(self):
        old = KnowledgeTurn(fixture)
        old.retrieve("a")
        fresh = KnowledgeTurn(fixture)
        self.assertNotEqual(old.turn_id, fresh.turn_id)
        self.assertEqual(fresh.parts, [])
        self.assertEqual(fresh.report["status"], "not_requested")

    def test_failure_does_not_retain_stale_images(self):
        def fail(query):
            if query == "fail":
                raise RuntimeError("secret_should_not_appear")
            return fixture(query)
        state = KnowledgeTurn(fail)
        state.retrieve("a")
        result = state.retrieve("fail")
        self.assertEqual(state.parts, [])
        self.assertNotIn("secret_should_not_appear", str(result))
        self.assertEqual(result["status"], "unavailable")

    def test_knowledge_cannot_execute_batched_motion_or_premature_answer(self):
        envelope = {"say": "抢答", "skills": [{"name": "act"}, {"name": "knowledge", "query": "x"}, {"name": "done"}]}
        clean = isolate_knowledge(envelope)
        self.assertEqual(clean["say"], "")
        self.assertEqual([s["name"] for s in clean["skills"]], ["knowledge"])

    def test_only_known_reference_hosts(self):
        for url in ("http://localhost/a", "file:///secret", "https://evil.com/a", "https://x.aliyuncs.com.evil.com/a"):
            self.assertIsNone(reference_url(url))

    def test_unattached_image_only_pages_are_not_citable(self):
        def pages(query):
            return {"chunks": [{"text": "【文档名】: 讲义", "document": "讲义", "pages": [i],
                "image_urls": [f"https://example.oss-cn-hangzhou.aliyuncs.com/{i}.png"]}
                for i in range(5)]}
        result = KnowledgeTurn(pages).retrieve("问题")
        self.assertEqual(result["reference_images"], 2)
        self.assertEqual(len(result["sources"]), 2)

    def test_disable_switch(self):
        with patch.dict("os.environ", {"LAB_QA_KNOWLEDGE": "0"}):
            self.assertEqual(KnowledgeTurn(fixture).retrieve("a")["status"], "disabled")

    def test_installer_refuses_unknown_source(self):
        with self.assertRaises(ValueError):
            transform("x = 1")


if __name__ == "__main__":
    unittest.main()
