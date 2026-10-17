import json
from pathlib import Path
import tempfile
import unittest

from bailian_retriever import RetrievalError, config_status, format_context, load_config, normalize_response


class RetrieverTests(unittest.TestCase):
    def test_source_metadata_can_be_json_string(self):
        body = {"Success": True, "Data": {"Nodes": [
            {"Text": "测量步骤", "Score": 0.8, "Metadata": json.dumps({"doc_name": "实验讲义", "page_number": 2})},
            {"Text": "测量步骤", "Score": 0.7},
            {"Text": "误差分析", "Metadata": {}},
        ]}}
        chunks = normalize_response(body)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["document"], "实验讲义")
        self.assertEqual(chunks[0]["page"], 2)
        self.assertEqual(chunks[1]["citation"], "KB2")

    def test_failure_and_malformed_response_are_not_empty_success(self):
        for body in ({"Success": False}, {"Success": True}, {"Data": {"Nodes": []}}):
            with self.assertRaises(RetrievalError):
                normalize_response(body)
        self.assertEqual(normalize_response({"Success": True, "Data": {"Nodes": []}}), [])

    def test_no_match_does_not_claim_evidence(self):
        self.assertIn("不得编造引用", format_context([]))

    def test_config_does_not_execute_shell(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "knowledge.env"
            path.write_text("WORKSPACE_ID='$(touch never_execute)'\n", encoding="utf-8")
            self.assertEqual(load_config(path)["WORKSPACE_ID"], "$(touch never_execute)")
            self.assertFalse((Path(tmp) / "never_execute").exists())

    def test_config_check_never_discloses_secret(self):
        config = {"ALIBABA_CLOUD_ACCESS_KEY_SECRET": "test_secret_do_not_log"}
        status = config_status(config)
        self.assertFalse(status["configured"])
        self.assertNotIn("test_secret_do_not_log", json.dumps(status))
        config["BAILIAN_ENDPOINT"] = "unknown.example"
        self.assertFalse(config_status(config)["endpoint_allowed"])


if __name__ == "__main__":
    unittest.main()
