import json
import unittest
from knowledge_search import SearchError, make_request, normalize, status


class SearchTests(unittest.TestCase):
    def test_published_service_payload(self):
        config = dict(DASHSCOPE_API_KEY="fake", BAILIAN_WORKSPACE_ID="llm-test", BAILIAN_AGENT_ID="aid-test")
        request = make_request(config, "这个旋钮有什么用？")
        self.assertEqual(json.loads(request.data), {"agent_id": "aid-test", "query": "这个旋钮有什么用？"})
        self.assertTrue(request.full_url.startswith("https://llm-test.cn-beijing.maas.aliyuncs.com/"))

    def test_missing_and_unsafe_workspace(self):
        self.assertFalse(status({})["configured"])
        config = dict(DASHSCOPE_API_KEY="secret", BAILIAN_WORKSPACE_ID="evil/host", BAILIAN_AGENT_ID="aid-test")
        with self.assertRaises(SearchError):
            make_request(config, "test")
        self.assertNotIn("secret", json.dumps(status(config)))

    def test_business_error_is_not_empty_success(self):
        for body in ({"success": False}, {"success": True, "data": {}}, {}):
            with self.assertRaises(SearchError):
                normalize(body)

    def test_sources_preserved(self):
        result = normalize({"success": True, "data": {"nodes": [{"text": "正文", "score": .7,
            "metadata": {"doc_name": "实验讲义.pdf", "page_number": [2, 3], "image_url": ["https://example.com/image"]}}]}})
        self.assertEqual(result["chunks"][0]["pages"], [2, 3])
        self.assertEqual(result["chunks"][0]["document"], "实验讲义.pdf")

    def test_empty_retrieval(self):
        self.assertEqual(normalize({"success": True, "data": {"nodes": []}})["matches"], 0)


if __name__ == "__main__":
    unittest.main()
