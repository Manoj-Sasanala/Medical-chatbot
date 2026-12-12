import sys
import types
import unittest

from fastapi.testclient import TestClient

# Stub src.helper so route tests run without external Pinecone/DeepSeek keys
mock_helper = types.ModuleType("src.helper")
mock_helper.download_hugging_face_embeddings = lambda: "mock-embeddings"
mock_helper.search_query = lambda query, embeddings: []
mock_helper.generate_response = lambda query, results: f"Mock answer: {query}"
sys.modules["src.helper"] = mock_helper

import app as app_module  # noqa: E402


class TestMedicalChatbotAPI(unittest.TestCase):
    def setUp(self):
        app_module.chat_history.clear()
        app_module.last_topic = ""
        self.client = TestClient(app_module.app)

    def test_health_endpoint(self):
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json(), {"status": "ok"})

    def test_home_page_renders(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn("Medical Chatbot", res.text)

    def test_api_chat_rejects_empty_question(self):
        res = self.client.post("/api/chat", json={"question": ""})
        self.assertEqual(res.status_code, 422)

    def test_api_chat_and_followup_memory(self):
        res1 = self.client.post("/api/chat", json={"question": "What causes seasonal flu?"})
        self.assertEqual(res1.status_code, 200)
        self.assertEqual(
            res1.json()["response"],
            "Mock answer: What causes seasonal flu?",
        )

        res2 = self.client.post("/api/chat", json={"question": "common symptoms?"})
        self.assertEqual(res2.status_code, 200)
        self.assertEqual(
            res2.json()["response"],
            "Mock answer: common symptoms? about What causes seasonal flu?",
        )


if __name__ == "__main__":
    unittest.main()
