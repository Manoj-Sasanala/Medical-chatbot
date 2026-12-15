import os
import re
import sys
import tempfile
import types
import unittest

from fastapi.testclient import TestClient

# Stub src.helper so route tests run without external Pinecone/DeepSeek keys
mock_helper = types.ModuleType("src.helper")
mock_helper.download_hugging_face_embeddings = lambda: "mock-embeddings"
mock_helper.search_query = lambda query, embeddings: []
mock_helper.generate_response = lambda query, results: f"Mock answer: {query}"
sys.modules["src.helper"] = mock_helper

from src.chat_store import ChatStore  # noqa: E402
import app as app_module  # noqa: E402


class TestMedicalChatbotSecurityAndChatHistory(unittest.TestCase):
    def setUp(self):
        self._tmp_dir = tempfile.TemporaryDirectory()
        self._db_path = os.path.join(self._tmp_dir.name, "test_chat.db")
        app_module.chat_store = ChatStore(db_path=self._db_path)
        self.client = TestClient(app_module.app)

    def tearDown(self):
        self._tmp_dir.cleanup()

    def _extract_csrf(self, html_text: str) -> str:
        match = re.search(r'name="csrf_token"[^>]*value="([^"]+)"', html_text)
        self.assertIsNotNone(match, "CSRF token hidden input missing from HTML form")
        return match.group(1)

    def test_health_endpoint_and_security_headers(self):
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json(), {"status": "ok"})
        self.assertEqual(res.headers.get("x-content-type-options"), "nosniff")
        self.assertEqual(res.headers.get("x-frame-options"), "DENY")
        self.assertEqual(res.headers.get("referrer-policy"), "no-referrer")
        self.assertIn("default-src 'self'", res.headers.get("content-security-policy", ""))

    def test_home_page_renders_and_sets_session_cookie(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn("Medical Chatbot", res.text)
        self.assertIn("New Chat", res.text)
        self.assertIn(app_module.SESSION_COOKIE_NAME, res.cookies)
        self._extract_csrf(res.text)

    def test_form_post_requires_valid_csrf_and_persists_per_session(self):
        res_no_csrf = self.client.post("/", data={"question": "What is fever?"})
        self.assertEqual(res_no_csrf.status_code, 403)

        home_a = self.client.get("/")
        csrf_a = self._extract_csrf(home_a.text)
        res_a = self.client.post(
            "/",
            data={"question": "What causes seasonal flu?", "csrf_token": csrf_a},
        )
        self.assertEqual(res_a.status_code, 200)
        self.assertIn("What causes seasonal flu?", res_a.text)

        # Refreshing home still shows User A's saved conversation
        refresh_a = self.client.get("/")
        self.assertIn("What causes seasonal flu?", refresh_a.text)

        # User B (separate client/session) cannot see User A's saved history
        client_b = TestClient(app_module.app)
        home_b = client_b.get("/")
        self.assertEqual(home_b.status_code, 200)
        self.assertNotIn("What causes seasonal flu?", home_b.text)

    def test_conversation_crud_and_session_isolation(self):
        home = self.client.get("/")
        csrf = self._extract_csrf(home.text)

        # Create a new conversation
        create_res = self.client.post("/api/conversations", headers={"X-CSRF-Token": csrf})
        self.assertEqual(create_res.status_code, 200)
        conv_id = create_res.json()["conversation"]["id"]

        # Send a message in that conversation via /api/chat
        chat_res = self.client.post(
            "/api/chat",
            json={"question": "What is asthma?", "conversation_id": conv_id},
        )
        self.assertEqual(chat_res.status_code, 200)
        self.assertEqual(chat_res.json()["conversation_id"], conv_id)
        self.assertEqual(chat_res.json()["title"], "What is asthma?")

        # Follow-up short question uses conversation's saved last_topic
        followup_res = self.client.post(
            "/api/chat",
            json={"question": "symptoms?", "conversation_id": conv_id},
        )
        self.assertEqual(followup_res.status_code, 200)
        self.assertEqual(
            followup_res.json()["response"],
            "Mock answer: symptoms? (related topic: What is asthma?)",
        )

        # Verify saved messages can be fetched
        get_res = self.client.get(f"/api/conversations/{conv_id}")
        self.assertEqual(get_res.status_code, 200)
        self.assertEqual(len(get_res.json()["conversation"]["messages"]), 4)

        # Another session cannot read or delete User A's conversation
        client_b = TestClient(app_module.app)
        home_b = client_b.get("/")
        csrf_b = self._extract_csrf(home_b.text)
        self.assertEqual(client_b.get(f"/api/conversations/{conv_id}").status_code, 404)
        self.assertEqual(
            client_b.delete(f"/api/conversations/{conv_id}", headers={"X-CSRF-Token": csrf_b}).status_code,
            404,
        )

        # Owner can delete conversation
        del_res = self.client.delete(f"/api/conversations/{conv_id}", headers={"X-CSRF-Token": csrf})
        self.assertEqual(del_res.status_code, 200)
        self.assertEqual(self.client.get(f"/api/conversations/{conv_id}").status_code, 404)

    def test_api_chat_validation_bounds_and_no_payload_echo(self):
        for payload in (
            {"question": ""},
            {"question": "   \t\n  "},
            {"question": "What is flu?", "unexpected": "field"},
        ):
            res = self.client.post("/api/chat", json=payload)
            self.assertEqual(res.status_code, 422)

        oversized = "a" * (app_module.MAX_QUESTION_LEN + 1)
        res_long = self.client.post("/api/chat", json={"question": oversized})
        self.assertEqual(res_long.status_code, 422)
        self.assertNotIn(oversized, res_long.text)

    def test_backend_error_does_not_leak_secrets(self):
        failing_client = TestClient(app_module.app, raise_server_exceptions=False)
        original = app_module.generate_response
        try:
            def boom(query, results):
                raise RuntimeError("Upstream error with sk-secret-key-999")

            app_module.generate_response = boom
            res = failing_client.post("/api/chat", json={"question": "What is flu?"})
            self.assertEqual(res.status_code, 503)
            self.assertNotIn("sk-secret-key-999", res.text)
            self.assertNotIn("Traceback", res.text)
        finally:
            app_module.generate_response = original


if __name__ == "__main__":
    unittest.main()
