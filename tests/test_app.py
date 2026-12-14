import re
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


class TestMedicalChatbotSecurityAndAPI(unittest.TestCase):
    def setUp(self):
        with app_module._sessions_lock:
            app_module._sessions.clear()
        self.client = TestClient(app_module.app)

    def _extract_csrf(self, html_text: str) -> str:
        match = re.search(r'name="csrf_token"\s+value="([^"]+)"', html_text)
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
        self.assertIn(app_module.SESSION_COOKIE_NAME, res.cookies)
        self._extract_csrf(res.text)

    def test_form_post_requires_valid_csrf_and_isolates_sessions(self):
        # Missing CSRF should be rejected with 403
        res_no_csrf = self.client.post("/", data={"question": "What is fever?"})
        self.assertEqual(res_no_csrf.status_code, 403)

        # User A submits a question with valid CSRF
        home_a = self.client.get("/")
        csrf_a = self._extract_csrf(home_a.text)
        res_a = self.client.post(
            "/",
            data={"question": "What causes seasonal flu?", "csrf_token": csrf_a},
        )
        self.assertEqual(res_a.status_code, 200)
        self.assertIn("What causes seasonal flu?", res_a.text)

        # User B (separate client/session) must not see User A's history
        client_b = TestClient(app_module.app)
        home_b = client_b.get("/")
        self.assertEqual(home_b.status_code, 200)
        self.assertNotIn("What causes seasonal flu?", home_b.text)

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

    def test_api_chat_and_scoped_followup(self):
        res1 = self.client.post("/api/chat", json={"question": "What causes seasonal flu?"})
        self.assertEqual(res1.status_code, 200)
        self.assertEqual(res1.json()["response"], "Mock answer: What causes seasonal flu?")

        res2 = self.client.post(
            "/api/chat",
            json={"question": "common symptoms?", "prior_topic": "seasonal flu"},
        )
        self.assertEqual(res2.status_code, 200)
        self.assertEqual(
            res2.json()["response"],
            "Mock answer: common symptoms? (related topic: seasonal flu)",
        )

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
