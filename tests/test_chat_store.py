import os
import tempfile
import unittest

from src.chat_store import (
    ChatStore,
    MAX_CONVERSATIONS_PER_SESSION,
    MAX_MESSAGES_PER_CONVERSATION,
)


class TestChatStore(unittest.TestCase):
    def setUp(self):
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self._tmp_dir.name, "chat_store_test.db")
        self.store = ChatStore(db_path=self.db_path)

    def tearDown(self):
        self._tmp_dir.cleanup()

    def test_make_title_truncates_long_questions(self):
        self.assertEqual(ChatStore.make_title("   "), "New Chat")
        self.assertEqual(ChatStore.make_title("What is fever?"), "What is fever?")
        long_q = "a" * 60
        title = ChatStore.make_title(long_q)
        self.assertTrue(title.endswith("..."))
        self.assertEqual(len(title), 48)

    def test_append_turn_creates_and_updates_title(self):
        conv = self.store.create_conversation("sess-1")
        self.assertEqual(conv["title"], "New Chat")

        saved = self.store.append_turn(
            session_id="sess-1",
            conversation_id=conv["id"],
            question="What causes migraine headaches?",
            answer="Multiple triggers can cause migraines.",
            next_topic="What causes migraine headaches?",
        )
        self.assertEqual(saved["title"], "What causes migraine headaches?")

        loaded = self.store.get_conversation("sess-1", conv["id"])
        self.assertIsNotNone(loaded)
        self.assertEqual(len(loaded["messages"]), 2)
        self.assertEqual(loaded["messages"][0]["role"], "user")
        self.assertEqual(loaded["messages"][1]["role"], "assistant")

    def test_conversation_cap_evicts_oldest(self):
        for i in range(MAX_CONVERSATIONS_PER_SESSION + 5):
            self.store.create_conversation("sess-cap", title=f"Chat {i}")

        convs = self.store.list_conversations("sess-cap")
        self.assertEqual(len(convs), MAX_CONVERSATIONS_PER_SESSION)

    def test_message_cap_enforced_per_conversation(self):
        conv = self.store.create_conversation("sess-msg")
        turns = (MAX_MESSAGES_PER_CONVERSATION // 2) + 3
        for i in range(turns):
            self.store.append_turn("sess-msg", conv["id"], f"Q{i}", f"A{i}", f"T{i}")

        loaded = self.store.get_conversation("sess-msg", conv["id"])
        self.assertEqual(len(loaded["messages"]), MAX_MESSAGES_PER_CONVERSATION)

    def test_cross_session_isolation_and_delete(self):
        conv = self.store.create_conversation("owner", title="Private")
        self.assertIsNone(self.store.get_conversation("other", conv["id"]))
        self.assertFalse(self.store.delete_conversation("other", conv["id"]))
        self.assertTrue(self.store.delete_conversation("owner", conv["id"]))
        self.assertIsNone(self.store.get_conversation("owner", conv["id"]))


if __name__ == "__main__":
    unittest.main()
