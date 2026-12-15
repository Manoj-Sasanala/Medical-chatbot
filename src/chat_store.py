from contextlib import closing
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
import threading
import uuid

MAX_CONVERSATIONS_PER_SESSION = 50
MAX_MESSAGES_PER_CONVERSATION = 100


class ChatStore:
    """Thread-safe SQLite persistence for per-session ChatGPT-style conversations."""

    def __init__(self, db_path: str | None = None):
        resolved = db_path or os.getenv("CHAT_DB_PATH", "data/chat_history.db")
        self.db_path = Path(resolved)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_db(self) -> None:
        with self._lock, closing(self._connect()) as conn, conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    last_topic TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_conv_session_updated
                    ON conversations (session_id, updated_at DESC);

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_msg_conv_id
                    ON messages (conversation_id, id ASC);
                """
            )

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def make_title(question: str) -> str:
        clean = " ".join(question.split())
        return clean[:45] + ("..." if len(clean) > 45 else "") if clean else "New Chat"

    def create_conversation(self, session_id: str, title: str = "New Chat") -> dict:
        conv_id = uuid.uuid4().hex
        now = self._now_iso()
        with self._lock, closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO conversations (id, session_id, title, last_topic, created_at, updated_at)
                VALUES (?, ?, ?, '', ?, ?)
                """,
                (conv_id, session_id, title, now, now),
            )
            # Evict oldest conversations beyond per-session cap
            conn.execute(
                """
                DELETE FROM conversations
                WHERE id IN (
                    SELECT id FROM conversations
                    WHERE session_id = ?
                    ORDER BY updated_at DESC
                    LIMIT -1 OFFSET ?
                )
                """,
                (session_id, MAX_CONVERSATIONS_PER_SESSION),
            )
        return {
            "id": conv_id,
            "title": title,
            "last_topic": "",
            "created_at": now,
            "updated_at": now,
        }

    def list_conversations(self, session_id: str) -> list[dict]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT id, title, updated_at
                FROM conversations
                WHERE session_id = ?
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (session_id, MAX_CONVERSATIONS_PER_SESSION),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_conversation(self, session_id: str, conversation_id: str) -> dict | None:
        with self._lock, closing(self._connect()) as conn:
            conv = conn.execute(
                """
                SELECT id, title, last_topic, created_at, updated_at
                FROM conversations
                WHERE id = ? AND session_id = ?
                """,
                (conversation_id, session_id),
            ).fetchone()
            if not conv:
                return None

            msgs = conn.execute(
                """
                SELECT role, content, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY id ASC
                """,
                (conversation_id,),
            ).fetchall()

        data = dict(conv)
        data["messages"] = [dict(m) for m in msgs]
        return data

    def append_turn(
        self,
        session_id: str,
        conversation_id: str | None,
        question: str,
        answer: str,
        next_topic: str,
    ) -> dict:
        now = self._now_iso()
        with self._lock, closing(self._connect()) as conn, conn:
            conv = None
            if conversation_id:
                conv = conn.execute(
                    "SELECT id, title FROM conversations WHERE id = ? AND session_id = ?",
                    (conversation_id, session_id),
                ).fetchone()

            if not conv:
                conversation_id = uuid.uuid4().hex
                title = self.make_title(question)
                conn.execute(
                    """
                    INSERT INTO conversations (id, session_id, title, last_topic, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (conversation_id, session_id, title, next_topic, now, now),
                )
            else:
                title = self.make_title(question) if conv["title"] == "New Chat" else conv["title"]
                conn.execute(
                    """
                    UPDATE conversations
                    SET title = ?, last_topic = ?, updated_at = ?
                    WHERE id = ? AND session_id = ?
                    """,
                    (title, next_topic, now, conversation_id, session_id),
                )

            conn.execute(
                "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, 'user', ?, ?)",
                (conversation_id, question, now),
            )
            conn.execute(
                "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?, 'assistant', ?, ?)",
                (conversation_id, answer, now),
            )

            # Cap messages per conversation
            conn.execute(
                """
                DELETE FROM messages
                WHERE id IN (
                    SELECT id FROM messages
                    WHERE conversation_id = ?
                    ORDER BY id DESC
                    LIMIT -1 OFFSET ?
                )
                """,
                (conversation_id, MAX_MESSAGES_PER_CONVERSATION),
            )

        return {"conversation_id": conversation_id, "title": title, "updated_at": now}

    def delete_conversation(self, session_id: str, conversation_id: str) -> bool:
        with self._lock, closing(self._connect()) as conn, conn:
            cur = conn.execute(
                "DELETE FROM conversations WHERE id = ? AND session_id = ?",
                (conversation_id, session_id),
            )
        return cur.rowcount > 0
