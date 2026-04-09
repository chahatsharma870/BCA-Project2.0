"""
modules/database.py
-------------------
All SQLite persistence logic for NexusAI.
A single `Database` class wraps every DB operation with proper
connection management and error handling.
"""

from __future__ import annotations

import datetime
import sqlite3
from contextlib import contextmanager
from typing import Generator

from config import AppConfig


class Database:
    """Thread-safe SQLite wrapper for chat history."""

    def __init__(self, path: str = AppConfig.DB_PATH) -> None:
        self.path = path
        self._init()

    # ── Internal helpers ──────────────────────────────────────────

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        """Yield a connection; commit on success, rollback on error."""
        con = sqlite3.connect(self.path, check_same_thread=False)
        try:
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def _init(self) -> None:
        """Create the messages table if it does not exist."""
        with self._connect() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id      INTEGER PRIMARY KEY AUTOINCREMENT,
                    session TEXT    NOT NULL,
                    mode    TEXT    NOT NULL,
                    role    TEXT    NOT NULL,
                    content TEXT    NOT NULL,
                    ts      TEXT    NOT NULL
                )
                """
            )
            # Index for fast session+mode lookups
            con.execute(
                "CREATE INDEX IF NOT EXISTS idx_session_mode ON messages(session, mode)"
            )

    # ── Public API ────────────────────────────────────────────────

    def save(self, session: str, mode: str, role: str, content: str) -> None:
        """Persist a single message to the database."""
        with self._connect() as con:
            con.execute(
                "INSERT INTO messages(session, mode, role, content, ts) VALUES(?,?,?,?,?)",
                (session, mode, role, content, datetime.datetime.now().isoformat()),
            )

    def load(
        self,
        session: str,
        mode: str,
        limit: int = AppConfig.DB_HISTORY_LIMIT,
    ) -> list[tuple[str, str]]:
        """
        Return the last `limit` (role, content) pairs for a session/mode,
        ordered oldest-first (correct for chat display).
        """
        with self._connect() as con:
            rows = con.execute(
                """
                SELECT role, content
                FROM   messages
                WHERE  session = ? AND mode = ?
                ORDER  BY id DESC
                LIMIT  ?
                """,
                (session, mode, limit),
            ).fetchall()
        return list(reversed(rows))

    def to_messages(
        self,
        session: str,
        mode: str,
        limit: int = AppConfig.DB_HISTORY_LIMIT,
    ) -> list[dict[str, str]]:
        """
        Return history as Ollama-compatible message dicts:
        [{"role": "user"|"assistant", "content": "…"}, …]
        """
        return [{"role": r, "content": c} for r, c in self.load(session, mode, limit)]

    def sessions(self) -> list[str]:
        """Return all distinct session IDs, newest first."""
        with self._connect() as con:
            rows = con.execute(
                "SELECT DISTINCT session FROM messages ORDER BY session DESC"
            ).fetchall()
        return [r[0] for r in rows]

    def delete(self, session: str) -> None:
        """Delete all messages for a given session."""
        with self._connect() as con:
            con.execute("DELETE FROM messages WHERE session = ?", (session,))

    # ── Utilities ─────────────────────────────────────────────────

    @staticmethod
    def new_session_id() -> str:
        """Generate a human-readable timestamped session ID."""
        return datetime.datetime.now().strftime("session_%d%b%Y_%H%M%S")
