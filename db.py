"""Local SQLite store for conversation history and the ingest failure log.

Separate from Qdrant on purpose: Qdrant holds vectors + chunk content for retrieval, this
holds small structured records (conversations, messages, failures) that need normal
row-level reads/writes, not similarity search. Single file, one writer, one reader —
sqlite3's stdlib module is all that's needed, no server, no extra dependency.
"""
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    title      TEXT NOT NULL,
    started_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id),
    turn_index      INTEGER NOT NULL,
    question        TEXT NOT NULL,
    answer          TEXT NOT NULL,
    free            INTEGER NOT NULL,
    scope           TEXT,
    top_score       REAL,
    sources_json    TEXT NOT NULL,
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id);

CREATE TABLE IF NOT EXISTS ingest_failures (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path   TEXT NOT NULL,
    error       TEXT NOT NULL,
    occurred_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect():
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with connect() as conn:
        conn.executescript(SCHEMA)


def create_conversation(title: str) -> int:
    with connect() as conn:
        cur = conn.execute(
            "INSERT INTO conversations (title, started_at) VALUES (?, ?)",
            (title[:120], _now()),
        )
        return cur.lastrowid


def save_message(conversation_id: int, turn_index: int, question: str, answer: str,
                  free: bool, scope: str | None, top_score: float, sources: list) -> None:
    with connect() as conn:
        conn.execute(
            """INSERT INTO messages
               (conversation_id, turn_index, question, answer, free, scope, top_score, sources_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (conversation_id, turn_index, question, answer, int(free), scope,
             top_score, json.dumps(sources), _now()),
        )


def clear_history() -> None:
    with connect() as conn:
        conn.execute("DELETE FROM messages")
        conn.execute("DELETE FROM conversations")


def delete_conversation(conversation_id: int) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
        conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))


def list_conversations(limit: int = 50) -> list:
    with connect() as conn:
        rows = conn.execute(
            "SELECT id, title, started_at FROM conversations ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_conversation_messages(conversation_id: int) -> list:
    with connect() as conn:
        rows = conn.execute(
            """SELECT turn_index, question, answer, free, scope, top_score, sources_json
               FROM messages WHERE conversation_id = ? ORDER BY turn_index""",
            (conversation_id,),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["sources"] = json.loads(d.pop("sources_json"))
            d["free"] = bool(d["free"])
            out.append(d)
        return out


def log_ingest_failure(file_path: str, error: str) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO ingest_failures (file_path, error, occurred_at) VALUES (?, ?, ?)",
            (file_path, str(error)[:2000], _now()),
        )


def count_ingest_failures() -> int:
    with connect() as conn:
        return conn.execute("SELECT COUNT(*) FROM ingest_failures").fetchone()[0]


def list_ingest_failures(limit: int = 100) -> list:
    with connect() as conn:
        rows = conn.execute(
            "SELECT file_path, error, occurred_at FROM ingest_failures ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
