"""
SQLite-backed chat history. Messages older than 24 hours are auto-purged.
"""

import sqlite3
import time
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "chat_history.db"
TTL = 86400  # 24 hours in seconds


def _conn() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("""
        CREATE TABLE IF NOT EXISTS chat_history (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT    NOT NULL,
            role       TEXT    NOT NULL,
            content    TEXT    NOT NULL,
            created_at REAL    NOT NULL
        )
    """)
    con.execute("CREATE INDEX IF NOT EXISTS idx_session ON chat_history(session_id, created_at)")
    con.commit()
    return con


def _purge_old(con: sqlite3.Connection) -> None:
    con.execute("DELETE FROM chat_history WHERE created_at < ?", (time.time() - TTL,))
    con.commit()


def save_message(session_id: str, role: str, content: str) -> None:
    with _conn() as con:
        _purge_old(con)
        con.execute(
            "INSERT INTO chat_history (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (session_id, role, content, time.time()),
        )
        con.commit()


def get_history(session_id: str) -> list[dict]:
    with _conn() as con:
        _purge_old(con)
        rows = con.execute(
            "SELECT role, content, created_at FROM chat_history WHERE session_id = ? ORDER BY created_at",
            (session_id,),
        ).fetchall()
    return [{"role": r["role"], "content": r["content"], "created_at": r["created_at"]} for r in rows]


def clear_history(session_id: str) -> None:
    with _conn() as con:
        con.execute("DELETE FROM chat_history WHERE session_id = ?", (session_id,))
        con.commit()
