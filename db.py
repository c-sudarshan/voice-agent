"""SQLite storage: users, and every question and answer (kept per user)."""
import os
import sqlite3
from contextlib import contextmanager

import config


class DuplicateUser(Exception):
    """Raised when a username already exists."""


@contextmanager
def _conn():
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    os.makedirs(os.path.dirname(config.DB_PATH) or ".", exist_ok=True)
    with _conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS interactions (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at  TEXT NOT NULL DEFAULT (datetime('now')),
                source      TEXT NOT NULL,          -- 'audio' or 'text'
                language    TEXT,
                transcript  TEXT NOT NULL,
                answer      TEXT,
                stt_ms      INTEGER,
                llm_ms      INTEGER,
                error       TEXT
            )
            """
        )
        # Upgrade older databases: user 0 is the admin, so existing history becomes the admin's.
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(interactions)")}
        if "user_id" not in columns:
            conn.execute("ALTER TABLE interactions ADD COLUMN user_id INTEGER NOT NULL DEFAULT 0")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_interactions_user ON interactions (user_id, id)")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                username      TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                created_at    TEXT NOT NULL DEFAULT (datetime('now'))
            )
            """
        )


# ---------- history (always scoped to one user) ----------

def save_interaction(*, user_id, source, transcript, answer=None, language=None,
                     stt_ms=None, llm_ms=None, error=None) -> int:
    with _conn() as conn:
        cur = conn.execute(
            "INSERT INTO interactions (user_id, source, language, transcript, answer, stt_ms, llm_ms, error) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (user_id, source, language, transcript, answer, stt_ms, llm_ms, error),
        )
        return cur.lastrowid


def recent(user_id: int, limit: int = 20) -> list[dict]:
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM interactions WHERE user_id = ? ORDER BY id DESC LIMIT ?", (user_id, limit)
        ).fetchall()
    return [dict(r) for r in rows]


def delete_one(interaction_id: int, user_id: int) -> bool:
    """Delete one entry, only if it belongs to this user."""
    with _conn() as conn:
        cur = conn.execute(
            "DELETE FROM interactions WHERE id = ? AND user_id = ?", (interaction_id, user_id)
        )
        return cur.rowcount > 0


def delete_all(user_id: int) -> int:
    with _conn() as conn:
        cur = conn.execute("DELETE FROM interactions WHERE user_id = ?", (user_id,))
        return cur.rowcount


# ---------- users ----------

def create_user(username: str, password_hash: str) -> int:
    try:
        with _conn() as conn:
            cur = conn.execute(
                "INSERT INTO users (username, password_hash) VALUES (?, ?)", (username, password_hash)
            )
            return cur.lastrowid
    except sqlite3.IntegrityError as exc:
        raise DuplicateUser(username) from exc


def get_user(user_id: int) -> dict | None:
    with _conn() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return dict(row) if row else None


def get_user_by_name(username: str) -> dict | None:
    with _conn() as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
    return dict(row) if row else None


def list_users() -> list[dict]:
    with _conn() as conn:
        rows = conn.execute(
            """
            SELECT u.id, u.username, u.created_at,
                   (SELECT COUNT(*) FROM interactions i WHERE i.user_id = u.id) AS questions
            FROM users u ORDER BY u.id
            """
        ).fetchall()
    return [dict(r) for r in rows]


def set_password_hash(user_id: int, password_hash: str) -> bool:
    with _conn() as conn:
        cur = conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (password_hash, user_id))
        return cur.rowcount > 0


def delete_user(user_id: int) -> bool:
    """Delete the user and all of their history."""
    with _conn() as conn:
        conn.execute("DELETE FROM interactions WHERE user_id = ?", (user_id,))
        cur = conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
        return cur.rowcount > 0