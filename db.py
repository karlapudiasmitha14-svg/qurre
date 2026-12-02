"""Qurre database (SQLite) + accounts. Only Python's built-in libraries are used."""
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import time

DB_PATH = os.getenv("QURRE_DB", "qurre.db")
SESSION_SECONDS = 30 * 24 * 3600  # logins last 30 days

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    email         TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    info_json     TEXT NOT NULL DEFAULT '{}',
    created_at    TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS assessments (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id       INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at    TEXT NOT NULL DEFAULT (datetime('now')),
    answers_json  TEXT NOT NULL,
    result_json   TEXT NOT NULL,
    risk_percent  INTEGER NOT NULL,
    risk_band     TEXT NOT NULL,
    model_version TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS daily_logs (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    log_date   TEXT NOT NULL,
    data_json  TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (user_id, log_date)
);
CREATE INDEX IF NOT EXISTS idx_assessments_user ON assessments (user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_logs_user ON daily_logs (user_id, log_date);
"""


def connect():
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")  # so deleting a user deletes all their rows
    return con


def init():
    con = connect()
    con.executescript(SCHEMA)
    con.commit()
    con.close()


# ---------- passwords ----------
def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    h = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
    return f"scrypt${salt.hex()}${h.hex()}"


def check_password(password: str, stored: str) -> bool:
    try:
        _, salt, h = stored.split("$")
        new = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=2**14, r=8, p=1)
        return hmac.compare_digest(new.hex(), h)
    except Exception:
        return False


EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def clean_email(email: str):
    e = email.strip().lower()
    return e if EMAIL.match(e) and len(e) <= 200 else None


# ---------- sessions ----------
def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def new_session(con, user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    con.execute("INSERT INTO sessions (token_hash, user_id, created_at) VALUES (?, ?, ?)",
                (_digest(token), user_id, int(time.time())))
    con.commit()
    return token


def user_from_header(con, authorization):
    if not authorization or not authorization.startswith("Bearer "):
        return None
    row = con.execute(
        "SELECT u.*, s.created_at AS session_at FROM sessions s JOIN users u ON u.id = s.user_id "
        "WHERE s.token_hash = ?", (_digest(authorization[7:].strip()),)).fetchone()
    if row is None or time.time() - row["session_at"] > SESSION_SECONDS:
        return None
    return row


def end_session(con, authorization):
    if authorization and authorization.startswith("Bearer "):
        con.execute("DELETE FROM sessions WHERE token_hash = ?", (_digest(authorization[7:].strip()),))
        con.commit()


# ---------- data ----------
INFO_KEYS = {"name", "dob", "height", "weight", "cyc", "lp", "diet", "ex"}


def user_json(row):
    return {"email": row["email"], "info": json.loads(row["info_json"])}


def save_info(con, user_id: int, info: dict):
    clean = {k: str(v)[:100] for k, v in info.items() if k in INFO_KEYS}
    con.execute("UPDATE users SET info_json = ? WHERE id = ?", (json.dumps(clean), user_id))
    con.commit()


def save_assessment(con, user_id: int, answers: dict, result: dict):
    con.execute(
        "INSERT INTO assessments (user_id, answers_json, result_json, risk_percent, risk_band, model_version) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (user_id, json.dumps(answers), json.dumps(result), result["risk_percent"],
         result["risk_band"], result.get("model_version", "")))
    con.commit()


def latest_assessment(con, user_id: int):
    r = con.execute("SELECT * FROM assessments WHERE user_id = ? ORDER BY id DESC LIMIT 1", (user_id,)).fetchone()
    if r is None:
        return None
    return {"created_at": r["created_at"], "answers": json.loads(r["answers_json"]),
            "result": json.loads(r["result_json"])}


def save_log(con, user_id: int, log_date: str, data: dict):
    con.execute(
        "INSERT INTO daily_logs (user_id, log_date, data_json) VALUES (?, ?, ?) "
        "ON CONFLICT(user_id, log_date) DO UPDATE SET data_json = excluded.data_json, updated_at = datetime('now')",
        (user_id, log_date, json.dumps(data)))
    con.commit()


def list_logs(con, user_id: int):
    rows = con.execute("SELECT log_date, data_json FROM daily_logs WHERE user_id = ? ORDER BY updated_at DESC",
                       (user_id,)).fetchall()
    return [{"date": r["log_date"], "data": json.loads(r["data_json"])} for r in rows]


def delete_user(con, user_id: int):
    con.execute("DELETE FROM users WHERE id = ?", (user_id,))  # cascades to sessions, assessments, logs
    con.commit()
