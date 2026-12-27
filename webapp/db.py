import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from flask import g
from werkzeug.security import generate_password_hash

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL,
  password TEXT NOT NULL, role TEXT NOT NULL DEFAULT 'user', created TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY, at TEXT, username TEXT, action TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS overrides(id INTEGER PRIMARY KEY, at TEXT, username TEXT, machine_id TEXT,
  decision TEXT, note TEXT, model_version TEXT);
"""


def path():
    return Path(os.environ.get("DB_PATH", Path(__file__).resolve().parent.parent / "data" / "app.db"))


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def get():
    if "db" not in g:
        g.db = sqlite3.connect(path(), timeout=10)
        g.db.row_factory = sqlite3.Row
    return g.db


def close(_=None):
    conn = g.pop("db", None)
    if conn:
        conn.close()


def query(sql, args=()):
    return get().execute(sql, args).fetchall()


def execute(sql, args=()):
    conn = get()
    conn.execute(sql, args)
    conn.commit()


def audit(username, action, detail=""):
    execute("INSERT INTO audit(at,username,action,detail) VALUES(?,?,?,?)",
            (now(), username, action, str(detail)[:300]))


def init(admin_password, demo=True):
    path().parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path())
    conn.executescript(SCHEMA)
    # the admin password always follows the ADMIN_PASSWORD setting
    conn.execute("INSERT INTO users(username,password,role,created) VALUES('admin',?,'admin',?) "
                 "ON CONFLICT(username) DO UPDATE SET password=excluded.password, role='admin'",
                 (generate_password_hash(admin_password), now()))
    if demo:
        conn.execute("INSERT OR IGNORE INTO users(username,password,role,created) VALUES('technician',?,'user',?)",
                     (generate_password_hash("demo1234"), now()))
    else:
        conn.execute("DELETE FROM users WHERE username='technician'")
    conn.commit()
    conn.close()
