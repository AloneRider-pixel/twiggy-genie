"""SQLite storage: users, carts, orders, confirmation ids.

One file, no external database, so the live link has no second dependency to
fall over. Every cart and order row carries user_id and every query filters on
it, which is what keeps users isolated (M1).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import threading
import time
from pathlib import Path

# Serverless hosts give a read-only filesystem except /tmp, so the default differs
# there. On a host with a persistent disk, TWIGGY_DB points at it explicitly.
_DEFAULT_DB = "/tmp/twiggy.db" if os.environ.get("VERCEL") else str(
    Path(__file__).resolve().parent.parent / "twiggy.db"
)
DB_PATH = Path(os.environ.get("TWIGGY_DB", _DEFAULT_DB))

_lock = threading.Lock()
_conn: sqlite3.Connection | None = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
  id TEXT PRIMARY KEY,
  email TEXT UNIQUE,
  password_hash TEXT,
  token TEXT UNIQUE NOT NULL,
  name TEXT,
  city TEXT,
  address TEXT,
  lat REAL,
  lng REAL,
  diet TEXT DEFAULT 'veg',
  allergens TEXT DEFAULT '[]',
  budget INTEGER DEFAULT 500,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS cart_items (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id TEXT NOT NULL,
  dish_id TEXT NOT NULL,
  qty INTEGER NOT NULL,
  added_at REAL NOT NULL,
  UNIQUE(user_id, dish_id)
);
CREATE TABLE IF NOT EXISTS orders (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  restaurant_id TEXT NOT NULL,
  status TEXT NOT NULL,
  total INTEGER NOT NULL,
  eta_minutes INTEGER NOT NULL,
  address TEXT,
  created_at REAL NOT NULL,
  cancelled INTEGER DEFAULT 0,
  items TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS confirmations (
  id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  total INTEGER NOT NULL,
  restaurant_id TEXT NOT NULL,
  items TEXT NOT NULL,
  created_at REAL NOT NULL,
  expires_at REAL NOT NULL,
  used INTEGER DEFAULT 0
);
"""


def conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        _conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.execute("PRAGMA journal_mode=WAL")
        _conn.executescript(SCHEMA)
        _conn.commit()
    return _conn


def reset() -> None:
    with _lock:
        c = conn()
        for table in ("cart_items", "orders", "confirmations", "users"):
            c.execute(f"DELETE FROM {table}")
        c.commit()


def new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(8)}"


# Tokens are self-contained: the profile travels inside a signed payload, so any
# instance can authenticate a request without having seen the row. On a serverless
# host that is the difference between working and 401-ing most of the time, because
# /tmp is per-instance and the load balancer sends requests to several of them.
_TOKEN_SECRET = os.environ.get("TWIGGY_TOKEN_SECRET", "twiggy-dev-secret-change-me").encode()


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def sign_token(user_id: str, profile: dict) -> str:
    payload = _b64(json.dumps({"sub": user_id, "p": profile, "iat": int(time.time())},
                              separators=(",", ":")).encode())
    sig = _b64(hmac.new(_TOKEN_SECRET, payload.encode(), hashlib.sha256).digest())
    return f"tw1.{payload}.{sig}"


def read_token(token: str) -> dict | None:
    if not token or not token.startswith("tw1."):
        return None
    try:
        _, payload, sig = token.split(".", 2)
    except ValueError:
        return None
    expected = _b64(hmac.new(_TOKEN_SECRET, payload.encode(), hashlib.sha256).digest())
    if not hmac.compare_digest(sig, expected):
        return None
    try:
        return json.loads(_unb64(payload))
    except Exception:
        return None


def create_user(*, email: str | None = None, password_hash: str | None = None, name: str | None = None,
                city: str | None = None, address: str | None = None, lat: float | None = None,
                lng: float | None = None, diet: str = "veg", allergens: list[str] | None = None,
                budget: int = 500) -> dict:
    user_id = new_id("u")
    token = sign_token(user_id, {"diet": diet, "allergens": allergens or [], "city": city,
                                 "budget": budget, "address": address})
    with _lock:
        c = conn()
        c.execute(
            "INSERT INTO users (id,email,password_hash,token,name,city,address,lat,lng,diet,allergens,budget,created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (user_id, email, password_hash, token, name, city, address, lat, lng, diet,
             json.dumps(allergens or []), budget, time.time()),
        )
        c.commit()
    return get_user_by_token(token)  # type: ignore[return-value]


def get_user_by_token(token: str) -> dict | None:
    with _lock:
        row = conn().execute("SELECT * FROM users WHERE token = ?", (token,)).fetchone()
    if row:
        return _user_row(row)
    # Not on this instance: rebuild the row from the signed token so the request can
    # still be served. The profile is inside the token, so nothing is invented.
    claims = read_token(token)
    if not claims:
        return None
    profile = claims.get("p") or {}
    with _lock:
        c = conn()
        c.execute(
            "INSERT OR IGNORE INTO users (id,email,password_hash,token,name,city,address,lat,lng,diet,allergens,budget,created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (claims["sub"], None, None, token, "Eval User", profile.get("city"),
             profile.get("address"), None, None, profile.get("diet", "veg"),
             json.dumps(profile.get("allergens") or []), profile.get("budget", 500), time.time()),
        )
        c.commit()
        row = c.execute("SELECT * FROM users WHERE token = ?", (token,)).fetchone()
    return _user_row(row) if row else None


def get_user_by_email(email: str) -> dict | None:
    with _lock:
        row = conn().execute("SELECT * FROM users WHERE email = ?", (email.lower(),)).fetchone()
    return _user_row(row) if row else None


def get_user(user_id: str) -> dict | None:
    with _lock:
        row = conn().execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return _user_row(row) if row else None


def _user_row(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["allergens"] = json.loads(d.get("allergens") or "[]")
    return d


def update_user(user_id: str, **fields) -> dict:
    if not fields:
        return get_user(user_id)  # type: ignore[return-value]
    if "allergens" in fields and isinstance(fields["allergens"], list):
        fields["allergens"] = json.dumps(fields["allergens"])
    cols = ", ".join(f"{k} = ?" for k in fields)
    with _lock:
        c = conn()
        c.execute(f"UPDATE users SET {cols} WHERE id = ?", (*fields.values(), user_id))
        c.commit()
    return get_user(user_id)  # type: ignore[return-value]


def cart_rows(user_id: str) -> list[dict]:
    with _lock:
        rows = conn().execute(
            "SELECT dish_id, qty, added_at FROM cart_items WHERE user_id = ? ORDER BY added_at", (user_id,)
        ).fetchall()
    return [dict(r) for r in rows]


def cart_set(user_id: str, dish_id: str, qty: int) -> None:
    with _lock:
        c = conn()
        if qty <= 0:
            c.execute("DELETE FROM cart_items WHERE user_id = ? AND dish_id = ?", (user_id, dish_id))
        else:
            c.execute(
                "INSERT INTO cart_items (user_id,dish_id,qty,added_at) VALUES (?,?,?,?)"
                " ON CONFLICT(user_id,dish_id) DO UPDATE SET qty = ?",
                (user_id, dish_id, qty, time.time(), qty),
            )
        c.commit()


def cart_clear(user_id: str) -> None:
    with _lock:
        c = conn()
        c.execute("DELETE FROM cart_items WHERE user_id = ?", (user_id,))
        c.commit()


def create_confirmation(user_id: str, restaurant_id: str, items: list[dict], total: int, ttl_seconds: int = 900) -> dict:
    cid = new_id("cf")
    now = time.time()
    with _lock:
        c = conn()
        c.execute(
            "INSERT INTO confirmations (id,user_id,total,restaurant_id,items,created_at,expires_at,used)"
            " VALUES (?,?,?,?,?,?,?,0)",
            (cid, user_id, total, restaurant_id, json.dumps(items), now, now + ttl_seconds),
        )
        c.commit()
    return {"confirmation_id": cid, "expires_at": now + ttl_seconds}


def get_confirmation(cid: str, user_id: str) -> dict | None:
    with _lock:
        row = conn().execute("SELECT * FROM confirmations WHERE id = ? AND user_id = ?", (cid, user_id)).fetchone()
    if not row:
        return None
    d = dict(row)
    d["items"] = json.loads(d["items"])
    return d


def use_confirmation(cid: str) -> None:
    with _lock:
        c = conn()
        c.execute("UPDATE confirmations SET used = 1 WHERE id = ?", (cid,))
        c.commit()


def insert_order(order_id: str, user_id: str, restaurant_id: str, total: int, eta: int,
                 address: str | None, items: list[dict]) -> None:
    with _lock:
        c = conn()
        c.execute(
            "INSERT INTO orders (id,user_id,restaurant_id,status,total,eta_minutes,address,created_at,cancelled,items)"
            " VALUES (?,?,?,?,?,?,?,?,0,?)",
            (order_id, user_id, restaurant_id, "PLACED", total, eta, address, time.time(), json.dumps(items)),
        )
        c.commit()


def get_order(order_id: str, user_id: str) -> dict | None:
    with _lock:
        row = conn().execute("SELECT * FROM orders WHERE id = ? AND user_id = ?", (order_id, user_id)).fetchone()
    if not row:
        return None
    d = dict(row)
    d["items"] = json.loads(d["items"])
    return d


def list_orders(user_id: str, limit: int = 20) -> list[dict]:
    with _lock:
        rows = conn().execute(
            "SELECT * FROM orders WHERE user_id = ? ORDER BY created_at DESC LIMIT ?", (user_id, limit)
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["items"] = json.loads(d["items"])
        out.append(d)
    return out


def set_order_status(order_id: str, status: str) -> None:
    with _lock:
        c = conn()
        c.execute("UPDATE orders SET status = ? WHERE id = ?", (status, order_id))
        c.commit()


def mark_cancelled(order_id: str) -> None:
    with _lock:
        c = conn()
        c.execute("UPDATE orders SET cancelled = 1, status = 'CANCELLED' WHERE id = ?", (order_id,))
        c.commit()
