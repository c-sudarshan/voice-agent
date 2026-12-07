"""Login: one admin (from .env) plus users created by the admin. Standard library only."""
import base64
import hashlib
import hmac
import os
import re
import secrets
import time

import config
import db

COOKIE_NAME = "session"
ADMIN_ID = 0  # the admin from .env is user 0; everyone else lives in the users table
LOCAL_USER = {"id": ADMIN_ID, "username": "local", "is_admin": True}  # used when login is turned off
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
MIN_PASSWORD_LEN = 8
_fallback_secret = secrets.token_hex(32)  # used only if SECRET_KEY is not set (sessions reset on restart)


def auth_enabled() -> bool:
    """Login is required only when APP_PASSWORD is set."""
    return bool(config.APP_PASSWORD)


def _key() -> bytes:
    return (config.SECRET_KEY or _fallback_secret).encode()


def _sign(payload: str) -> str:
    return hmac.new(_key(), payload.encode(), hashlib.sha256).hexdigest()


# ---------- passwords ----------

def hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, salt_hex, digest_hex = stored.split("$")
        if scheme != "scrypt":
            return False
        digest = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt_hex),
                                n=2**14, r=8, p=1, dklen=32)
    except Exception:
        return False
    return hmac.compare_digest(digest.hex(), digest_hex)


_DUMMY_HASH = hash_password("not-a-real-password")  # makes unknown usernames take the same time


def validate_new_user(username: str, password: str) -> str | None:
    """Return an error message, or None if the new account details are fine."""
    if not USERNAME_RE.match(username):
        return "Username must be 3-32 characters: letters, numbers, dot, dash or underscore."
    if username.lower() == config.APP_USERNAME.lower():
        return "That username is reserved."
    if len(password) < MIN_PASSWORD_LEN:
        return f"Password must be at least {MIN_PASSWORD_LEN} characters."
    return None


def authenticate(username: str, password: str) -> dict | None:
    """Return the user dict if the credentials are right, else None."""
    if hmac.compare_digest(username.lower().encode(), config.APP_USERNAME.lower().encode()):
        if hmac.compare_digest(password.encode(), config.APP_PASSWORD.encode()):
            return {"id": ADMIN_ID, "username": config.APP_USERNAME, "is_admin": True}
        return None
    row = db.get_user_by_name(username)
    if row is None:
        verify_password(password, _DUMMY_HASH)
        return None
    if verify_password(password, row["password_hash"]):
        return {"id": row["id"], "username": row["username"], "is_admin": False}
    return None


# ---------- session cookie ----------

def _fingerprint(user_id: int) -> str | None:
    """Changes when the user's password changes, so old sessions stop working."""
    if user_id == ADMIN_ID:
        secret = config.APP_PASSWORD
    else:
        row = db.get_user(user_id)
        if row is None:
            return None
        secret = row["password_hash"]
    return hashlib.sha256(secret.encode()).hexdigest()[:10]


def make_token(user_id: int) -> str:
    expires = int(time.time()) + config.SESSION_HOURS * 3600
    payload = f"{user_id}|{expires}|{_fingerprint(user_id)}"
    return base64.urlsafe_b64encode(payload.encode()).decode() + "." + _sign(payload)


def user_from_token(token: str | None) -> dict | None:
    """Return the logged-in user for a valid cookie, or None."""
    if not token or "." not in token:
        return None
    encoded, signature = token.rsplit(".", 1)
    try:
        payload = base64.urlsafe_b64decode(encoded.encode()).decode()
        user_id_text, expires_text, fingerprint = payload.split("|")
        user_id, expires_at = int(user_id_text), int(expires_text)
    except Exception:
        return None
    if not hmac.compare_digest(signature, _sign(payload)) or expires_at <= time.time():
        return None
    current = _fingerprint(user_id)
    if current is None or not hmac.compare_digest(current, fingerprint):
        return None
    if user_id == ADMIN_ID:
        return {"id": ADMIN_ID, "username": config.APP_USERNAME, "is_admin": True}
    row = db.get_user(user_id)
    return {"id": row["id"], "username": row["username"], "is_admin": False}