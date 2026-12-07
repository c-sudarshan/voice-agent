"""FastAPI app: audio or text in -> transcript -> Gemini answer out. Login, per-user history, admin user management."""
import logging
import os
import tempfile
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

import auth
import config
import db
import llm
import stt

logging.basicConfig(
    level=config.LOG_LEVEL,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("voice-agent")

BASE_DIR = Path(__file__).parent
ALLOWED_SUFFIXES = {".webm", ".wav", ".mp3", ".m4a", ".ogg", ".mp4", ".flac"}
PUBLIC_PATHS = {"/login", "/api/login", "/api/logout", "/health"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    if not config.GEMINI_API_KEY:
        log.warning("GEMINI_API_KEY is not set: answers will fail until it is configured.")
    if not auth.auth_enabled():
        log.warning("APP_PASSWORD is not set: login is OFF and anyone can use this app.")
    elif not config.SECRET_KEY:
        log.warning("SECRET_KEY is not set: everyone is signed out whenever the server restarts.")
    yield


app = FastAPI(title="Voice Q&A Agent", lifespan=lifespan)


# ---------- login middleware ----------

@app.middleware("http")
async def require_login(request: Request, call_next):
    if not auth.auth_enabled():
        request.state.user = auth.LOCAL_USER
        return await call_next(request)
    if request.url.path in PUBLIC_PATHS:
        return await call_next(request)
    user = auth.user_from_token(request.cookies.get(auth.COOKIE_NAME))
    if user is None:
        if request.url.path.startswith("/api/"):
            return JSONResponse({"detail": "Please log in."}, status_code=401)
        return RedirectResponse("/login")
    request.state.user = user
    return await call_next(request)


def require_admin(request: Request) -> dict:
    if not auth.auth_enabled():
        raise HTTPException(403, "Turn on login (set APP_PASSWORD in .env) to manage users.")
    user = request.state.user
    if not user["is_admin"]:
        raise HTTPException(403, "Admins only.")
    return user


# ---------- small in-memory rate limiters ----------
_hits: dict[str, deque] = defaultdict(deque)
_login_hits: dict[str, deque] = defaultdict(deque)


def _allow(store: dict, key: str, limit: int) -> bool:
    now = time.monotonic()
    window = store[key]
    while window and now - window[0] > 60:
        window.popleft()
    if len(window) >= limit:
        return False
    window.append(now)
    return True


def check_rate_limit(request: Request) -> None:
    """Per user, so people behind the same office network do not share one limit."""
    if not _allow(_hits, f"user:{request.state.user['id']}", config.RATE_LIMIT_PER_MIN):
        raise HTTPException(429, "Too many requests. Please wait a minute and try again.")


# ---------- models ----------

class TextQuestion(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class LoginBody(BaseModel):
    username: str = Field(max_length=100)
    password: str = Field(max_length=200)


class NewUser(BaseModel):
    username: str = Field(max_length=100)
    password: str = Field(max_length=200)


class PasswordBody(BaseModel):
    password: str = Field(max_length=200)


# ---------- answering ----------

def _answer(user_id: int, source: str, transcript: str, language: str | None, stt_ms: int | None) -> dict:
    started = time.perf_counter()
    try:
        answer = llm.ask(transcript)
    except llm.LLMError as exc:
        db.save_interaction(user_id=user_id, source=source, transcript=transcript,
                            language=language, stt_ms=stt_ms, error=str(exc))
        raise HTTPException(503, str(exc))
    llm_ms = int((time.perf_counter() - started) * 1000)

    interaction_id = db.save_interaction(
        user_id=user_id, source=source, transcript=transcript, answer=answer,
        language=language, stt_ms=stt_ms, llm_ms=llm_ms,
    )
    log.info("id=%s user=%s source=%s stt_ms=%s llm_ms=%s", interaction_id, user_id, source, stt_ms, llm_ms)
    return {
        "id": interaction_id,
        "transcript": transcript,
        "language": language,
        "answer": answer,
        "timings_ms": {"stt": stt_ms, "llm": llm_ms},
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "gemini_key_configured": bool(config.GEMINI_API_KEY),
        "login_required": auth.auth_enabled(),
    }


# ---------- login / logout ----------

@app.post("/api/login")
def login(request: Request, body: LoginBody):
    if not auth.auth_enabled():
        return {"ok": True}
    ip = request.client.host if request.client else "unknown"
    if not _allow(_login_hits, ip, config.LOGIN_ATTEMPTS_PER_MIN):
        raise HTTPException(429, "Too many sign-in attempts. Please wait a minute.")
    user = auth.authenticate(body.username.strip(), body.password)
    if user is None:
        log.warning("failed login attempt from %s", ip)
        raise HTTPException(401, "Wrong username or password.")
    response = JSONResponse({"ok": True})
    response.set_cookie(
        auth.COOKIE_NAME,
        auth.make_token(user["id"]),
        max_age=config.SESSION_HOURS * 3600,
        httponly=True,
        samesite="lax",
        secure=request.url.scheme == "https",
    )
    return response


@app.post("/api/logout")
def logout():
    response = JSONResponse({"ok": True})
    response.delete_cookie(auth.COOKIE_NAME)
    return response


@app.get("/api/me")
def me(request: Request):
    user = request.state.user
    return {
        "username": user["username"],
        "is_admin": user["is_admin"],
        "login_required": auth.auth_enabled(),
    }


# ---------- asking questions ----------

@app.post("/api/ask-audio")
def ask_audio(request: Request, audio: UploadFile = File(...)):
    """Upload a voice recording. Returns the transcript and the answer."""
    check_rate_limit(request)

    limit = config.MAX_AUDIO_MB * 1024 * 1024
    data = audio.file.read(limit + 1)
    if not data:
        raise HTTPException(400, "The audio file is empty.")
    if len(data) > limit:
        raise HTTPException(413, f"Audio is larger than {config.MAX_AUDIO_MB} MB.")

    suffix = Path(audio.filename or "").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        suffix = ".webm"

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        path = tmp.name
    try:
        started = time.perf_counter()
        transcript, language = stt.transcribe(path)
        stt_ms = int((time.perf_counter() - started) * 1000)
    except stt.STTError as exc:
        raise HTTPException(422, str(exc))
    finally:
        os.unlink(path)

    return _answer(request.state.user["id"], "audio", transcript, language, stt_ms)


@app.post("/api/ask-text")
def ask_text(request: Request, body: TextQuestion):
    """Same as ask-audio, but for a typed question."""
    check_rate_limit(request)
    return _answer(request.state.user["id"], "text", body.question.strip(), None, None)


# ---------- history (each user sees only their own) ----------

@app.get("/api/history")
def history(request: Request, limit: int = 20):
    return db.recent(request.state.user["id"], max(1, min(limit, 100)))


@app.delete("/api/history/{interaction_id}")
def delete_history_item(request: Request, interaction_id: int):
    if not db.delete_one(interaction_id, request.state.user["id"]):
        raise HTTPException(404, "That history entry was not found.")
    log.info("deleted history entry id=%s", interaction_id)
    return {"deleted": 1}


@app.delete("/api/history")
def clear_history(request: Request):
    count = db.delete_all(request.state.user["id"])
    log.info("cleared history (%s entries) for user %s", count, request.state.user["id"])
    return {"deleted": count}


# ---------- user management (admin only) ----------

@app.get("/api/users")
def list_users(admin: dict = Depends(require_admin)):
    return db.list_users()


@app.post("/api/users", status_code=201)
def create_user(body: NewUser, admin: dict = Depends(require_admin)):
    username = body.username.strip()
    error = auth.validate_new_user(username, body.password)
    if error:
        raise HTTPException(422, error)
    try:
        user_id = db.create_user(username, auth.hash_password(body.password))
    except db.DuplicateUser:
        raise HTTPException(409, "That username already exists.")
    log.info("admin created user %r (id=%s)", username, user_id)
    return {"id": user_id, "username": username}


@app.post("/api/users/{user_id}/password")
def reset_password(user_id: int, body: PasswordBody, admin: dict = Depends(require_admin)):
    if len(body.password) < auth.MIN_PASSWORD_LEN:
        raise HTTPException(422, f"Password must be at least {auth.MIN_PASSWORD_LEN} characters.")
    if not db.set_password_hash(user_id, auth.hash_password(body.password)):
        raise HTTPException(404, "User not found.")
    log.info("admin reset password for user id=%s", user_id)
    return {"ok": True}


@app.delete("/api/users/{user_id}")
def delete_user(user_id: int, admin: dict = Depends(require_admin)):
    if not db.delete_user(user_id):
        raise HTTPException(404, "User not found.")
    log.info("admin deleted user id=%s", user_id)
    return {"deleted": 1}


# ---------- pages ----------

@app.get("/login")
def login_page():
    return FileResponse(BASE_DIR / "login.html")


@app.get("/admin")
def admin_page(request: Request):
    if not (auth.auth_enabled() and request.state.user["is_admin"]):
        return RedirectResponse("/")
    return FileResponse(BASE_DIR / "admin.html")


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "index.html")