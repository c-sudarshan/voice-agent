"""Tests run without any API key, network, or Whisper model: external calls are mocked."""
import pytest
from fastapi.testclient import TestClient

import config
import llm
import stt
import tools


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setattr(config, "APP_PASSWORD", "")  # login off, whatever .env says
    import main

    main._hits.clear()
    main._login_hits.clear()
    with TestClient(main.app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_ask_text_saves_history(client, monkeypatch):
    monkeypatch.setattr(llm, "ask", lambda q: "It is sunny.")
    res = client.post("/api/ask-text", json={"question": "weather?"})
    assert res.status_code == 200
    assert res.json()["answer"] == "It is sunny."
    history = client.get("/api/history").json()
    assert history[0]["transcript"] == "weather?"


def test_ask_text_rejects_empty(client):
    assert client.post("/api/ask-text", json={"question": ""}).status_code == 422


def test_ask_audio_flow(client, monkeypatch):
    monkeypatch.setattr(stt, "transcribe", lambda path: ("what day is it", "en"))
    monkeypatch.setattr(llm, "ask", lambda q: "Saturday.")
    res = client.post("/api/ask-audio", files={"audio": ("a.webm", b"fake-bytes", "audio/webm")})
    body = res.json()
    assert res.status_code == 200
    assert body["transcript"] == "what day is it"
    assert body["answer"] == "Saturday."


def test_ask_audio_empty_file(client):
    res = client.post("/api/ask-audio", files={"audio": ("a.webm", b"", "audio/webm")})
    assert res.status_code == 400


def test_stt_failure_returns_422(client, monkeypatch):
    def boom(path):
        raise stt.STTError("No speech was detected in the audio.")

    monkeypatch.setattr(stt, "transcribe", boom)
    res = client.post("/api/ask-audio", files={"audio": ("a.webm", b"x", "audio/webm")})
    assert res.status_code == 422


def test_llm_failure_returns_503_and_is_logged(client, monkeypatch):
    def boom(q):
        raise llm.LLMError("The AI service is busy or unavailable. Please try again shortly.")

    monkeypatch.setattr(llm, "ask", boom)
    res = client.post("/api/ask-text", json={"question": "hello"})
    assert res.status_code == 503
    assert client.get("/api/history").json()[0]["error"]


def test_rate_limit(client, monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_PER_MIN", 2)
    monkeypatch.setattr(llm, "ask", lambda q: "ok")
    codes = [client.post("/api/ask-text", json={"question": "hi"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_delete_one_history_entry(client, monkeypatch):
    monkeypatch.setattr(llm, "ask", lambda q: "ok")
    first = client.post("/api/ask-text", json={"question": "one"}).json()["id"]
    client.post("/api/ask-text", json={"question": "two"})
    assert client.delete(f"/api/history/{first}").status_code == 200
    remaining = client.get("/api/history").json()
    assert [r["transcript"] for r in remaining] == ["two"]


def test_delete_missing_entry_returns_404(client):
    assert client.delete("/api/history/9999").status_code == 404


def test_clear_all_history(client, monkeypatch):
    monkeypatch.setattr(llm, "ask", lambda q: "ok")
    client.post("/api/ask-text", json={"question": "one"})
    client.post("/api/ask-text", json={"question": "two"})
    res = client.delete("/api/history")
    assert res.json()["deleted"] == 2
    assert client.get("/api/history").json() == []


def test_weather_code_description():
    assert tools.describe_weather_code(0) == "clear sky"
    assert tools.describe_weather_code(999) == "unknown conditions"


def test_current_datetime_has_fields():
    result = tools.get_current_datetime()
    assert {"date", "weekday", "time", "timezone"} <= result.keys()


# ---------- login and users ----------

@pytest.fixture
def secured(client, monkeypatch):
    monkeypatch.setattr(config, "APP_USERNAME", "admin")
    monkeypatch.setattr(config, "APP_PASSWORD", "adminpass1")
    monkeypatch.setattr(config, "SECRET_KEY", "x" * 32)
    return client


def sign_in(client, username, password):
    return client.post("/api/login", json={"username": username, "password": password})


def test_login_required(secured):
    assert secured.get("/api/history").status_code == 401
    res = secured.get("/", follow_redirects=False)
    assert res.status_code in (302, 307) and res.headers["location"] == "/login"
    assert secured.get("/health").status_code == 200


def test_admin_creates_user_and_histories_are_separate(secured, monkeypatch):
    monkeypatch.setattr(llm, "ask", lambda q: "ok")
    assert sign_in(secured, "admin", "adminpass1").status_code == 200
    secured.post("/api/ask-text", json={"question": "admin question"})
    assert secured.post("/api/users", json={"username": "priya", "password": "priyapass1"}).status_code == 201
    secured.post("/api/logout")

    assert sign_in(secured, "priya", "priyapass1").status_code == 200
    secured.post("/api/ask-text", json={"question": "priya question"})
    assert [r["transcript"] for r in secured.get("/api/history").json()] == ["priya question"]
    assert secured.get("/api/users").status_code == 403  # not an admin


def test_wrong_password_and_user_validation(secured):
    assert sign_in(secured, "admin", "bad").status_code == 401
    sign_in(secured, "admin", "adminpass1")
    assert secured.post("/api/users", json={"username": "priya", "password": "priyapass1"}).status_code == 201
    assert secured.post("/api/users", json={"username": "PRIYA", "password": "priyapass1"}).status_code == 409
    assert secured.post("/api/users", json={"username": "ab", "password": "priyapass1"}).status_code == 422