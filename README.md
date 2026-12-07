# Voice Q&A Agent

Speak (or upload a recording) → Whisper turns it into text → Gemini answers → you read or hear the answer.
Questions about weather and date/time use live tools; everything else is answered by Gemini.
Every question and answer is stored in a local SQLite database.

```
Browser mic / audio file / typed text
            │
            ▼
   FastAPI backend (main.py)
     ├─ stt.py   Whisper (faster-whisper, runs locally, free)
     ├─ llm.py   Gemini + tool calling
     │    └─ tools.py   get_weather (Open-Meteo, free, no key), get_current_datetime
     └─ db.py    SQLite history (questions, answers, timings, errors)
```

## Run it

1. Get a free API key from Google AI Studio: https://aistudio.google.com/apikey
2. Set up and start:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then paste your key into GEMINI_API_KEY
uvicorn main:app --port 8000
```

3. Open http://localhost:8000 and allow the microphone (browsers only allow the mic on `localhost` or HTTPS).

The first audio request downloads the Whisper model once (about 500 MB for `small`), so it is slow only that first time.

### With Docker

```bash
docker build -t voice-agent .
docker run -p 8000:8000 --env-file .env -v voice-data:/app/data voice-agent
```

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/ask-audio` | Multipart upload, field `audio`. Returns transcript, language, answer, timings. |
| POST | `/api/ask-text` | JSON `{"question": "..."}`. Same response. |
| GET | `/api/history?limit=20` | Recent interactions. |
| GET | `/health` | Liveness check. |

## Configuration

All settings are environment variables; see `.env.example`. The most useful ones:

- `WHISPER_MODEL`: `tiny` or `base` is faster, `small` or `medium` is more accurate (better for Hindi).
- `GEMINI_MODEL`: change this if Google renames or retires a model.
- `DEFAULT_CITY`: used when someone asks about weather without naming a city.

## Production notes

- **Secrets:** the API key lives only in the environment, never in code.
- **Failures:** provider errors become clear messages (422 bad audio, 503 AI unavailable, 429 rate limited) and are saved in the history.
- **Limits:** upload size cap and a per-IP rate limit protect the free Gemini quota.
- **Observability:** every request logs its id and STT and LLM timings.
- **Tests:** `pytest -q`. They run with no key, network, or Whisper model because external calls are mocked.
- **Free-tier reality:** Gemini's free tier has request limits and its terms can change, so check the current limits. Free-tier data may also be used by Google to improve its products, so do not send confidential audio.

## Known limits (by design, to keep it simple)

- No phone-number calling. Real phone calls need a paid telephony provider; recorded calls can be uploaded as files.
- One question at a time, no conversation memory between questions.
- The rate limiter is in memory, so it resets on restart and is per process.
- No login. Put it behind your network or a reverse proxy with authentication before exposing it publicly.
