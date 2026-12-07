"""Central configuration. Everything is read from environment variables (or a .env file)."""
import os

try:  # optional: load a local .env file during development
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


# --- Gemini (LLM) ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_TIMEOUT_S = _int("GEMINI_TIMEOUT_S", 30)

# --- Whisper (speech to text, runs locally via faster-whisper) ---
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")  # tiny / base / small / medium
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")  # "cpu" or "cuda"
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")

# --- App ---
DB_PATH = os.getenv("DB_PATH", "data/voice_agent.db")
TIMEZONE = os.getenv("TIMEZONE", "Asia/Kolkata")
DEFAULT_CITY = os.getenv("DEFAULT_CITY", "Jamshedpur")  # used when the user asks for weather without a city
MAX_AUDIO_MB = _int("MAX_AUDIO_MB", 25)
RATE_LIMIT_PER_MIN = _int("RATE_LIMIT_PER_MIN", 20)
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")


# --- Login (leave APP_PASSWORD empty to disable login) ---
APP_USERNAME = os.getenv("APP_USERNAME", "admin")
APP_PASSWORD = os.getenv("APP_PASSWORD", "")
SECRET_KEY = os.getenv("SECRET_KEY", "")  # long random string; keeps logins valid across restarts
SESSION_HOURS = _int("SESSION_HOURS", 12)
LOGIN_ATTEMPTS_PER_MIN = _int("LOGIN_ATTEMPTS_PER_MIN", 5)
