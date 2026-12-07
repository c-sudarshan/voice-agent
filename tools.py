"""Tools the LLM can call. Docstrings matter: Gemini reads them to decide when to use a tool."""
import logging
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx

import config

log = logging.getLogger(__name__)

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

WEATHER_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "fog",
    51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain",
    71: "light snow", 73: "snow", 75: "heavy snow",
    80: "rain showers", 81: "rain showers", 82: "violent rain showers",
    95: "thunderstorm", 96: "thunderstorm with hail", 99: "thunderstorm with heavy hail",
}


def describe_weather_code(code: int) -> str:
    return WEATHER_CODES.get(code, "unknown conditions")


def get_weather(city: str = "") -> dict:
    """Get the current weather and today's forecast for a city.

    Args:
        city: Name of the city, for example "Mumbai". Leave empty to use the default city.

    Returns:
        A dictionary with current temperature (Celsius), conditions, humidity, wind,
        and today's minimum, maximum and chance of rain. Contains an "error" key on failure.
    """
    city = (city or config.DEFAULT_CITY).strip()
    try:
        with httpx.Client(timeout=10) as client:
            geo_resp = client.get(GEOCODE_URL, params={"name": city, "count": 1})
            geo_resp.raise_for_status()
            results = geo_resp.json().get("results")
            if not results:
                return {"error": f"Could not find a place called '{city}'."}
            place = results[0]

            resp = client.get(
                FORECAST_URL,
                params={
                    "latitude": place["latitude"],
                    "longitude": place["longitude"],
                    "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
                    "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                    "timezone": "auto",
                    "forecast_days": 1,
                },
            )
            resp.raise_for_status()
            data = resp.json()
    except (httpx.HTTPError, ValueError) as exc:
        log.warning("Weather lookup failed for %r: %s", city, exc)
        return {"error": "The weather service is unavailable right now."}

    current, daily = data["current"], data["daily"]
    return {
        "city": place["name"],
        "country": place.get("country", ""),
        "temperature_c": current["temperature_2m"],
        "feels_like_c": current["apparent_temperature"],
        "conditions": describe_weather_code(current["weather_code"]),
        "humidity_percent": current["relative_humidity_2m"],
        "wind_kmh": current["wind_speed_10m"],
        "today_min_c": daily["temperature_2m_min"][0],
        "today_max_c": daily["temperature_2m_max"][0],
        "rain_chance_percent": daily["precipitation_probability_max"][0],
    }


def get_current_datetime() -> dict:
    """Get the current date, weekday and time. Use this for any question about today's date or the time."""
    now = datetime.now(ZoneInfo(config.TIMEZONE))
    return {
        "date": now.strftime("%d %B %Y"),
        "weekday": now.strftime("%A"),
        "time": now.strftime("%I:%M %p"),
        "timezone": config.TIMEZONE,
    }
