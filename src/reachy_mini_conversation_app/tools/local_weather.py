"""Weather through an Open-Meteo server the user chooses (local-first fork).

Offered once ``REACHY_MINI_WEATHER_URL`` and ``REACHY_MINI_WEATHER_LOCATION`` are
set. Open-Meteo is open source: run your own, or use the public
``https://api.open-meteo.com`` (free, no key); only the coordinates are sent.

    REACHY_MINI_WEATHER_URL=https://api.open-meteo.com
    REACHY_MINI_WEATHER_LOCATION=41.88,-87.63      # home: latitude,longitude
    REACHY_MINI_WEATHER_PLACE=Chicago              # optional, how to call home
    REACHY_MINI_WEATHER_UNITS=fahrenheit           # or celsius (default)
    REACHY_MINI_WEATHER_GEOCODING_URL=https://geocoding-api.open-meteo.com   # optional: other places by name

Without a geocoding address, only home's weather is available, and place names
never leave the robot.
"""

import os
import logging
from typing import Any

import httpx

from reachy_mini_conversation_app.local_first import WEATHER_URL_ENV, LOCAL_WEATHER_TOOL
from reachy_mini_conversation_app.local_first import WEATHER_LOCATION_ENV as LOCATION_ENV
from reachy_mini_conversation_app.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)

PLACE_ENV = "REACHY_MINI_WEATHER_PLACE"
UNITS_ENV = "REACHY_MINI_WEATHER_UNITS"
GEOCODING_URL_ENV = "REACHY_MINI_WEATHER_GEOCODING_URL"
_TIMEOUT_S = 8.0

# WMO weather interpretation codes, as Open-Meteo returns them.
_CONDITIONS = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "freezing fog",
    51: "light drizzle",
    53: "drizzle",
    55: "heavy drizzle",
    56: "light freezing drizzle",
    57: "freezing drizzle",
    61: "light rain",
    63: "rain",
    65: "heavy rain",
    66: "light freezing rain",
    67: "freezing rain",
    71: "light snow",
    73: "snow",
    75: "heavy snow",
    77: "snow grains",
    80: "light showers",
    81: "showers",
    82: "violent showers",
    85: "light snow showers",
    86: "snow showers",
    95: "thunderstorm",
    96: "thunderstorm with hail",
    99: "thunderstorm with heavy hail",
}


def weather_url() -> str:
    """Return the configured Open-Meteo address, or an empty string."""
    return os.environ.get(WEATHER_URL_ENV, "").strip().rstrip("/")


def home_location() -> tuple[float, float] | None:
    """Return home's (latitude, longitude), or None when it isn't set or isn't valid."""
    raw = os.environ.get(LOCATION_ENV, "").strip()
    try:
        lat_text, lon_text = raw.split(",")
        lat, lon = float(lat_text), float(lon_text)
    except ValueError:
        return None
    return (lat, lon) if -90 <= lat <= 90 and -180 <= lon <= 180 else None


def _condition(code: object) -> str:
    return _CONDITIONS.get(code, "unknown") if isinstance(code, int) else "unknown"


class LocalWeather(Tool):
    """Current weather and a three-day forecast from the user's chosen Open-Meteo server."""

    name = LOCAL_WEATHER_TOOL
    description = (
        "Get the current weather and the forecast for today and the next two days. Leave the place empty for "
        "home. Answer in a sentence or two with the numbers rounded."
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "place": {
                "type": "string",
                "default": "",
                "description": "A city name for somewhere other than home; empty for home.",
            },
        },
        "required": [],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Return the weather for home or the named place."""
        place = str(kwargs.get("place") or "").strip()
        logger.info("Tool call: local_weather place=%r", place)
        base, home = weather_url(), home_location()
        if not base or home is None:
            return {"error": "Weather isn't set up: no weather server or home location."}
        units = "fahrenheit" if os.environ.get(UNITS_ENV, "").strip().lower().startswith("f") else "celsius"
        home_name = os.environ.get(PLACE_ENV, "").strip() or "home"
        try:
            async with httpx.AsyncClient(timeout=_TIMEOUT_S, follow_redirects=True) as client:
                if place and place.lower() not in {"home", "here", home_name.lower()}:
                    found = await self._geocode(client, place)
                    if isinstance(found, str):
                        return {"error": found}
                    (lat, lon), place_name = found
                else:
                    (lat, lon), place_name = home, home_name
                response = await client.get(
                    f"{base}/v1/forecast",
                    params={
                        "latitude": lat,
                        "longitude": lon,
                        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,precipitation,"
                        "weather_code,wind_speed_10m",
                        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                        "timezone": "auto",
                        "forecast_days": 3,
                        "temperature_unit": units,
                        "wind_speed_unit": "mph" if units == "fahrenheit" else "kmh",
                    },
                )
                response.raise_for_status()
                data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("Weather lookup failed: %s", exc)
            return {"error": "The weather server didn't answer."}
        current = data.get("current") or {}
        daily = data.get("daily") or {}
        days = [
            {
                "date": day,
                "conditions": _condition((daily.get("weather_code") or [None] * 3)[i]),
                "high": (daily.get("temperature_2m_max") or [None] * 3)[i],
                "low": (daily.get("temperature_2m_min") or [None] * 3)[i],
                "chance_of_rain_percent": (daily.get("precipitation_probability_max") or [None] * 3)[i],
            }
            for i, day in enumerate((daily.get("time") or [])[:3])
        ]
        return {
            "place": place_name,
            "units": {
                "temperature": "°F" if units == "fahrenheit" else "°C",
                "wind": "mph" if units == "fahrenheit" else "km/h",
            },
            "now": {
                "conditions": _condition(current.get("weather_code")),
                "temperature": current.get("temperature_2m"),
                "feels_like": current.get("apparent_temperature"),
                "humidity_percent": current.get("relative_humidity_2m"),
                "precipitation": current.get("precipitation"),
                "wind": current.get("wind_speed_10m"),
            },
            "forecast": days,
        }

    async def _geocode(self, client: httpx.AsyncClient, place: str) -> tuple[tuple[float, float], str] | str:
        """Return ((lat, lon), name) for a place, or an error message for the model."""
        geocoding = os.environ.get(GEOCODING_URL_ENV, "").strip().rstrip("/")
        if not geocoding:
            return "Only home's weather is available here (no place-name lookup is set up)."
        response = await client.get(f"{geocoding}/v1/search", params={"name": place, "count": 1, "format": "json"})
        response.raise_for_status()
        results = response.json().get("results") or []
        if not results:
            return f"Couldn't find a place called {place!r}."
        hit = results[0]
        name = ", ".join(str(part) for part in (hit.get("name"), hit.get("country")) if part)
        return (float(hit["latitude"]), float(hit["longitude"])), name
