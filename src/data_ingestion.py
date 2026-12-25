import io
from pathlib import Path

import pandas as pd
import requests

FIRMS_SAMPLE_PATH = Path(__file__).resolve().parent.parent / "data" / "firms_sample.csv"

USGS_URL = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_day.geojson"
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
FIRMS_PUBLIC_CSV_URL = (
    "https://firms.modaps.eosdis.nasa.gov/data/active_fire/"
    "suomi-npp-viirs-c2/csv/SUOMI_VIIRS_C2_Global_24h.csv"
)

# Built-in fallback earthquakes if Wi-Fi is off or USGS times out
_FALLBACK_QUAKES = pd.DataFrame(
    [
        {"place": "42 km E of Guwahati, Assam, India", "magnitude": 4.3, "lat": 26.18, "lon": 92.15, "depth_km": 28.0, "time_utc": "Cached Sample"},
        {"place": "18 km NW of Uttarkashi, India", "magnitude": 3.8, "lat": 30.82, "lon": 78.32, "depth_km": 12.5, "time_utc": "Cached Sample"},
        {"place": "65 km S of Port Blair, Andaman Islands", "magnitude": 4.9, "lat": 11.08, "lon": 92.74, "depth_km": 41.0, "time_utc": "Cached Sample"},
        {"place": "24 km NE of Ridgecrest, California", "magnitude": 3.6, "lat": 35.76, "lon": -117.50, "depth_km": 9.2, "time_utc": "Cached Sample"},
        {"place": "88 km SE of Sendai, Japan", "magnitude": 5.2, "lat": 37.75, "lon": 141.65, "depth_km": 35.4, "time_utc": "Cached Sample"},
        {"place": "110 km W of Padang, Indonesia", "magnitude": 5.0, "lat": -0.95, "lon": 99.38, "depth_km": 22.1, "time_utc": "Cached Sample"},
    ]
)


def fetch_earthquakes(min_magnitude: float = 2.5, offline: bool = False) -> tuple[pd.DataFrame, str]:
    """Fetch last 24h global earthquakes from USGS GeoJSON API with offline fallback."""
    if not offline:
        try:
            resp = requests.get(USGS_URL, timeout=8)
            resp.raise_for_status()
            features = resp.json().get("features", [])

            rows = []
            for item in features:
                props = item.get("properties", {})
                coords = item.get("geometry", {}).get("coordinates", [None, None, None])
                mag = props.get("mag")
                if mag is None or mag < min_magnitude or coords[0] is None:
                    continue

                ts = props.get("time")
                time_str = (
                    pd.to_datetime(ts, unit="ms", utc=True).strftime("%Y-%m-%d %H:%M UTC")
                    if ts is not None
                    else "N/A"
                )
                rows.append(
                    {
                        "place": props.get("place", "Unknown"),
                        "magnitude": round(float(mag), 2),
                        "lat": float(coords[1]),
                        "lon": float(coords[0]),
                        "depth_km": round(float(coords[2] or 0.0), 1),
                        "time_utc": time_str,
                    }
                )

            if rows:
                df = pd.DataFrame(rows).sort_values("magnitude", ascending=False).reset_index(drop=True)
                return df, "Live (USGS)"
        except Exception:
            pass

    fallback = _FALLBACK_QUAKES[_FALLBACK_QUAKES["magnitude"] >= min_magnitude].copy()
    return fallback.reset_index(drop=True), "Offline Cache"


def fetch_weather(lat: float, lon: float, offline: bool = False) -> tuple[dict, str]:
    """
    Fetch live weather features from Open-Meteo formatted to match
    Dev 1's risk_model.predict_risk() keys: rainfall, wind, temp, humidity.
    """
    if not offline:
        try:
            params = {
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation",
                "daily": "precipitation_sum",
                "forecast_days": 1,
                "timezone": "auto",
            }
            resp = requests.get(OPEN_METEO_URL, params=params, timeout=8)
            resp.raise_for_status()
            data = resp.json()

            current = data.get("current", {})
            daily_precip = data.get("daily", {}).get("precipitation_sum", [0.0])
            day_rain = float(daily_precip[0] or 0.0) if daily_precip else 0.0
            now_rain = float(current.get("precipitation") or 0.0)

            weather = {
                "rainfall": round(max(now_rain, day_rain), 2),
                "wind": round(float(current.get("wind_speed_10m") or 0.0), 2),
                "temp": round(float(current.get("temperature_2m") or 25.0), 2),
                "humidity": round(float(current.get("relative_humidity_2m") or 50.0), 2),
            }
            return weather, "Live (Open-Meteo)"
        except Exception:
            pass

    fallback_weather = {"rainfall": 14.5, "wind": 18.2, "temp": 27.4, "humidity": 72.0}
    return fallback_weather, "Offline Cache"


def fetch_fire_hotspots(offline: bool = False, max_rows: int = 150) -> tuple[pd.DataFrame, str]:
    """Fetch active thermal hotspots (FRP) from NASA FIRMS with local CSV fallback."""
    if not offline:
        try:
            resp = requests.get(FIRMS_PUBLIC_CSV_URL, timeout=6)
            resp.raise_for_status()
            if "latitude" in resp.text[:200].lower():
                df = pd.read_csv(io.StringIO(resp.text))
                needed = ["latitude", "longitude", "frp", "acq_date", "confidence"]
                if all(col in df.columns for col in needed):
                    df = df[needed].dropna(subset=["latitude", "longitude", "frp"])
                    df = df.sort_values("frp", ascending=False).head(max_rows).reset_index(drop=True)
                    df["region"] = "NASA VIIRS Live Detection"
                    return df, "Live (NASA FIRMS)"
        except Exception:
            pass

    if FIRMS_SAMPLE_PATH.exists():
        df = pd.read_csv(FIRMS_SAMPLE_PATH)
        return df, "Offline Cache (NASA FIRMS Sample)"

    empty_df = pd.DataFrame(columns=["latitude", "longitude", "frp", "acq_date", "confidence", "region"])
    return empty_df, "Offline Cache (Empty)"


def get_nearby_max_frp(lat: float, lon: float, fires_df: pd.DataFrame, radius_deg: float = 2.0) -> float:
    """
    Find the highest Fire Radiative Power (MW) within ~220 km (2 degrees) of (lat, lon).
    Returns 0.0 if no active fire hotspot is nearby.
    """
    if fires_df.empty:
        return 0.0

    nearby = fires_df[
        (fires_df["latitude"].sub(lat).abs() <= radius_deg)
        & (fires_df["longitude"].sub(lon).abs() <= radius_deg)
    ]
    if nearby.empty:
        return 0.0
    return round(float(nearby["frp"].max()), 2)


if __name__ == "__main__":
    quakes, q_src = fetch_earthquakes(min_magnitude=3.0)
    print(f"Earthquakes [{q_src}]: {len(quakes)} events | Top: {quakes.iloc[0]['place']} (M{quakes.iloc[0]['magnitude']})")

    weather, w_src = fetch_weather(lat=23.8315, lon=91.2868)
    print(f"Agartala Weather [{w_src}]: {weather}")

    fires, f_src = fetch_fire_hotspots()
    nearby_frp = get_nearby_max_frp(23.8315, 91.2868, fires)
    print(f"Fire Hotspots [{f_src}]: {len(fires)} points | Nearby Max FRP: {nearby_frp} MW")

    # Quick offline mode sanity check
    _, off_src = fetch_weather(23.8315, 91.2868, offline=True)
    print(f"Offline Toggle Check: {off_src}")