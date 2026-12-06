"""
Download historical hourly weather (ERA5 via Open-Meteo Archive API) for three
core PJME metropolitan load centers (Philadelphia, Newark, Baltimore), convert
UTC timestamps to US/Eastern prevailing `period_start`, align to pjme_clean.csv,
and save data/processed/pjme_weather_hourly.csv.gz.
"""
from pathlib import Path
import json
import time
import urllib.request

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent
CLEAN_PATH   = PROJECT_ROOT / "data" / "processed" / "pjme_clean.csv"
OUT_PATH     = PROJECT_ROOT / "data" / "processed" / "pjme_weather_hourly.csv.gz"

STATIONS = [
    ("philadelphia", 39.9526, -75.1652),
    ("newark",       40.7357, -74.1724),
    ("baltimore",    39.2904, -76.6122),
]

CHUNKS = [
    ("2002-01-01", "2006-12-31"),
    ("2007-01-01", "2011-12-31"),
    ("2012-01-01", "2016-12-31"),
    ("2017-01-01", "2018-08-04"),
]

VARS = ["temperature_2m", "relative_humidity_2m", "dew_point_2m", "wind_speed_10m", "precipitation"]


def fetch_station(name: str, lat: float, lon: float) -> pd.DataFrame:
    frames = []
    for s_dt, e_dt in CHUNKS:
        url = (
            "https://archive-api.open-meteo.com/v1/archive"
            f"?latitude={lat}&longitude={lon}"
            f"&start_date={s_dt}&end_date={e_dt}"
            f"&hourly={','.join(VARS)}&timezone=UTC"
        )
        for attempt in range(3):
            try:
                raw = urllib.request.urlopen(url, timeout=45).read()
                data = json.loads(raw)["hourly"]
                frames.append(pd.DataFrame(data))
                break
            except Exception as exc:
                if attempt == 2:
                    raise RuntimeError(f"Failed {name} {s_dt}..{e_dt}: {exc}") from exc
                time.sleep(2.0)
    df = pd.concat(frames, ignore_index=True)
    df["utc_time"] = pd.to_datetime(df["time"], utc=True)
    df["period_start"] = df["utc_time"].dt.tz_convert("America/New_York").dt.tz_localize(None)
    # Average repeated fall-DST hour to match Phase 0's prevailing-time grid
    df = df.groupby("period_start")[VARS].mean().sort_index()
    print(f"  Fetched {name:12s}: {len(df):,} local hours ({df.index.min()} -> {df.index.max()})")
    return df


def main():
    clean = pd.read_csv(CLEAN_PATH, parse_dates=["Datetime"]).set_index("Datetime")
    clean_ps = clean.index - pd.Timedelta(hours=1)

    station_dfs = [fetch_station(n, lat, lon) for n, lat, lon in STATIONS]
    # Composite mean across the 3 PJME metro hubs
    comp = sum(station_dfs) / len(station_dfs)
    comp = comp.reindex(clean_ps).interpolate(method="time", limit=3, limit_area="inside")
    assert comp.notna().all().all(), f"NaNs remain in weather composite: {comp.isna().sum().to_dict()}"

    # Add standard US utility degree-hours (base 65 F = 18.3333 C)
    temp_f = comp["temperature_2m"] * 9.0 / 5.0 + 32.0
    comp["temp_F"] = temp_f
    comp["HDD_65F"] = np.maximum(0.0, 65.0 - temp_f)
    comp["CDD_65F"] = np.maximum(0.0, temp_f - 65.0)
    comp.insert(0, "Datetime", clean.index)
    comp.insert(1, "period_start", clean_ps)

    comp.to_csv(OUT_PATH, index=False, float_format="%.4f", compression="gzip")
    print(f"\n[saved] {OUT_PATH.relative_to(PROJECT_ROOT)}  shape={comp.shape}")
    print(comp[["temperature_2m", "relative_humidity_2m", "dew_point_2m", "wind_speed_10m",
                "precipitation", "HDD_65F", "CDD_65F"]].describe().round(2).to_string())


if __name__ == "__main__":
    main()
