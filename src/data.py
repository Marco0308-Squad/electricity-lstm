"""Dataset creation and loading for hourly electricity load.

The project ships with a *synthetic* generator so it runs offline and is
fully reproducible.  The generator mimics the structure of real hourly
demand: a double daily peak, a weekly cycle, seasonal heating/cooling
driven by temperature, public holidays, weather persistence and
occasional spikes.

To use real data instead, call :func:`load_csv` (see README) - the rest
of the pipeline is unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar


def _gauss(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def _ar1(rng: np.random.Generator, n: int, phi: float, sigma: float) -> np.ndarray:
    """First-order autoregressive noise (persistence / weather spells)."""
    out = np.empty(n, dtype=np.float64)
    out[0] = rng.normal(0.0, sigma / np.sqrt(max(1.0 - phi**2, 1e-9)))
    eps = rng.normal(0.0, sigma, n)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + eps[i]
    return out


def _us_holidays(index: pd.DatetimeIndex) -> np.ndarray:
    """Boolean mask of US federal holidays (used as a demand driver)."""
    cal = USFederalHolidayCalendar()
    holidays = cal.holidays(start=index.min().normalize(), end=index.max().normalize())
    return np.asarray(index.normalize().isin(holidays))


def synthetic_load(start: str = "2023-01-01", days: int = 1095, seed: int = 7) -> pd.DataFrame:
    """Generate a realistic hourly load series (unit: MW, town-sized grid)."""
    rng = np.random.default_rng(seed)
    index = pd.date_range(start=start, periods=days * 24, freq="h")
    n = len(index)

    hour = index.hour.to_numpy() + index.minute.to_numpy() / 60.0
    dow = index.dayofweek.to_numpy()
    doy = index.dayofyear.to_numpy()
    year_frac = (doy - 1) / 365.25
    weekend = (dow >= 5).astype(float)
    holiday = _us_holidays(index).astype(float)

    # Temperature (deg C): seasonal cycle plus persistent weather anomalies.
    temp = 13 + 11 * np.sin(2 * np.pi * (year_frac - 0.28)) + _ar1(rng, n, 0.979, 0.62)
    heating = np.clip(16 - temp, 0, None)     # demand below 16 C
    cooling = np.clip(temp - 21, 0, None)     # demand above 21 C
    weather = 1 + 0.008 * heating + 0.014 * cooling

    # Daily shape: morning and evening peaks, small midday bump.
    daily = (
        0.62
        + 0.50 * _gauss(hour, 8.0, 1.9)
        + 0.85 * _gauss(hour, 19.0, 2.6)
        + 0.20 * _gauss(hour, 13.0, 3.2)
    )
    # Weekends: later, weaker morning peak, stronger midday plateau.
    daily += weekend * (0.15 * _gauss(hour, 12.5, 3.5) - 0.22 * _gauss(hour, 8.0, 2.0))

    # Persistent day-to-day level (small random level shifts).
    day_level = np.repeat(_ar1(rng, days, 0.55, 0.025), 24)[:n]

    # Occasional evening events (industrial start-ups, sports, outages...).
    events = np.ones(n)
    for day in rng.choice(days, size=int(rng.binomial(days, 0.05)), replace=False):
        h0 = int(rng.integers(17, 21))
        dur = int(rng.integers(2, 6))
        events[day * 24 + h0 : day * 24 + h0 + dur] *= 1 + rng.uniform(0.08, 0.22)

    # Measurement + load noise.
    noise = _ar1(rng, n, 0.70, 0.012) + rng.normal(0.0, 0.008, n)

    load = (
        14.0
        * daily
        * weather
        * (1 - 0.18 * holiday)
        * (1 + day_level)
        * events
        * (1 + noise)
    )
    load = np.clip(load, 1.0, None)

    return pd.DataFrame(
        {
            "timestamp": index,
            "load": np.round(load, 3),
            "is_holiday": holiday.astype(int),
            "temperature_c": np.round(temp, 2),
        }
    )


def load_csv(
    path: str,
    time_col: str | None = None,
    load_col: str | None = None,
) -> pd.DataFrame:
    """Load a real dataset from CSV.

    Any file with a timestamp column and a numeric load column works.
    Columns are auto-detected by name (date/time/timestamp and
    load/power/demand/consumption/value), otherwise the first datetime
    and first numeric column are used.  Data is sorted, de-duplicated and
    resampled to hourly means when it is finer than hourly.
    """
    df = pd.read_csv(path)

    # Some exports use ';' or a single quoted column (common in UCI files).
    if df.shape[1] == 1:
        df = pd.read_csv(path, sep=";")

    df = _combine_date_time(df)

    time_col = time_col or _detect_time_col(df)
    if time_col is None:
        raise ValueError(
            "Could not find a timestamp column. Pass --time-col explicitly."
        )
    load_col = load_col or _detect_load_col(df, exclude=time_col)
    if load_col is None:
        raise ValueError(
            "Could not find a numeric load column. Pass --load-col explicitly."
        )

    df = df[[time_col, load_col]].rename(columns={time_col: "timestamp", load_col: "load"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["load"] = pd.to_numeric(df["load"], errors="coerce")
    df = (
        df.dropna()
        .sort_values("timestamp")
        .drop_duplicates("timestamp")
        .reset_index(drop=True)
    )
    if df.empty:
        raise ValueError("No valid rows after parsing timestamps/load values.")

    # Resample minute-level data to hourly means; leave coarser data alone.
    median_step = df["timestamp"].diff().median()
    if pd.notna(median_step) and median_step < pd.Timedelta("90min"):
        df = (
            df.set_index("timestamp")
            .resample("h")
            .mean()
            .interpolate(limit=2)
            .dropna()
            .reset_index()
        )

    if len(df) < 24 * 7:
        raise ValueError("Need at least one week of hourly data to train.")
    return df


def _combine_date_time(df: pd.DataFrame) -> pd.DataFrame:
    """Join separate date and time columns (e.g. UCI household dataset)."""
    names = {str(c).strip().lower(): c for c in df.columns}
    time_col = names.get("time") or names.get("hour")
    date_col = next(
        (c for n, c in names.items() if ("date" in n or n == "day") and n not in ("time", "hour")),
        None,
    )
    if time_col is None or date_col is None:
        return df
    if pd.to_datetime(df[time_col].astype(str), format="%H:%M:%S", errors="coerce").isna().mean() > 0.2:
        return df

    # Infer day-first vs month-first from unambiguous values (>12), default day-first.
    parts = df[date_col].astype(str).str.extract(r"^(\d{1,2})[/\-.](\d{1,2})[/\-.]")
    a = pd.to_numeric(parts[0], errors="coerce")
    b = pd.to_numeric(parts[1], errors="coerce")
    dayfirst = True if (a > 12).any() else (False if (b > 12).any() else True)

    combined = pd.to_datetime(
        df[date_col].astype(str) + " " + df[time_col].astype(str),
        dayfirst=dayfirst,
        errors="coerce",
    )
    if combined.isna().mean() > 0.2:
        return df

    out = df.drop(columns=[time_col, date_col]).copy()
    out.insert(0, "timestamp", combined)
    return out


def _detect_time_col(df: pd.DataFrame) -> str | None:
    for col in df.columns:
        name = str(col).lower()
        if any(k in name for k in ("time", "date", "timestamp")):
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().mean() > 0.8:
                return col
    for col in df.columns:
        if pd.to_datetime(df[col], errors="coerce").notna().mean() > 0.8:
            return col
    return None


def _detect_load_col(df: pd.DataFrame, exclude: str) -> str | None:
    numeric = [
        c
        for c in df.columns
        if c != exclude and pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.8
    ]
    for col in numeric:
        if any(k in str(col).lower() for k in ("load", "power", "demand", "consumption", "mw", "kw", "value")):
            return col
    return numeric[0] if numeric else None
