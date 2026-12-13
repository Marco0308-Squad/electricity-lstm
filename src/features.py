"""Calendar features, scaling and sliding-window construction.

Each sample is a (window x features) matrix of past observations plus a
vector of ``horizon`` future load values:

    X[t] = [load(t-window+1) ... load(t)]  +  calendar features
    y[t] = [load(t+1) ... load(t+horizon)]

Using one week (168 h) of history to predict the next 24 h lets the model
see a full weekly cycle before forecasting a full day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from pandas.tseries.holiday import USFederalHolidayCalendar

CALENDAR_FEATURES = [
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
    "is_weekend",
    "is_holiday",
]


def calendar_features(index: pd.DatetimeIndex, use_holidays: bool = True) -> np.ndarray:
    """Cyclic and binary calendar features, shape (n, 8)."""
    hour = index.hour.to_numpy() + index.minute.to_numpy() / 60.0
    dow = index.dayofweek.to_numpy()
    doy = index.dayofyear.to_numpy()

    cols = [
        np.sin(2 * np.pi * hour / 24.0),
        np.cos(2 * np.pi * hour / 24.0),
        np.sin(2 * np.pi * dow / 7.0),
        np.cos(2 * np.pi * dow / 7.0),
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
        (dow >= 5).astype(np.float64),
    ]

    if use_holidays:
        cal = USFederalHolidayCalendar()
        holidays = cal.holidays(start=index.min().normalize(), end=index.max().normalize())
        cols.append(index.normalize().isin(holidays).astype(np.float64))
    else:
        cols.append(np.zeros(len(index)))

    return np.column_stack(cols).astype(np.float32)


def build_windows(
    df: pd.DataFrame,
    window: int = 168,
    horizon: int = 24,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    use_holidays: bool = True,
) -> dict:
    """Turn a load series into scaled train/val/test windows.

    Splits are chronological and made on the *target end time*, so no
    window in train/val contains information from the following split.
    Load scaling uses training statistics only.
    """
    timestamps = pd.DatetimeIndex(df["timestamp"])
    load = df["load"].to_numpy(dtype=np.float64)
    n = len(load)

    n_samples = n - window - horizon + 1
    if n_samples <= 0:
        raise ValueError(
            f"Series too short ({n} rows) for window={window}, horizon={horizon}."
        )

    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    # Scale only the load channel; calendar features are already in [-1, 1].
    mean = float(load[:train_end].mean())
    std = float(load[:train_end].std()) or 1.0
    load_scaled = ((load - mean) / std).astype(np.float32)

    feats = calendar_features(timestamps, use_holidays=use_holidays)
    matrix = np.column_stack([load_scaled, feats]).astype(np.float32)

    X = sliding_window_view(matrix, window, axis=0)[:n_samples].transpose(0, 2, 1)
    y = sliding_window_view(load_scaled, horizon)[window : window + n_samples]
    y_raw = sliding_window_view(load, horizon)[window : window + n_samples]

    target_index = np.arange(window, window + n_samples)
    start_time = timestamps[target_index]
    end_time = timestamps[target_index + horizon - 1]

    split_time = timestamps[train_end]
    val_time = timestamps[val_end]

    masks = {
        "train": end_time < split_time,
        "val": (end_time >= split_time) & (end_time < val_time),
        "test": end_time >= val_time,
    }

    splits = {}
    for name, mask in masks.items():
        if not mask.any():
            raise ValueError(f"Split '{name}' is empty - the series may be too short.")
        splits[name] = {
            "X": np.ascontiguousarray(X[mask], dtype=np.float32),
            "y": np.ascontiguousarray(y[mask], dtype=np.float32),
            "y_raw": np.ascontiguousarray(y_raw[mask], dtype=np.float64),
            "start_time": start_time[mask],
            "index": target_index[mask],
        }

    return {
        "splits": splits,
        "load": load,
        "timestamps": timestamps,
        "scaler": {"mean": mean, "std": std},
        "feature_names": ["load", *CALENDAR_FEATURES],
        "window": window,
        "horizon": horizon,
    }
