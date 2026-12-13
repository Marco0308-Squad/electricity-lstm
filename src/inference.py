"""Shared inference helpers (used by forecast.py and the web app)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .features import calendar_features
from .model import LoadLSTM


def load_model(path: str | Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = LoadLSTM(**checkpoint["model"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def forecast_next(model: LoadLSTM, checkpoint: dict, df: pd.DataFrame) -> dict:
    """Forecast the next `horizon` hours from the tail of a load dataframe."""
    window = int(checkpoint["window"])
    horizon = int(checkpoint["model"]["horizon"])
    scaler = checkpoint["scaler"]

    if len(df) < window:
        raise ValueError(f"Need at least {window} rows of history, got {len(df)}.")

    tail = df.tail(window).reset_index(drop=True)
    load = tail["load"].to_numpy(dtype=np.float64)
    scaled = (load - scaler["mean"]) / scaler["std"]
    feats = calendar_features(pd.DatetimeIndex(tail["timestamp"]))
    x = np.column_stack([scaled, feats]).astype(np.float32)[None, ...]

    with torch.no_grad():
        pred = model(torch.from_numpy(x)).numpy()[0]

    forecast = pred * scaler["std"] + scaler["mean"]
    origin = pd.Timestamp(tail["timestamp"].iloc[-1])
    future = pd.date_range(origin + pd.Timedelta(hours=1), periods=horizon, freq="h")

    return {
        "tail": tail,
        "load": load,
        "future": future,
        "forecast": forecast,
        "origin": origin,
        "horizon": horizon,
        "unit": checkpoint.get("unit", "load"),
    }
