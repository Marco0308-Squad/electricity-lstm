"""Evaluation metrics, baselines and plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

INK = "#1b1b1f"
ACCENT = "#2f6feb"
MUTED = "#8b9096"
GRID = "#d9dde3"


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "grid.alpha": 0.7,
            "legend.frameon": False,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )


def predict(model: torch.nn.Module, X: np.ndarray, batch_size: int = 256, device: str = "cpu") -> np.ndarray:
    model.eval()
    model.to(device)
    outputs = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[i : i + batch_size]).float().to(device)
            outputs.append(model(xb).cpu().numpy())
    return np.concatenate(outputs, axis=0)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_pred - y_true
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "MAE": round(float(np.mean(np.abs(err))), 4),
        "RMSE": round(float(np.sqrt(np.mean(err**2))), 4),
        "MAPE_pct": round(float(np.mean(np.abs(err) / np.maximum(np.abs(y_true), 1e-8)) * 100), 3),
        "R2": round(1 - ss_res / ss_tot, 4) if ss_tot > 0 else 0.0,
    }


def seasonal_naive(load: np.ndarray, target_index: np.ndarray, horizon: int, lag: int) -> np.ndarray:
    """y_hat[k] = load[t + k - lag], the standard seasonal-naive benchmark."""
    steps = np.arange(horizon)
    return load[target_index[:, None] + steps[None, :] - lag]


def mean_naive(load: np.ndarray, target_index: np.ndarray, horizon: int, lag: int = 24) -> np.ndarray:
    """Repeat the mean of the last `lag` observed values for every step."""
    start = target_index - lag
    hist = np.stack([load[i : i + lag] for i in start])
    return np.repeat(hist.mean(axis=1, keepdims=True), horizon, axis=1)


def save_loss_plot(history: dict, path: str | Path) -> None:
    _style()
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    epochs = history["epoch"]
    ax.plot(epochs, history["train_loss"], color=MUTED, lw=1.4, label="train")
    ax.plot(epochs, history["val_loss"], color=ACCENT, lw=1.8, label="validation")
    best = int(np.argmin(history["val_loss"]))
    ax.scatter([epochs[best]], [history["val_loss"][best]], s=28, color=ACCENT, zorder=5)
    ax.annotate(
        f"best epoch {epochs[best]}",
        (epochs[best], history["val_loss"][best]),
        textcoords="offset points",
        xytext=(8, 6),
        fontsize=8.5,
        color=INK,
    )
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE (scaled load)")
    ax.set_title("Training and validation loss")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _select_daily_origins(start_time: pd.DatetimeIndex, days: int) -> np.ndarray:
    idx = np.where((start_time.hour == 0) & (start_time.minute == 0))[0]
    if len(idx) == 0:  # fallback: pick one window per day
        idx = np.unique(pd.DatetimeIndex(start_time).normalize(), return_index=True)[1]
    return idx[-days:]


def save_forecast_plot(
    start_time: pd.DatetimeIndex,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    baseline: np.ndarray,
    path: str | Path,
    unit: str = "MW",
    days: int = 7,
) -> None:
    """Stitch 24 h-ahead forecasts into one continuous week for the test tail."""
    _style()
    horizon = y_true.shape[1]
    sel = _select_daily_origins(pd.DatetimeIndex(start_time), days)

    times, actual, pred, base = [], [], [], []
    for i in sel:
        t = pd.date_range(start_time[i], periods=horizon, freq="h")
        times.append(t)
        actual.append(y_true[i])
        pred.append(y_pred[i])
        base.append(baseline[i])

    times = pd.DatetimeIndex(np.concatenate([t.values for t in times]))
    actual = np.concatenate(actual)
    pred = np.concatenate(pred)
    base = np.concatenate(base)

    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    ax.plot(times, actual, color=INK, lw=1.6, label="actual")
    ax.plot(times, pred, color=ACCENT, lw=1.8, label="LSTM (24 h ahead)")
    ax.plot(times, base, color=MUTED, lw=1.2, ls="--", label="seasonal naive (24 h)")
    ax.set_ylabel(f"load ({unit})")
    ax.set_title("Day-ahead forecasts on the held-out test week")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.legend(loc="upper left", ncol=3, fontsize=8.5)
    fig.autofmt_xdate(rotation=0, ha="center")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_horizon_error_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    baseline: np.ndarray,
    path: str | Path,
    unit: str = "MW",
) -> None:
    """Mean absolute error by forecast step (hour of the day)."""
    _style()
    mae_model = np.mean(np.abs(y_pred - y_true), axis=0)
    mae_base = np.mean(np.abs(baseline - y_true), axis=0)
    hours = np.arange(len(mae_model))

    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    width = 0.4
    ax.bar(hours - width / 2, mae_base, width, color=GRID, label="seasonal naive")
    ax.bar(hours + width / 2, mae_model, width, color=ACCENT, label="LSTM")
    ax.set_xlabel("forecast step (hour ahead)")
    ax.set_ylabel(f"MAE ({unit})")
    ax.set_title("Error by forecast horizon")
    ax.set_xticks(hours[::2])
    ax.legend(loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_forecast_output(
    history_time: pd.DatetimeIndex,
    history_load: np.ndarray,
    future_time: pd.DatetimeIndex,
    forecast: np.ndarray,
    path: str | Path,
    unit: str = "MW",
) -> None:
    """Plot the last 48 h of known data plus a fresh 24 h forecast."""
    _style()
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.plot(history_time, history_load, color=INK, lw=1.6, label="observed")
    ax.plot(future_time, forecast, color=ACCENT, lw=1.8, marker="o", ms=2.5, label="forecast")
    ax.axvline(future_time[0], color=MUTED, lw=0.9, ls=":")
    ax.set_ylabel(f"load ({unit})")
    ax.set_title("Next-day load forecast")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %H:%M"))
    fig.autofmt_xdate(rotation=30, ha="right")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
