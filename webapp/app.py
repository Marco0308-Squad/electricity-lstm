"""Flask web app: next-day electricity load forecast dashboard.

Run from the project root:
    python webapp/app.py
Then open http://127.0.0.1:5000
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_csv  # noqa: E402
from src.inference import forecast_next, load_model  # noqa: E402

app = Flask(__name__, static_folder="static", template_folder="templates")

CKPT_PATH = ROOT / "models" / "lstm.pt"
DATA_PATH = ROOT / "data" / "load.csv"
METRICS_PATH = ROOT / "report" / "metrics.json"

_state: dict | None = None


def get_state() -> dict:
    """Load model, data and metrics once, then reuse."""
    global _state
    if _state is not None:
        return _state

    if not CKPT_PATH.exists() or not DATA_PATH.exists():
        raise FileNotFoundError(
            "Model or data not found. Run `python main.py` in the project root first."
        )

    model, checkpoint = load_model(CKPT_PATH)
    df = load_csv(DATA_PATH)
    result = forecast_next(model, checkpoint, df)

    metrics = None
    if METRICS_PATH.exists():
        with open(METRICS_PATH) as fh:
            report = json.load(fh)
        metrics = {
            "test": report.get("test"),
            "improvement_pct": report.get("improvement_over_best_baseline_pct"),
        }

    _state = {
        "result": result,
        "df": df,
        "checkpoint": checkpoint,
        "metrics": metrics,
        "n_params": sum(p.numel() for p in model.parameters()),
    }
    return _state


def _points(times, values) -> list[dict]:
    return [
        {"t": pd.Timestamp(t).isoformat(), "v": round(float(v), 3)}
        for t, v in zip(times, values)
    ]


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/forecast")
def api_forecast():
    try:
        state = get_state()
    except FileNotFoundError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503

    result = state["result"]
    forecast = result["forecast"]
    future = result["future"]
    tail = result["tail"]
    df = state["df"]
    ckpt = state["checkpoint"]

    peak_i = int(forecast.argmax())
    avg = float(forecast.mean())

    payload = {
        "ok": True,
        "unit": result["unit"],
        "origin": pd.Timestamp(result["origin"]).isoformat(),
        "history": _points(tail["timestamp"].iloc[-72:], result["load"][-72:]),
        "forecast": _points(future, forecast),
        "summary": {
            "peak": round(float(forecast.max()), 2),
            "peak_at": pd.Timestamp(future[peak_i]).isoformat(),
            "average": round(avg, 2),
            "energy": round(float(forecast.sum()), 1),  # hourly MW -> MWh
            "min": round(float(forecast.min()), 2),
        },
        "model": {
            "hidden": ckpt["model"]["hidden_size"],
            "layers": ckpt["model"]["num_layers"],
            "window": ckpt["window"],
            "horizon": result["horizon"],
            "params": int(state["n_params"]),
        },
        "data": {
            "rows": int(len(df)),
            "start": pd.Timestamp(df["timestamp"].iloc[0]).isoformat(),
            "end": pd.Timestamp(df["timestamp"].iloc[-1]).isoformat(),
            "source": "synthetic" if "is_holiday" in df.columns else "csv",
        },
        "metrics": state["metrics"],
    }
    return jsonify(payload)


@app.get("/api/health")
def api_health():
    return jsonify({"ok": True})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
