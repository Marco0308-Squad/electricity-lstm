"""Forecast the next 24 h from the tail of a data file.

    python forecast.py --data data/load.csv --model models/lstm.pt

Prints the forecast, writes report/next_day.csv and report/next_day.png.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_csv
from src.evaluate import save_forecast_output
from src.inference import forecast_next, load_model

ROOT = Path(__file__).resolve().parent


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Next-day load forecast from a trained checkpoint")
    p.add_argument("--data", type=str, default=str(ROOT / "data" / "load.csv"))
    p.add_argument("--model", type=str, default=str(ROOT / "models" / "lstm.pt"))
    p.add_argument("--out", type=str, default=str(ROOT / "report" / "next_day.csv"))
    return p.parse_args(argv)


def main(argv=None) -> pd.DataFrame:
    args = parse_args(argv)

    model, checkpoint = load_model(args.model)
    df = load_csv(args.data)
    result = forecast_next(model, checkpoint, df)

    forecast = result["forecast"]
    future = result["future"]
    load = result["load"]
    out = pd.DataFrame({"timestamp": future, "forecast": np.round(forecast, 3)})

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    save_forecast_output(
        pd.DatetimeIndex(result["tail"]["timestamp"].iloc[-48:]),
        load[-48:],
        future,
        forecast,
        out_path.with_suffix(".png"),
        unit=result["unit"],
    )

    print(f"\nNext-day forecast ({result['unit']}), origin {result['origin']:%Y-%m-%d %H:%M}")
    print(f"  {'hour':<20}{'load':>10}")
    for ts, value in zip(future, forecast):
        print(f"  {ts:%a %d %b %H:%M}    {value:>8.2f}")

    print(f"\nSaved {out_path} and {out_path.with_suffix('.png')}")
    return out


if __name__ == "__main__":
    main()
