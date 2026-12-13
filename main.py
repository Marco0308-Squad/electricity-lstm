"""End-to-end pipeline: data -> windows -> LSTM -> evaluation -> report.

Usage
-----
    python main.py                          # synthetic data, defaults
    python main.py --epochs 60 --hidden 96  # slightly bigger model
    python main.py --csv data/my_load.csv   # your own dataset

Outputs
-------
    data/load.csv              the data used for the run
    models/lstm.pt             best checkpoint (weights + config + scaler)
    report/metrics.json        all metrics and run settings
    report/loss.png            training curves
    report/forecast.png        day-ahead forecasts vs actual on the test week
    report/horizon_error.png   MAE by forecast step vs the baseline
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src import data as datamod
from src.evaluate import (
    mean_naive,
    predict,
    regression_metrics,
    save_forecast_plot,
    save_horizon_error_plot,
    save_loss_plot,
    seasonal_naive,
)
from src.features import build_windows
from src.model import LoadLSTM
from src.train import TrainConfig, train_model

ROOT = Path(__file__).resolve().parent


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Electricity consumption forecasting with an LSTM")
    p.add_argument("--csv", type=str, default=None, help="use a real CSV instead of synthetic data")
    p.add_argument("--time-col", type=str, default=None, help="timestamp column name in the CSV")
    p.add_argument("--load-col", type=str, default=None, help="load column name in the CSV")
    p.add_argument("--unit", type=str, default=None, help="load unit label for plots (default: MW for synthetic)")
    p.add_argument("--days", type=int, default=1095, help="days of synthetic data (default: 1095 = 3 years)")
    p.add_argument("--window", type=int, default=168, help="hours of history per sample (default: 168 = 1 week)")
    p.add_argument("--horizon", type=int, default=24, help="hours to forecast (default: 24)")
    p.add_argument("--hidden", type=int, default=64, help="LSTM hidden size")
    p.add_argument("--layers", type=int, default=2, help="number of LSTM layers")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-holidays", action="store_true", help="disable the holiday feature")
    p.add_argument("--outdir", type=str, default=str(ROOT))
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    out = Path(args.outdir)
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "models").mkdir(exist_ok=True)
    (out / "report").mkdir(exist_ok=True)

    # ---------------------------------------------------------------- data
    if args.csv:
        df = datamod.load_csv(args.csv, time_col=args.time_col, load_col=args.load_col)
        source = f"csv:{args.csv}"
        unit = args.unit or "load"
    else:
        df = datamod.synthetic_load(days=args.days, seed=args.seed)
        source = "synthetic"
        unit = args.unit or "MW"

    df = df.reset_index(drop=True)
    df.to_csv(out / "data" / "load.csv", index=False)

    print(f"\nDataset   {source}: {len(df):,} rows, "
          f"{df['timestamp'].min():%Y-%m-%d} -> {df['timestamp'].max():%Y-%m-%d}"
          f"{'' if args.csv else ' (synthetic, seed=' + str(args.seed) + ')'}")

    # ------------------------------------------------------------- windows
    dataset = build_windows(
        df,
        window=args.window,
        horizon=args.horizon,
        use_holidays=not args.no_holidays,
    )
    splits = dataset["splits"]
    scaler = dataset["scaler"]
    mean, std = scaler["mean"], scaler["std"]
    n_features = len(dataset["feature_names"])

    print(
        "Windows   " + " | ".join(f"{k} {len(v['X']):,}" for k, v in splits.items())
        + f"  (window={args.window}h, horizon={args.horizon}h, features={n_features})"
    )

    # --------------------------------------------------------------- model
    model = LoadLSTM(
        n_features=n_features,
        hidden_size=args.hidden,
        num_layers=args.layers,
        horizon=args.horizon,
        dropout=args.dropout,
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model     LoadLSTM: {n_params:,} trainable parameters\n")

    cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        seed=args.seed,
    )
    result = train_model(model, splits["train"], splits["val"], cfg)
    model = result["model"]
    print(
        f"\nTrained   {result['epochs_run']} epochs in {result['train_seconds']}s, "
        f"best epoch {result['best_epoch']} (val MSE {result['best_val_loss']:.4f})"
    )

    # ----------------------------------------------------------- predictions
    test = splits["test"]
    pred_scaled = predict(model, test["X"], device=result["device"])
    y_pred = pred_scaled * std + mean
    y_true = test["y_raw"]
    load = dataset["load"]
    t_index = test["index"]

    predictions = {
        "LSTM": y_pred,
        "naive_24h": seasonal_naive(load, t_index, args.horizon, 24),
        "naive_168h": seasonal_naive(load, t_index, args.horizon, 168),
        "mean_24h": mean_naive(load, t_index, args.horizon, 24),
    }
    metrics = {name: regression_metrics(y_true, pred) for name, pred in predictions.items()}

    best_baseline = min(
        (m["MAE"], name) for name, m in metrics.items() if name != "LSTM"
    )
    lift = 100 * (best_baseline[0] - metrics["LSTM"]["MAE"]) / best_baseline[0]

    print(f"\nTest metrics ({unit}, {len(y_true):,} windows, "
          f"{test['start_time'].min():%Y-%m-%d} -> {test['start_time'].max():%Y-%m-%d})")
    print(f"  {'model':<12}{'MAE':>8}{'RMSE':>8}{'MAPE':>9}{'R2':>8}")
    for name, m in metrics.items():
        print(f"  {name:<12}{m['MAE']:>8.3f}{m['RMSE']:>8.3f}{m['MAPE_pct']:>8.2f}%{m['R2']:>8.4f}")
    print(f"  LSTM improves MAE by {lift:.1f}% over the best baseline ({best_baseline[1]}).")

    # --------------------------------------------------------------- report
    save_loss_plot(result["history"], out / "report" / "loss.png")
    save_forecast_plot(
        pd.DatetimeIndex(test["start_time"]),
        y_true,
        y_pred,
        predictions["naive_24h"],
        out / "report" / "forecast.png",
        unit=unit,
    )
    save_horizon_error_plot(
        y_true, y_pred, predictions["naive_24h"], out / "report" / "horizon_error.png", unit=unit
    )

    torch.save(
        {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "model": {
                "n_features": n_features,
                "hidden_size": args.hidden,
                "num_layers": args.layers,
                "horizon": args.horizon,
                "dropout": args.dropout,
            },
            "window": args.window,
            "feature_names": dataset["feature_names"],
            "scaler": scaler,
            "unit": unit,
        },
        out / "models" / "lstm.pt",
    )

    report = {
        "data": {
            "source": source,
            "rows": int(len(df)),
            "start": str(df["timestamp"].min()),
            "end": str(df["timestamp"].max()),
            "unit": unit,
        },
        "settings": {
            "window": args.window,
            "horizon": args.horizon,
            "hidden_size": args.hidden,
            "num_layers": args.layers,
            "dropout": args.dropout,
            "features": dataset["feature_names"],
            "scaler": scaler,
            "seed": args.seed,
            "params": n_params,
        },
        "training": {
            "epochs_run": result["epochs_run"],
            "best_epoch": result["best_epoch"],
            "best_val_loss": result["best_val_loss"],
            "seconds": result["train_seconds"],
            "history": result["history"],
        },
        "test": metrics,
        "improvement_over_best_baseline_pct": round(float(lift), 2),
    }
    with open(out / "report" / "metrics.json", "w") as fh:
        json.dump(report, fh, indent=2)

    print(f"\nSaved     data/load.csv, models/lstm.pt and report/*.png + report/metrics.json")
    print(f"Next      python forecast.py --data data/load.csv --model models/lstm.pt\n")
    return report


if __name__ == "__main__":
    main()
