# Electricity Consumption Forecasting with an LSTM

A compact, reproducible mini-project that forecasts **the next 24 hours of hourly
electricity demand** from one week of history, using a small PyTorch LSTM and a
proper time-series evaluation protocol. It runs out of the box on synthetic data
and accepts any real load CSV without code changes.

```
history (168 h) + calendar  ──►  LSTM (2 × 64)  ──►  next 24 h (one shot)
```

---

## 1. Problem

Given the hourly load series up to time *t* (MW), predict the 24 values
`load(t+1) … load(t+24)`.

This is the classic **day-ahead load forecast** that grid operators and energy
suppliers need for scheduling, purchasing and balancing. It is a supervised
regression problem on a strongly seasonal time series: two daily peaks, a weekly
cycle (weekends behave differently), annual heating/cooling effects and holidays.

## 2. Why an LSTM?

| Technique | Fit for this problem |
|---|---|
| **LSTM (used here)** | Learns long-range temporal dependencies (a full week of history), handles nonlinear daily/weekly/seasonal shapes, and can emit all 24 future values at once. |
| SARIMA / SARIMAX | Good classical baseline for a single seasonal cycle; struggles with multiple interacting seasonalities and nonlinear weather effects. |
| Gradient boosting + lag features | Strong tabular baseline; needs manual lag/rolling feature engineering, cannot extrapolate trends well. |
| Temporal Fusion Transformer / N-BEATS | State of the art, but overkill for a mini-project. |

The LSTM's gates (input, forget, output) let it keep relevant history — e.g. the
load at the same hour yesterday and last week — while discarding noise. Here it
is used for **direct multi-step forecasting**: one forward pass produces the whole
24 h block, so errors do not compound the way they do in recursive one-step
forecasting.

## 3. Project structure

```
electricity-lstm/
├── main.py              # full pipeline: data → windows → train → evaluate → plots
├── forecast.py          # load a checkpoint and forecast the next 24 h
├── src/
│   ├── data.py          # synthetic generator + CSV loader/resampler
│   ├── features.py      # calendar features, scaling, sliding windows, splits
│   ├── model.py         # the LSTM
│   ├── train.py         # training loop, early stopping, LR decay
│   ├── evaluate.py      # metrics, baselines, plots
│   └── inference.py     # shared checkpoint loading + next-day forecast
├── webapp/
│   ├── app.py           # Flask server (dashboard + JSON API)
│   ├── templates/index.html
│   └── static/          # style.css, app.js (Chart.js)
├── data/load.csv        # created by main.py (data actually used)
├── models/lstm.pt       # created by main.py (weights + config + scaler)
└── report/
    ├── metrics.json     # all numbers from the run
    ├── loss.png         # train/validation curves
    ├── forecast.png     # day-ahead forecasts vs actual (test week)
    └── horizon_error.png# MAE per forecast step vs baseline
```

## 4. Quickstart

```bash
cd electricity-lstm
python -m venv .venv && source .venv/bin/activate

# CPU-only PyTorch is much smaller; on a GPU machine plain `pip install torch` is fine
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python main.py          # ~9 min on a laptop CPU, seconds on a GPU
python forecast.py      # next-day forecast from the trained checkpoint
python webapp/app.py    # web dashboard on http://127.0.0.1:5000
```

`main.py` prints the metrics table, writes `report/*.png`, `report/metrics.json`
and `models/lstm.pt`. `forecast.py` prints the next 24 hourly values and writes
`report/next_day.csv` + `report/next_day.png`.

### Web dashboard

`python webapp/app.py` starts a small Flask app that loads the trained checkpoint
and shows:

- the last 72 h of observed load plus the next 24 h forecast (Chart.js);
- peak / average / energy cards and a row-by-row hourly table;
- test MAE/RMSE/R² vs the seasonal-naive baselines.

It is backed by a single JSON endpoint, `GET /api/forecast`, so the same backend
can serve any frontend. If the model or data is missing the page says to run
`python main.py` first. The server binds to `127.0.0.1:5000` (change the port in
`webapp/app.py`).

![dashboard](webapp/dashboard.png)

Common options:

```bash
python main.py --epochs 60 --hidden 96 --layers 2   # bigger model
python main.py --window 336                          # two weeks of history
python main.py --no-holidays                         # non-US data
python main.py --csv data/my_load.csv --unit kW      # real data
```

## 5. Data

### Default: synthetic (offline, reproducible)

`src/data.py` generates three years of hourly load (MW) with the structure of a
real distribution feeder:

- double daily peak (morning ~08:00, evening ~19:00) and a midday plateau;
- weekends with a later, flatter morning peak;
- seasonal heating/cooling driven by a temperature series (annual cycle +
  persistent AR(1) weather anomalies);
- US federal holidays (≈18 % demand reduction);
- persistent day-to-day level shifts, occasional 2–5 h evening spikes and
  autocorrelated noise.

It is deliberately **not** real data: results demonstrate the method, not the
behaviour of a specific grid. Everything downstream is source-agnostic.

### Real data

```bash
python main.py --csv path/to/file.csv --time-col timestamp --load-col load_mw --unit MW
```

The loader auto-detects the timestamp and load columns by name
(`date/time`, `load/power/demand/consumption/…`), combines separate `Date` +
`Time` columns, sorts, de-duplicates, drops missing rows and resamples
sub-hourly data to hourly means. Any frequency from hourly to daily works if the
window/horizon are adjusted.

Public sources commonly used for this project:

- **PJM Hourly Energy Consumption** (Kaggle) — several US regions, hourly MW.
- **UCI Individual Household Electric Power Consumption** — minute-level kW,
  resampled to hourly by the loader.
- **ENTSO-E Transparency Platform** — European hourly load, free API key.
- **Open Power System Data** — time series from several European countries.

Holiday flags use the US federal calendar; pass `--no-holidays` elsewhere or
swap the calendar in `src/features.py`.

## 6. Method

1. **Windows** — each sample is `X = 168 h` of history → `y = 24 h` target, built
   with a stride of one hour (≈18 k training samples).
2. **Features per timestep** — standardized load plus 8 calendar features:
   sine/cosine of hour, weekday and day-of-year, weekend flag, holiday flag.
3. **Scaling** — z-score of load fitted on the training region only; metrics are
   reported back in original units.
4. **Split** — chronological 70 / 15 / 15 %, assigned by the *end* of each
   target window so no split leaks into the next. The test set is the last
   ~5.5 months.
5. **Model** — `LSTM(input=9, hidden=64, layers=2, dropout=0.1)` → last hidden
   state → `Linear(64→64) → ReLU → Dropout → Linear(64→24)`. ≈58 k parameters.
6. **Training** — MSE on scaled load, Adam (`lr=1e-3`), gradient clipping at 1.0,
   `ReduceLROnPlateau` (×0.5 after 3 stalled epochs), early stopping with
   patience 10, best-validation weights restored.
7. **Baselines** — seasonal naive at 24 h (same hour yesterday) and 168 h (same
   hour last week), plus "mean of the last 24 h" repeated.
8. **Metrics** — MAE, RMSE, MAPE and R² in MW, averaged over all test windows and
   all 24 steps.

## 7. Results

Default run (`python main.py`: synthetic data, seed 0, 40 epochs, ≈9 min on a
laptop CPU). The test set is the last 15 % of the series (2025-07-18 → 2025-12-30,
3,942 windows); MAE/RMSE are in MW and averaged over all windows and all 24 steps.

| Model (test) | MAE (MW) | RMSE (MW) | MAPE | R² |
|---|---:|---:|---:|---:|
| **LSTM** | **0.459** | **0.654** | **3.28 %** | **0.9745** |
| Seasonal naive, 24 h | 0.817 | 1.169 | 5.57 % | 0.9186 |
| Seasonal naive, 168 h | 0.832 | 1.180 | 5.70 % | 0.9170 |
| Mean of last 24 h | 3.324 | 4.082 | 25.18 % | 0.0069 |

- The LSTM cuts MAE by **43.8 %** relative to the strongest baseline and
  explains 97.5 % of test variance. Mean load is ≈15 MW, so a typical error is
  ≈3 % of load.
- Error grows smoothly with lead time: MAE **0.32 MW at +1 h → 0.58 MW at +24 h**
  (`report/horizon_error.png`).
- The evening peak (17–21 h) is the hardest: **0.58 MW**, vs 0.39 MW at night
  and 0.45 MW over the rest of the day.
- Weekends (0.48 MW) are slightly harder than weekdays (0.45 MW).
- **Holidays are 3× worse** (1.33 MW vs 0.43 MW). The model sees past holidays
  in its history but receives **no future calendar input**, so it cannot know
  that tomorrow is Thanksgiving when forecasting the day before — the worst
  window in the test set is 27 Nov 2025 (MAE 2.9 MW). This is the clearest
  improvement opportunity (see §8–9).
- `report/forecast.png` shows a full test week stitched from consecutive 24 h
  forecasts: the daily shape is tracked closely, while the baselines lag on
  weekends and holidays.

![forecast](report/forecast.png)

The run was still improving marginally at epoch 40 (validation MSE 0.0282), so
slightly longer training would squeeze out a little more accuracy.

## 8. Suggested experiments (good for the report)

- **Window length**: 24 h vs 72 h vs 168 h vs 336 h — how much history is needed?
- **Calendar ablations**: remove the holiday flag (`--no-holidays`) or the
  day-of-year encoding and compare.
- **Architecture**: 1 vs 2 layers, hidden 32/64/128, GRU vs LSTM.
- **Recursive vs direct**: train a 1-step model and roll it out 24 times.
- **Future calendar features**: add the target day's holiday/weekend flag as an
  input (a small "future covariates" vector). This directly attacks the 3×
  holiday error measured in §7.
- **Exogenous inputs**: the synthetic CSV includes `temperature_c`; feed it as
  an additional channel (a standard SARIMAX/TFT idea).
- **Error analysis**: MAE by hour, by weekday/weekend, by season; inspect the
  largest misses (holidays and evening spikes).
- **Probabilistic forecasts**: quantile loss or MC-dropout for prediction
  intervals.

## 9. Limitations

- Default data is synthetic; numbers show the method in a controlled setting.
- Single series, no weather forecast at inference time, US-only holidays.
- Fixed 24 h horizon and point forecasts only (no uncertainty bands).
- The model does not receive future calendar features; it learns step-specific
  behaviour from the 24 outputs. As a result, a holiday that starts *after* the
  forecast origin is largely missed — holiday hours have 3× the normal MAE.
  Adding the target day's holiday flag or a sequence-to-sequence design would
  fix this.
- Real deployment needs retraining, drift monitoring and a proper backtest.

## 10. Requirements

Python ≥ 3.10, `numpy`, `pandas`, `matplotlib`, `torch` (CPU is enough) for the
model, and `flask` for the web dashboard.
