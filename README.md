# Air Passengers Time Series Forecasting

Classic univariate time-series forecasting on the Box & Jenkins monthly
airline passenger counts (1949–1960), using ARIMA.

## Dataset

`AirPassengers.csv` — 144 monthly observations of total passengers (in
thousands). Not committed to this repo; place it in `data/raw/`.

## Approach

1. **Visualize** — plot the raw series; clear upward trend and multiplicative
   seasonality are visible (`src/visualize.py`).
2. **Stationarity check** — rolling mean/std plot, and the Augmented
   Dickey-Fuller (ADF) test (`src/stationarity.py`). The raw series is
   non-stationary (ADF p-value ≈ 0.99).
3. **Transform** — log-transform to stabilize variance, then subtract half
   of the previous value (a shifted-mean difference) to remove trend.
4. **Order selection** — ACF/PACF plots on the transformed series suggest
   `p=1` (PACF cutoff) and `q=1` (ACF cutoff); `d=2` accounts for the extra
   differencing ARIMA applies internally.
5. **Model** — `ARIMA(1, 2, 1)` fit with `statsmodels`
   (`src/train.py`).

## Project structure

```
04-time-series-passenger-forecasting/
├── data/raw/                  # AirPassengers.csv goes here (not committed)
├── models/                     # fitted ARIMA model (.pkl)
├── notebooks/                    # original exploratory notebook (reference)
├── outputs/figures/                # series, rolling stats, ACF/PACF, fit plot
├── src/
│   ├── config.py                    # paths & ARIMA order
│   ├── data_loader.py
│   ├── stationarity.py                # rolling stats, ADF test, transform
│   ├── visualize.py
│   └── train.py                        # CLI: fit & save ARIMA model
└── tests/
    └── test_stationarity.py
```

## Usage

```bash
pip install -r requirements.txt

# Fit the default ARIMA(1,2,1) model
python -m src.train

# Try a different order
python -m src.train --order 2 1 2

# Run tests
pytest tests/
```

## Notes / limitations

- This is a small, well-behaved textbook dataset; the ARIMA order here
  was chosen visually from ACF/PACF plots rather than via a systematic
  grid search (e.g. `pmdarima.auto_arima`) — a natural next step for a
  more rigorous model-selection process.
- No train/holdout split or forecast-accuracy metric (RMSE/MAPE on a
  held-out tail) is currently computed; the original analysis focused on
  in-sample fit rather than out-of-sample forecasting.
