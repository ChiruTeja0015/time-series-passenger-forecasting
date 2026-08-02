"""Centralized configuration for the Air Passengers forecasting project."""

from pathlib import Path

# --- Paths -------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
MODELS_DIR = ROOT_DIR / "models"
FIGURES_DIR = ROOT_DIR / "outputs" / "figures"

RAW_DATA_FILE = DATA_RAW_DIR / "AirPassengers.csv"
DATE_COLUMN = "Month"
VALUE_COLUMN = "#Passengers"

# --- Stationarity testing --------------------------------------------------
ROLLING_WINDOW = 12
ADF_SIGNIFICANCE_LEVEL = 0.05

# --- ARIMA model order (p, d, q), chosen from ACF/PACF analysis -----------
# p=1 from PACF cutoff, d=2 (log + shifted-mean difference already applied
# once, ARIMA differences again), q=1 from ACF cutoff.
ARIMA_ORDER = (1, 2, 1)
ACF_PACF_LAGS = 40
