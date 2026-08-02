"""Fit the ARIMA model on the (log + differenced) passenger series and save it.

Usage
-----
    python -m src.train
"""

import argparse
import logging

import joblib
from statsmodels.tsa.arima.model import ARIMA

from . import config
from .data_loader import load_raw_data
from .stationarity import log_and_difference, run_adf_test

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def train_arima(order=config.ARIMA_ORDER):
    logger.info("Loading raw data from %s", config.RAW_DATA_FILE)
    series = load_raw_data()

    adf_before = run_adf_test(series)
    logger.info("ADF on raw series: p-value=%.4f (stationary=%s)", adf_before.p_value, adf_before.is_stationary)

    transformed = log_and_difference(series)
    adf_after = run_adf_test(transformed)
    logger.info(
        "ADF on log+differenced series: p-value=%.4f (stationary=%s)",
        adf_after.p_value,
        adf_after.is_stationary,
    )

    logger.info("Fitting ARIMA%s", order)
    model = ARIMA(transformed, order=order)
    fitted = model.fit()
    logger.info(fitted.summary().as_text().splitlines()[0])

    return fitted, transformed


def main():
    parser = argparse.ArgumentParser(description="Fit an ARIMA model on the passengers series.")
    parser.add_argument("--order", type=int, nargs=3, default=list(config.ARIMA_ORDER), metavar=("P", "D", "Q"))
    args = parser.parse_args()

    fitted, _ = train_arima(order=tuple(args.order))

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.MODELS_DIR / "arima_model.pkl"
    joblib.dump(fitted, out_path)
    logger.info("Saved fitted ARIMA model to %s", out_path)


if __name__ == "__main__":
    main()
