"""Stationarity checks: rolling statistics and the Augmented Dickey-Fuller
(ADF) test, plus the log + shifted-mean-difference transform used to make
the series stationary before ARIMA fitting.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

from . import config


@dataclass
class StationarityResult:
    adf_statistic: float
    p_value: float
    critical_values: dict
    is_stationary: bool


def rolling_statistics(series: pd.Series, window: int = config.ROLLING_WINDOW):
    """Return (rolling_mean, rolling_std) for the given window size."""
    return series.rolling(window=window).mean(), series.rolling(window=window).std()


def run_adf_test(series: pd.Series, alpha: float = config.ADF_SIGNIFICANCE_LEVEL) -> StationarityResult:
    """Run the Augmented Dickey-Fuller test.

    Null hypothesis: the series is non-stationary. If p-value < alpha we
    reject the null and conclude the series is stationary.
    """
    result = adfuller(series.values)
    p_value = result[1]
    return StationarityResult(
        adf_statistic=result[0],
        p_value=p_value,
        critical_values=result[4],
        is_stationary=p_value < alpha,
    )


def log_and_difference(series: pd.Series) -> pd.Series:
    """Apply the log transform, then subtract half the previous value
    (a shifted-mean difference) to stabilize variance and remove trend,
    as used in the original analysis.
    """
    log_series = np.log(series)
    differenced = log_series - log_series.shift() / 2
    return differenced.dropna()
