"""Plotting helpers for the time series project."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.api as sm

from . import config
from .stationarity import rolling_statistics


def plot_series(series: pd.Series, output_dir: Path = config.FIGURES_DIR) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots()
    ax.plot(series)
    ax.set_title("Monthly Air Passengers")
    path = output_dir / "series.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_rolling_statistics(series: pd.Series, output_dir: Path = config.FIGURES_DIR) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    rolmean, rolstd = rolling_statistics(series)

    fig, ax = plt.subplots()
    ax.plot(series, color="blue", label="Original")
    ax.plot(rolmean, color="red", label="Rolling Mean")
    ax.plot(rolstd, color="black", label="Rolling Std")
    ax.set_title("Rolling Mean & Standard Deviation")
    ax.legend()

    path = output_dir / "rolling_statistics.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_acf_pacf(series: pd.Series, lags: int = config.ACF_PACF_LAGS,
                   output_dir: Path = config.FIGURES_DIR) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    fig_acf = sm.graphics.tsa.plot_acf(series, lags=lags)
    acf_path = output_dir / "acf.png"
    fig_acf.savefig(acf_path)
    plt.close(fig_acf)

    fig_pacf = sm.graphics.tsa.plot_pacf(series, lags=lags)
    pacf_path = output_dir / "pacf.png"
    fig_pacf.savefig(pacf_path)
    plt.close(fig_pacf)

    return acf_path, pacf_path


def plot_arima_fit(series: pd.Series, fitted_values: pd.Series,
                    output_dir: Path = config.FIGURES_DIR) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots()
    ax.plot(series)
    ax.plot(fitted_values, color="red")
    ax.set_title("ARIMA Fit vs. Actual")

    path = output_dir / "arima_fit.png"
    fig.savefig(path)
    plt.close(fig)
    return path
