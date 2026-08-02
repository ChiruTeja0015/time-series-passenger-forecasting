import numpy as np
import pandas as pd
import pytest

from src.stationarity import log_and_difference, rolling_statistics, run_adf_test


@pytest.fixture
def sample_series():
    idx = pd.date_range("2020-01-01", periods=48, freq="MS")
    # A clearly non-stationary, upward-trending series.
    values = np.arange(1, 49) * 10 + np.random.default_rng(0).normal(0, 2, 48)
    return pd.Series(values, index=idx)


def test_rolling_statistics_shapes(sample_series):
    mean, std = rolling_statistics(sample_series, window=12)
    assert len(mean) == len(sample_series)
    assert len(std) == len(sample_series)


def test_run_adf_test_returns_expected_fields(sample_series):
    result = run_adf_test(sample_series)
    assert hasattr(result, "p_value")
    assert hasattr(result, "is_stationary")
    assert isinstance(result.critical_values, dict)


def test_log_and_difference_drops_first_row(sample_series):
    transformed = log_and_difference(sample_series)
    assert len(transformed) == len(sample_series) - 1
    assert not transformed.isnull().any()
