from __future__ import annotations

import numpy as np
import pandas as pd

from fandi import data


def test_split_currency():
    assert data.split_currency("IDR") == ("IDR", 1.0)
    assert data.split_currency("GBp") == ("GBP", 0.01)
    assert data.split_currency(None) == (None, 1.0)


def test_to_number_rejects_non_finite():
    assert data.to_number(1.5) == 1.5
    assert data.to_number(None) is None
    assert data.to_number(float("nan")) is None
    assert data.to_number("abc") is None


def test_price_as_of_uses_last_close_before_period():
    history = pd.DataFrame(
        {"Close": [100.0, 110.0, 120.0]},
        index=pd.to_datetime(["2023-12-30", "2024-06-30", "2024-12-31"]),
    )
    assert data.price_as_of(history, "2024-06-30") == 110.0
    assert data.price_as_of(history, "2023-01-01") is None


def test_fx_at_uses_last_rate_before_period():
    series = pd.Series(
        [10.0, 11.0, 12.0],
        index=pd.to_datetime(["2023-01-01", "2024-01-01", "2025-01-01"]),
    )
    assert data.fx_at(series, "2024-06-30", 99.0) == 11.0
    assert data.fx_at(series, "2022-01-01", 99.0) == 99.0


def test_sector_for_ticker_fallback():
    assert data.sector_for_ticker("ADRO.JK") == "Energy"
    assert data.sector_for_ticker("TLKM.JK") == "Communication Services"
    assert data.sector_for_ticker("BBCA.JK") == "Financial Services"
    assert data.sector_for_ticker("UNKNOWN.JK") is None


def test_shares_by_year():
    balance = pd.DataFrame(
        {"Ordinary Shares Number": [1000.0, 1200.0]},
        index=pd.to_datetime(["2024-12-31", "2025-12-31"]),
    ).T
    result = data._shares_by_year(balance)
    assert result[2024] == 1000.0
    assert result[2025] == 1200.0
