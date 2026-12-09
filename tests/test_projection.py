from __future__ import annotations

import pandas as pd

from fandi import projection


def _data():
    rows = []
    for index, year in enumerate(range(2021, 2026)):
        factor = 1 + index * 0.05
        rows.append({
            "period": pd.Timestamp(f"{year}-12-31"),
            "year": year,
            "price": 1000 * factor,
            "fx": 1.0,
            "ni": 100_000 * factor,
            "equity": 500_000 * factor,
            "revenue": 1_000_000 * factor,
            "shares": 1000.0,
        })
    return {
        "info": {
            "longName": "Test Company",
            "sector": "Industrials",
            "industry": "Machinery",
            "payoutRatio": 0.4,
            "returnOnEquity": 0.2,
        },
        "price": 1200.0,
        "shares": 1000.0,
        "fx_now": 1.0,
        "flow_factor": 1.0,
        "snapshot": {
            "net_income": 100_000.0,
            "equity": 500_000.0,
            "revenue": 1_000_000.0,
        },
        "rows": rows,
        "eps_by_year": {2021: 80, 2022: 90, 2023: 100, 2024: 110, 2025: 120},
        "revenue_by_year": {2021: 800_000, 2022: 850_000, 2023: 900_000,
                            2024: 950_000, 2025: 1_000_000},
        "roe_by_year": {year: 20.0 for year in range(2021, 2026)},
        "dpr_by_year": {2021: 30, 2022: 35, 2023: 40, 2024: 45, 2025: 50},
        "bvps_by_year": {year: 500 for year in range(2021, 2026)},
    }


def test_projection_has_range_and_dividends():
    result = projection.build_projection(_data())
    summary = result["summary"]
    assert summary
    assert summary["future_low"] <= summary["future_mid"] <= summary["future_high"]
    assert summary["end_year"] >= pd.Timestamp.now().year
    frame = result["frame"]
    assert len(frame) == 5
    assert (frame["Harga Netral"] > 0).all()

    dividends = result["dividends"]
    assert not dividends.empty
    assert (dividends["DPS Netral"] > 0).all()
    assert dividends["Kumulatif Netral"].iloc[-1] > dividends["DPS Netral"].iloc[0]
    assert all(dividends["DPS Rendah"] <= dividends["DPS Netral"])
    assert all(dividends["DPS Netral"] <= dividends["DPS Tinggi"])


def test_projection_rejects_invalid_shares():
    data = _data()
    data["shares"] = 0
    result = projection.build_projection(data)
    assert result["frame"].empty
    assert result["notes"]


def test_projection_accepts_valuation_overrides():
    data = _data()
    base = projection.build_projection(data)
    higher_bv = projection.build_projection(data, bvps_current=1000.0)
    assert higher_bv["summary"]["future_mid"] > base["summary"]["future_mid"]

    faster = projection.build_projection(
        data, eps_history={2021: 50, 2022: 60, 2023: 72, 2024: 86.4, 2025: 103.68}
    )
    slower = projection.build_projection(
        data, eps_history={2021: 100, 2022: 100, 2023: 100, 2024: 100, 2025: 100}
    )
    assert faster["summary"]["future_mid"] > slower["summary"]["future_mid"]


def test_historical_multiples_are_positive():
    multiples = projection.historical_multiples(_data())
    assert multiples["per"] and all(value > 0 for value in multiples["per"])
    assert multiples["pbv"] and all(value > 0 for value in multiples["pbv"])
    assert multiples["psr"] and all(value > 0 for value in multiples["psr"])
