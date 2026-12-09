from __future__ import annotations

import numpy as np
import pandas as pd

from fandi import valuation


def _hist():
    return pd.DataFrame([
        {"Tahun": 2021, "Harga Tertinggi": 1000, "Harga Terendah": 700, "EPS": 80, "BVPS": 500},
        {"Tahun": 2022, "Harga Tertinggi": 1100, "Harga Terendah": 800, "EPS": 90, "BVPS": 550},
        {"Tahun": 2023, "Harga Tertinggi": 1200, "Harga Terendah": 900, "EPS": 100, "BVPS": 600},
        {"Tahun": 2024, "Harga Tertinggi": 1300, "Harga Terendah": 1000, "EPS": 110, "BVPS": 650},
        {"Tahun": 2025, "Harga Tertinggi": 1400, "Harga Terendah": 1100, "EPS": 120, "BVPS": 700},
    ])


def test_estimate_eps_growth_is_capped_and_positive():
    eps = {2021: 100, 2022: 110, 2023: 121, 2024: 133.1, 2025: 146.41}
    cagr, estimated = valuation.estimate_eps_growth(eps)
    assert cagr is not None
    assert 0.09 < cagr < 0.11
    assert estimated is not None
    assert estimated > 146.41


def test_estimate_eps_growth_needs_two_points():
    assert valuation.estimate_eps_growth({2025: 100}) == (None, None)
    assert valuation.estimate_eps_growth({}) == (None, None)


def test_calculate_scenarios_returns_five_rows():
    frame = valuation.recalc_derived(_hist())
    scenarios = valuation.calculate_scenarios(
        frame, eps_est=130.0, bvps_current=700.0,
        per_industri=12.0, pbv_industri=1.5,
    )
    assert len(scenarios) == 5
    names = scenarios["Skenario"].tolist()
    assert "Estimasi Netral" in names
    assert "Rerata PER Industri" in names
    assert "Rerata PBV Industri" in names

    industri_per = scenarios[scenarios["Skenario"] == "Rerata PER Industri"].iloc[0]
    assert np.isclose(industri_per["Batas Atas"], 12.0 * 130.0)
    industri_pbv = scenarios[scenarios["Skenario"] == "Rerata PBV Industri"].iloc[0]
    assert np.isclose(industri_pbv["Batas Atas"], 1.5 * 700.0)

    netral = scenarios[scenarios["Skenario"] == "Estimasi Netral"].iloc[0]
    assert netral["Batas Bawah"] <= netral["Batas Atas"]


def test_insufficient_history_is_explained():
    frame = valuation.recalc_derived(_hist().head(2))
    scenarios = valuation.calculate_scenarios(frame, 130.0, 700.0, None, None)
    netral = scenarios[scenarios["Skenario"] == "Estimasi Netral"].iloc[0]
    assert pd.isna(netral["Batas Atas"])
    assert "Butuh minimal" in netral["_note"]


def test_recalc_derived_ignores_non_positive_eps():
    frame = _hist()
    frame.loc[0, "EPS"] = -10
    result = valuation.recalc_derived(frame)
    assert pd.isna(result.loc[0, "PER Tertinggi"])
    assert pd.notna(result.loc[1, "PER Tertinggi"])
