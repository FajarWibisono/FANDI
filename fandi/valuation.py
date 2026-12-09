"""Valuasi rentang harga 1 tahun ke depan (logika PRHS)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from .constants import (
    MAX_CAGR,
    MAX_SANE_PBV,
    MAX_SANE_PER,
    MIN_CAGR,
    MIN_RATIO_YEARS,
)


def build_hist_table(data: Dict[str, Any]) -> pd.DataFrame:
    """Tabel historis: harga high/low, EPS, BVPS, PER, PBV per tahun."""
    eps_by_year = data.get("eps_by_year", {})
    bvps_by_year = data.get("bvps_by_year", {})
    rows = []
    for item in data.get("annual_prices", []):
        year = int(item["year"])
        high = item["high"]
        low = item["low"]
        eps = eps_by_year.get(year)
        bvps = bvps_by_year.get(year)

        per_high = high / eps if (eps and eps > 0) else np.nan
        per_low = low / eps if (eps and eps > 0) else np.nan
        pbv_high = high / bvps if (bvps and bvps > 0) else np.nan
        pbv_low = low / bvps if (bvps and bvps > 0) else np.nan

        rows.append({
            "Tahun": year,
            "Harga Tertinggi": high,
            "Harga Terendah": low,
            "EPS": eps if eps is not None else np.nan,
            "BVPS": bvps if bvps is not None else np.nan,
            "PER Tertinggi": per_high,
            "PER Terendah": per_low,
            "PBV Tertinggi": pbv_high,
            "PBV Terendah": pbv_low,
        })
    return pd.DataFrame(rows)


def recalc_derived(frame: pd.DataFrame) -> pd.DataFrame:
    """Hitung ulang kolom rasio setelah EPS/BVPS diedit user."""
    frame = frame.copy()
    eps_safe = frame["EPS"].where(frame["EPS"].notna() & (frame["EPS"] > 0))
    bvps_safe = frame["BVPS"].where(frame["BVPS"].notna() & (frame["BVPS"] > 0))
    frame["PER Tertinggi"] = frame["Harga Tertinggi"] / eps_safe
    frame["PER Terendah"] = frame["Harga Terendah"] / eps_safe
    frame["PBV Tertinggi"] = frame["Harga Tertinggi"] / bvps_safe
    frame["PBV Terendah"] = frame["Harga Terendah"] / bvps_safe
    return frame


def estimate_eps_growth(eps_by_year: Dict[int, float]) -> tuple[Optional[float], Optional[float]]:
    """Returns (cagr, estimated_eps_next_year).

    Regresi log-linear bila >= 3 titik; CAGR dua titik bila hanya 2.
    CAGR dibatasi [MIN_CAGR, MAX_CAGR].
    """
    valid = sorted(
        (int(year), float(value))
        for year, value in (eps_by_year or {}).items()
        if value is not None and np.isfinite(float(value)) and float(value) > 0
    )
    if len(valid) < 2:
        return None, None

    latest_year, latest_value = valid[-1]
    if len(valid) >= 3:
        xs = np.array([year for year, _ in valid], dtype=float)
        ys = np.log(np.array([value for _, value in valid], dtype=float))
        slope = float(np.polyfit(xs - xs.min(), ys, 1)[0])
        raw_cagr = float(np.exp(slope) - 1)
    else:
        span = latest_year - valid[0][0]
        if span <= 0:
            return None, None
        raw_cagr = (latest_value / valid[0][1]) ** (1 / span) - 1

    cagr = max(MIN_CAGR, min(MAX_CAGR, raw_cagr))
    eps_est = latest_value * (1 + cagr)
    if not np.isfinite(eps_est) or eps_est <= 0:
        return None, None
    return cagr, eps_est


def _sane_series(frame: pd.DataFrame, column: str, cap: float) -> pd.Series:
    series = pd.to_numeric(frame[column], errors="coerce")
    series = series.replace([np.inf, -np.inf], np.nan).dropna()
    return series[(series > 0) & (series <= cap)]


def _ratio_stats(series: pd.Series, optimistic: bool) -> float:
    return float(series.quantile(0.75)) if optimistic else float(series.median())


def _insufficient_note(n_high: int, n_low: int, label: str) -> str:
    n = min(n_high, n_low)
    if n == 0:
        return f"Data {label} positif tidak tersedia"
    return (
        f"Butuh minimal {MIN_RATIO_YEARS} tahun {label} positif untuk rata-rata "
        f"yang stabil (tersedia {n}). Periksa/edit data historis."
    )


def calculate_scenarios(
    frame: pd.DataFrame,
    eps_est: Optional[float],
    bvps_current: Optional[float],
    per_industri: Optional[float],
    pbv_industri: Optional[float],
) -> pd.DataFrame:
    """Lima skenario rentang harga tahun depan."""
    valid_per = frame[frame["EPS"].notna() & (frame["EPS"] > 0)]
    valid_bv = frame[frame["BVPS"].notna() & (frame["BVPS"] > 0)]

    per_h = _sane_series(valid_per, "PER Tertinggi", MAX_SANE_PER)
    per_l = _sane_series(valid_per, "PER Terendah", MAX_SANE_PER)
    pbv_h = _sane_series(valid_bv, "PBV Tertinggi", MAX_SANE_PBV)
    pbv_l = _sane_series(valid_bv, "PBV Terendah", MAX_SANE_PBV)

    enough_per = len(per_h) >= MIN_RATIO_YEARS and len(per_l) >= MIN_RATIO_YEARS
    enough_bv = len(pbv_h) >= MIN_RATIO_YEARS and len(pbv_l) >= MIN_RATIO_YEARS

    def clamp_range(low: float, high: float) -> tuple[float, float]:
        return round(min(low, high), 2), round(max(low, high), 2)

    results = []

    if enough_per and eps_est and eps_est > 0:
        hi_ratio = _ratio_stats(per_h, optimistic=True)
        lo_ratio = _ratio_stats(per_l, optimistic=True)
        lo, hi = clamp_range(lo_ratio * eps_est, hi_ratio * eps_est)
        results.append({
            "Skenario": "Estimasi Optimis",
            "Batas Atas": hi,
            "Batas Bawah": lo,
            "_note": f"PER Tertinggi p75={hi_ratio:.1f}x | PER Terendah p75={lo_ratio:.1f}x (n={len(per_h)})",
        })
    else:
        results.append({
            "Skenario": "Estimasi Optimis", "Batas Atas": None, "Batas Bawah": None,
            "_note": _insufficient_note(len(per_h), len(per_l), "EPS"),
        })

    if enough_per and eps_est and eps_est > 0:
        hi_ratio = _ratio_stats(per_h, optimistic=False)
        lo_ratio = _ratio_stats(per_l, optimistic=False)
        lo, hi = clamp_range(lo_ratio * eps_est, hi_ratio * eps_est)
        results.append({
            "Skenario": "Estimasi Netral",
            "Batas Atas": hi,
            "Batas Bawah": lo,
            "_note": f"PER Tertinggi median={hi_ratio:.1f}x | PER Terendah median={lo_ratio:.1f}x (n={len(per_h)})",
        })
    else:
        results.append({
            "Skenario": "Estimasi Netral", "Batas Atas": None, "Batas Bawah": None,
            "_note": _insufficient_note(len(per_h), len(per_l), "EPS"),
        })

    if enough_bv and bvps_current and bvps_current > 0:
        hi_ratio = _ratio_stats(pbv_h, optimistic=False)
        lo_ratio = _ratio_stats(pbv_l, optimistic=False)
        lo, hi = clamp_range(lo_ratio * bvps_current, hi_ratio * bvps_current)
        results.append({
            "Skenario": "Rerata BV",
            "Batas Atas": hi,
            "Batas Bawah": lo,
            "_note": f"PBV Tertinggi median={hi_ratio:.2f}x | PBV Terendah median={lo_ratio:.2f}x (n={len(pbv_h)})",
        })
    else:
        results.append({
            "Skenario": "Rerata BV", "Batas Atas": None, "Batas Bawah": None,
            "_note": _insufficient_note(len(pbv_h), len(pbv_l), "BVPS"),
        })

    if per_industri and eps_est and eps_est > 0:
        harga_per = round(per_industri * eps_est, 2)
        results.append({
            "Skenario": "Rerata PER Industri",
            "Batas Atas": harga_per,
            "Batas Bawah": harga_per,
            "_note": f"PER Industri={per_industri:.2f}x x EPS Est.",
        })
    else:
        results.append({
            "Skenario": "Rerata PER Industri", "Batas Atas": None, "Batas Bawah": None,
            "_note": "Isi PER Industri",
        })

    if pbv_industri and bvps_current and bvps_current > 0:
        harga_pbv = round(pbv_industri * bvps_current, 2)
        results.append({
            "Skenario": "Rerata PBV Industri",
            "Batas Atas": harga_pbv,
            "Batas Bawah": harga_pbv,
            "_note": f"PBV Industri={pbv_industri:.2f}x x BVPS",
        })
    else:
        results.append({
            "Skenario": "Rerata PBV Industri", "Batas Atas": None, "Batas Bawah": None,
            "_note": "Isi PBV Industri & BVPS",
        })

    return pd.DataFrame(results)
