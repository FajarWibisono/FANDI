"""Proyeksi harga 5 tahun dan estimasi dividen (logika FPP + rentang)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .constants import (
    MAX_BV_GROWTH,
    MAX_GROWTH,
    MAX_MULTIPLE,
    MIN_VALID_PRICE_RATIO,
    MAX_VALID_PRICE_RATIO,
)
from .data import to_number


def _valid(values: List[float]) -> List[float]:
    return [float(v) for v in values
            if v is not None and np.isfinite(float(v)) and 0 < float(v) <= MAX_MULTIPLE]


def _stat(values: List[float], q: float) -> Optional[float]:
    clean = _valid(values)
    return float(np.quantile(clean, q)) if clean else None


def _growth_rate(series: Dict[int, float]) -> Optional[float]:
    """CAGR dari deret positif; regresi log-linear bila >= 3 titik."""
    points = sorted(
        (int(year), float(value))
        for year, value in (series or {}).items()
        if value is not None and np.isfinite(float(value)) and float(value) > 0
    )
    if len(points) < 2:
        return None
    if len(points) >= 3:
        xs = np.array([year for year, _ in points], dtype=float)
        ys = np.log(np.array([value for _, value in points], dtype=float))
        slope = float(np.polyfit(xs - xs.min(), ys, 1)[0])
        return float(np.exp(slope) - 1)
    span = points[-1][0] - points[0][0]
    if span <= 0:
        return None
    return (points[-1][1] / points[0][1]) ** (1 / span) - 1


def _clip_growth(value: Optional[float], label: str, notes: List[str],
                 low: float = -MAX_GROWTH, high: float = MAX_GROWTH) -> Optional[float]:
    if value is None or not np.isfinite(value):
        return None
    clipped = float(np.clip(value, low, high))
    if abs(clipped - value) > 1e-12:
        notes.append(
            f"{label} {value * 100:,.1f}%/tahun dibatasi menjadi "
            f"{clipped * 100:,.1f}%/tahun agar proyeksi tidak ekstrem."
        )
    return clipped


def historical_multiples(data: Dict[str, Any]) -> Dict[str, List[float]]:
    """PER/PBV/PSR historis dari harga akhir tahun buku + fundamental tahun itu."""
    flow = data.get("flow_factor", 1.0)
    result = {"per": [], "pbv": [], "psr": []}
    for row in data.get("rows", [])[:5]:
        price = row.get("price")
        fx = row.get("fx")
        shares = row.get("shares")
        if not price or not fx or not shares or shares <= 0:
            continue
        if row.get("ni") is not None and row["ni"] > 0:
            eps = row["ni"] * flow * fx / shares
            if eps > 0:
                result["per"].append(price / eps)
        if row.get("equity") is not None and row["equity"] > 0:
            bvps = row["equity"] * fx / shares
            if bvps > 0:
                result["pbv"].append(price / bvps)
        if row.get("revenue") is not None and row["revenue"] > 0:
            sps = row["revenue"] * flow * fx / shares
            if sps > 0:
                result["psr"].append(price / sps)
    return result


def _current_multiples(data: Dict[str, Any], fx_now: float, shares: float,
                       eps: Optional[float], bvps: Optional[float],
                       sps: Optional[float], price: float) -> Dict[str, Optional[float]]:
    return {
        "per": price / eps if eps and eps > 0 else None,
        "pbv": price / bvps if bvps and bvps > 0 else None,
        "psr": price / sps if sps and sps > 0 else None,
    }


def _grow(base: Optional[float], rate: Optional[float], horizon: int) -> List[float]:
    if base is None or rate is None or not np.isfinite(base) or not np.isfinite(rate):
        return [np.nan] * horizon
    return [base * (1 + rate) ** (i + 1) for i in range(horizon)]


def _price_for(base: List[float], multiple: Optional[float]) -> List[float]:
    if multiple is None or not np.isfinite(multiple) or multiple <= 0:
        return [np.nan] * len(base)
    return [value * multiple if np.isfinite(value) else np.nan for value in base]


def _average_series(series_list: List[List[float]], horizon: int) -> List[float]:
    out = []
    for index in range(horizon):
        values = [s[index] for s in series_list
                  if index < len(s) and np.isfinite(s[index]) and s[index] > 0]
        out.append(float(np.mean(values)) if values else np.nan)
    return out


def build_projection(data: Dict[str, Any], horizon: int = 5,
                     multiple_source: str = "median",
                     eps_history: Optional[Dict[int, float]] = None,
                     bvps_current: Optional[float] = None) -> Dict[str, Any]:
    """Proyeksi harga 5 tahun (rentang) + dividen.

    eps_history/bvps_current memungkinkan hasil edit di langkah valuasi ikut
    dipakai, sehingga alur screening -> valuasi -> proyeksi tetap konsisten.

    Return dict: frame, summary, dividends, notes, payout, multiples, growth.
    """
    notes: List[str] = []
    info = data.get("info") or {}
    snapshot = data.get("snapshot") or {}
    shares = to_number(data.get("shares"))
    price = to_number(data.get("price"))
    fx_now = to_number(data.get("fx_now"))
    flow = to_number(data.get("flow_factor"), 1.0) or 1.0

    if not shares or shares <= 0 or not price or price <= 0 or not fx_now:
        return {
            "frame": pd.DataFrame(),
            "summary": {},
            "dividends": pd.DataFrame(),
            "notes": ["Data harga/jumlah saham tidak valid."],
        }

    equity = snapshot.get("equity")
    net_income = snapshot.get("net_income")
    revenue = snapshot.get("revenue")
    bvps = equity * fx_now / shares if equity is not None and equity > 0 else None
    if bvps_current is not None and bvps_current > 0:
        bvps = float(bvps_current)
    eps = (net_income * flow * fx_now / shares
           if net_income is not None and net_income > 0 else None)
    sps = (revenue * flow * fx_now / shares
           if revenue is not None and revenue > 0 else None)

    edited_eps = {
        int(year): float(value)
        for year, value in (eps_history or {}).items()
        if value is not None and np.isfinite(float(value)) and float(value) > 0
    }
    if edited_eps:
        eps = max(edited_eps.items(), key=lambda item: item[0])[1]

    # ROE 5 tahun.
    roe_values = [float(v) for v in (data.get("roe_by_year") or {}).values()
                  if v is not None and np.isfinite(float(v))]
    roe_pct = float(np.mean(roe_values)) if roe_values else None
    if roe_pct is None:
        fallback = to_number(info.get("returnOnEquity"))
        roe_pct = fallback * 100 if fallback is not None else None
    roe = roe_pct / 100 if roe_pct is not None else None

    eps_growth = _growth_rate(edited_eps) if edited_eps else _growth_rate(
        data.get("eps_by_year") or {}
    )
    if eps_growth is None:
        fallback = to_number(info.get("earningsGrowth"))
        eps_growth = fallback
    eps_growth = _clip_growth(eps_growth, "Pertumbuhan EPS", notes)

    sps_growth = _growth_rate(data.get("revenue_by_year") or {})
    if sps_growth is None:
        fallback = to_number(info.get("revenueGrowth"))
        sps_growth = fallback
    sps_growth = _clip_growth(sps_growth, "Pertumbuhan pendapatan", notes)

    # Payout ratio historis.
    dpr_values = [float(v) for v in (data.get("dpr_by_year") or {}).values()
                  if v is not None and np.isfinite(float(v)) and 0 <= float(v) <= 200]
    dpr_current = to_number(info.get("payoutRatio"))
    if dpr_current is not None:
        dpr_current *= 100
    if dpr_current is None:
        dividend_rate = to_number(info.get("dividendRate"))
        if dividend_rate is not None and eps:
            dpr_current = dividend_rate / eps * 100
    payout_mid = (float(np.median(dpr_values)) if dpr_values else dpr_current)
    payout_low = (float(np.quantile(dpr_values, 0.25)) if dpr_values else payout_mid)
    payout_high = (float(np.quantile(dpr_values, 0.75)) if dpr_values else payout_mid)
    payout = payout_mid

    # Pertumbuhan book value dari laba ditahan.
    growth_bv = None
    if roe is not None:
        if payout is not None:
            payout_fraction = min(max(payout / 100, 0.0), 1.0)
            growth_bv = _clip_growth(
                roe * (1 - payout_fraction), "Pertumbuhan BV", notes,
                -MAX_BV_GROWTH, MAX_BV_GROWTH,
            )
            if payout > 100:
                notes.append(
                    f"DPR {payout:,.1f}% > 100%; untuk proyeksi BV, DPR dibatasi 100%."
                )
        else:
            growth_bv = _clip_growth(roe, "Pertumbuhan BV", notes,
                                     -MAX_BV_GROWTH, MAX_BV_GROWTH)
            notes.append("DPR tidak tersedia; BV diproyeksikan memakai ROE penuh.")
    if growth_bv is None:
        growth_bv = eps_growth
        notes.append("ROE tidak tersedia; BV diproyeksikan memakai pertumbuhan EPS.")

    bv_series = _grow(bvps, growth_bv, horizon)
    eps_series = _grow(eps, eps_growth, horizon)
    sps_series = _grow(sps, sps_growth, horizon)

    hist = historical_multiples(data)
    current = _current_multiples(data, fx_now, shares, eps, bvps, sps, price)
    multiple_stats: Dict[str, Dict[str, Optional[float]]] = {
        "pbv": {"low": None, "mid": None, "high": None},
        "per": {"low": None, "mid": None, "high": None},
        "psr": {"low": None, "mid": None, "high": None},
    }
    for key in ("pbv", "per", "psr"):
        if multiple_source == "current":
            value = current.get(key)
            if value is not None and value > 0:
                multiple_stats[key] = {"low": value, "mid": value, "high": value}
        else:
            low = _stat(hist[key], 0.25)
            mid = _stat(hist[key], 0.50)
            high = _stat(hist[key], 0.75)
            if mid is None and current.get(key):
                low = mid = high = current.get(key)
            multiple_stats[key] = {"low": low, "mid": mid, "high": high}

    base_map = {"pbv": bv_series, "per": eps_series, "psr": sps_series}
    low_series = _average_series(
        [_price_for(base_map[key], multiple_stats[key]["low"]) for key in ("pbv", "per", "psr")],
        horizon,
    )
    mid_series = _average_series(
        [_price_for(base_map[key], multiple_stats[key]["mid"]) for key in ("pbv", "per", "psr")],
        horizon,
    )
    high_series = _average_series(
        [_price_for(base_map[key], multiple_stats[key]["high"]) for key in ("pbv", "per", "psr")],
        horizon,
    )

    start_year = pd.Timestamp.now().year
    years = [start_year + i for i in range(horizon)]
    frame = pd.DataFrame({
        "Tahun": years,
        "EPS": eps_series,
        "BVPS": bv_series,
        "SPS": sps_series,
        "Harga Rendah": low_series,
        "Harga Netral": mid_series,
        "Harga Tinggi": high_series,
    })

    valid_final = [v for v in (low_series[-1], mid_series[-1], high_series[-1])
                   if np.isfinite(v) and v > 0]
    if not valid_final:
        return {
            "frame": frame,
            "summary": {},
            "dividends": pd.DataFrame(),
            "notes": notes + ["Semua metode proyeksi tidak menghasilkan harga valid."],
            "payout": payout,
            "multiples": multiple_stats,
        }

    future_mid = mid_series[-1] if np.isfinite(mid_series[-1]) else float(np.mean(valid_final))
    upside_low = (low_series[-1] / price - 1) * 100 if np.isfinite(low_series[-1]) else None
    upside_mid = (future_mid / price - 1) * 100
    upside_high = (high_series[-1] / price - 1) * 100 if np.isfinite(high_series[-1]) else None
    cagr_mid = ((future_mid / price) ** (1 / horizon) - 1) * 100 if future_mid > 0 else None
    mos_mid = (future_mid - price) / future_mid * 100 if future_mid > 0 else None

    if not (MIN_VALID_PRICE_RATIO <= future_mid / price <= MAX_VALID_PRICE_RATIO):
        notes.append(
            f"Future Price / harga sekarang = {future_mid / price:,.2f}x, "
            "di luar rentang wajar. Periksa input, mata uang, dan data Yahoo."
        )
    if (np.isfinite(low_series[-1]) and np.isfinite(high_series[-1])
            and low_series[-1] > 0 and high_series[-1] / low_series[-1] > 2):
        notes.append(
            "Rentang proyeksi lebar (high/low > 2x); hasil sebaiknya tidak dipakai "
            "tanpa verifikasi manual."
        )

    summary = {
        "price": price,
        "future_low": low_series[-1],
        "future_mid": future_mid,
        "future_high": high_series[-1],
        "upside_low": upside_low,
        "upside_mid": upside_mid,
        "upside_high": upside_high,
        "cagr_mid": cagr_mid,
        "mos_mid": mos_mid,
        "horizon": horizon,
        "end_year": years[-1],
    }

    # --- Dividen: rentang DPS dari rentang DPR x EPS netral ---
    dividend_frame = pd.DataFrame()
    if payout_mid is None or eps_series is None or not np.isfinite(eps_series[-1]):
        notes.append("Riwayat dividen/DPR tidak tersedia; estimasi dividen dilewati.")
    else:
        dps_low = [value * (payout_low or payout_mid) / 100 for value in eps_series]
        dps_mid = [value * payout_mid / 100 for value in eps_series]
        dps_high = [value * (payout_high or payout_mid) / 100 for value in eps_series]
        cumulative = np.cumsum(dps_mid)
        dividend_frame = pd.DataFrame({
            "Tahun": years,
            "DPS Rendah": dps_low,
            "DPS Netral": dps_mid,
            "DPS Tinggi": dps_high,
            "Yield Netral (%)": [dps / price * 100 if price else np.nan for dps in dps_mid],
            "Kumulatif Netral": cumulative,
        })

    return {
        "frame": frame,
        "summary": summary,
        "dividends": dividend_frame,
        "notes": notes,
        "payout": payout,
        "multiples": multiple_stats,
        "growth": {
            "eps": eps_growth,
            "sps": sps_growth,
            "bv": growth_bv,
            "roe": roe,
        },
    }
