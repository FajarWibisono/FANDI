"""Auto-suggest PER/PBV industri dari median peer.

Peta peer disimpan di `data/peers_idx.json` dan mudah dirawat. Nilai PER/PBV
dihitung sendiri dari laporan + kurs (bukan `priceToBook` Yahoo yang keliru
untuk emiten pelapor USD).
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import streamlit as st
import yfinance as yf

from .constants import MAX_SANE_PBV, MAX_SANE_PER
from .data import (
    _EQUITY,
    _NET_INCOME,
    _first,
    _periods,
    get_fx_series,
    split_currency,
    to_number,
)

_PEER_FILE = Path(__file__).resolve().parent.parent / "data" / "peers_idx.json"

# Yahoo kadang memakai nama industri yang lebih spesifik.
_INDUSTRY_ALIASES = {
    "banks": "Financial Services",
    "insurance": "Financial Services",
    "capital markets": "Financial Services",
    "credit services": "Financial Services",
    "telecom": "Communication Services",
    "internet content": "Communication Services",
    "oil & gas": "Energy",
    "coal": "Energy",
    "uranium": "Energy",
    "metals": "Basic Materials",
    "building materials": "Basic Materials",
    "chemicals": "Basic Materials",
    "packaged foods": "Consumer Defensive",
    "beverages": "Consumer Defensive",
    "tobacco": "Consumer Defensive",
    "household": "Consumer Defensive",
    "auto": "Consumer Cyclical",
    "apparel": "Consumer Cyclical",
    "specialty retail": "Consumer Cyclical",
    "grocery": "Consumer Cyclical",
    "drug": "Healthcare",
    "medical": "Healthcare",
    "utilities": "Utilities",
    "real estate": "Real Estate",
    "software": "Technology",
    "information technology": "Technology",
}


@st.cache_data(ttl=3600, show_spinner=False)
def load_peer_map() -> Dict[str, List[str]]:
    try:
        with _PEER_FILE.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        return {
            str(key): [str(t).upper() for t in value]
            for key, value in raw.items()
            if isinstance(value, list)
        }
    except Exception:
        return {}


def _resolve_group(sector: str, industry: str, mapping: Dict[str, List[str]]) -> Optional[str]:
    for candidate in (industry, sector):
        if candidate and candidate in mapping:
            return candidate
    text = f"{industry} {sector}".lower()
    for needle, group in _INDUSTRY_ALIASES.items():
        if needle in text and group in mapping:
            return group
    return None


def peer_list(stock: str, sector: str = "", industry: str = "") -> List[str]:
    mapping = load_peer_map()
    group = _resolve_group(sector, industry, mapping)
    if group is None:
        return []
    peers = [ticker for ticker in mapping.get(group, []) if ticker != stock.upper()]
    return peers[:12]


@st.cache_data(ttl=3600, show_spinner=False)
def _peer_multiple(peer: str) -> Optional[Dict[str, float]]:
    try:
        ticker = yf.Ticker(peer)
        info = ticker.info or {}
        financials = ticker.financials
        balance_sheet = ticker.balance_sheet
        if (financials is None or financials.empty
                or balance_sheet is None or balance_sheet.empty):
            return None
        periods = _periods(financials, balance_sheet)
        if not periods:
            return None
        period = periods[0]

        net_income = _first(financials, _NET_INCOME, period)
        equity = _first(balance_sheet, _EQUITY, period)

        price = None
        for key in ("currentPrice", "regularMarketPrice", "previousClose"):
            price = to_number(info.get(key))
            if price and price > 0:
                break
        shares = to_number(info.get("sharesOutstanding"))
        market_cap = to_number(info.get("marketCap"))
        if market_cap is None and price and shares:
            market_cap = price * shares

        quote_currency = info.get("currency") or "IDR"
        financial_currency = info.get("financialCurrency") or quote_currency
        quote_major, _ = split_currency(quote_currency)
        financial_major, _ = split_currency(financial_currency)
        fx_series = get_fx_series(financial_major, quote_major)
        fx_now = float(fx_series.iloc[-1]) if fx_series is not None and not fx_series.empty else None
        if not market_cap or not fx_now:
            return None

        per = None
        if net_income is not None and net_income > 0:
            per = market_cap / (net_income * fx_now)
        pbv = None
        if equity is not None and equity > 0:
            pbv = market_cap / (equity * fx_now)

        if per is not None and not (0 < per <= MAX_SANE_PER):
            per = None
        if pbv is not None and not (0 < pbv <= MAX_SANE_PBV):
            pbv = None
        if per is None and pbv is None:
            return None
        return {"per": per, "pbv": pbv}
    except Exception:
        return None


@st.cache_data(ttl=3600, show_spinner=False)
def median_peer_multiples(stock: str, sector: str = "", industry: str = "") -> Optional[Dict[str, Any]]:
    peers = peer_list(stock, sector, industry)
    if not peers:
        return None

    per_values: List[float] = []
    pbv_values: List[float] = []
    used: List[str] = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(_peer_multiple, peer): peer for peer in peers}
        for future in as_completed(futures):
            peer = futures[future]
            result = future.result()
            if not result:
                continue
            used.append(peer)
            if result.get("per") is not None:
                per_values.append(float(result["per"]))
            if result.get("pbv") is not None:
                pbv_values.append(float(result["pbv"]))

    per = float(np.median(per_values)) if per_values else None
    pbv = float(np.median(pbv_values)) if pbv_values else None
    if per is None and pbv is None:
        return None
    return {
        "per": per,
        "pbv": pbv,
        "n_per": len(per_values),
        "n_pbv": len(pbv_values),
        "peers": peers,
        "used": used,
    }
