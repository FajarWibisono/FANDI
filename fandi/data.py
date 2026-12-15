"""Lapisan data terpadu FANDI.

Menggabungkan pengambilan data SAFS, PRHS, dan FPP:
- harga & market cap dalam mata uang kuotasi,
- laporan keuangan dikonversi ke mata uang harga (penting untuk emiten USD),
- EPS/BVPS per tahun dengan jumlah saham tahun tersebut,
- harga high/low tahunan,
- dividen per tahun.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd
import streamlit as st
import yfinance as yf
from .constants import FRACTIONAL

# --------------------------------------------------------------------------- #
# Fallback sektor dari peta peer lokal
# --------------------------------------------------------------------------- #

_SECTOR_MAP_CACHE: Optional[Dict[str, str]] = None
_PEER_MAP_PATH = Path(__file__).resolve().parent.parent / "data" / "peers_idx.json"


def _sector_map() -> Dict[str, str]:
    global _SECTOR_MAP_CACHE
    if _SECTOR_MAP_CACHE is None:
        mapping: Dict[str, str] = {}
        try:
            with _PEER_MAP_PATH.open("r", encoding="utf-8") as handle:
                raw = json.load(handle)
            for sector, tickers in raw.items():
                if not isinstance(tickers, list):
                    continue
                for ticker in tickers:
                    mapping[str(ticker).upper()] = str(sector)
        except Exception:
            pass
        _SECTOR_MAP_CACHE = mapping
    return _SECTOR_MAP_CACHE


def sector_for_ticker(stock: str) -> Optional[str]:
    """Fallback sektor bila field sector Yahoo tidak tersedia."""
    return _sector_map().get(str(stock).upper())

# --------------------------------------------------------------------------- #
# Field Yahoo Finance
# --------------------------------------------------------------------------- #

_REVENUE = ["Total Revenue", "Operating Revenue"]
_NET_INCOME = [
    "Net Income Common Stockholders", "Net Income",
    "Net Income Including Noncontrolling Interests",
    "Net Income Applicable To Common Shares", "Net Profit",
]
_EQUITY = [
    "Stockholders Equity", "Total Stockholder Equity", "Common Stock Equity",
    "Total Equity Gross Minority Interest", "Equity", "Net Assets",
]
_ASSETS = ["Total Assets"]
_CURRENT_ASSETS = ["Current Assets", "Total Current Assets"]
_CURRENT_LIABILITIES = ["Current Liabilities", "Total Current Liabilities"]
_DEBT = ["Total Debt"]
_DEBT_LONG = ["Long Term Debt And Capital Lease Obligation", "Long Term Debt"]
_DEBT_SHORT = [
    "Current Debt And Capital Lease Obligation", "Current Debt",
    "Current Portion Of Long Term Debt", "Short Long Term Debt",
]
_CASH = [
    "Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments",
    "Cash Financial",
]
_GROSS_PROFIT = ["Gross Profit"]
_OPERATING_INCOME = ["Operating Income", "EBIT", "Operating Profit"]
_EBIT = ["EBIT", "Operating Income", "Operating Profit"]
_EBITDA = ["EBITDA", "Normalized EBITDA"]
_DEPRECIATION = [
    "Reconciled Depreciation", "Depreciation And Amortization",
    "Depreciation Amortization Depletion",
]
_INTEREST = ["Interest Expense", "Interest Expense Non Operating"]
_OCF = [
    "Operating Cash Flow", "Total Cash From Operating Activities",
    "Cash Flow From Continuing Operating Activities",
]
_CAPEX = ["Capital Expenditure", "Capital Expenditures"]
_FCF = ["Free Cash Flow"]
_SHARES = ["Ordinary Shares Number", "Share Issued"]


# --------------------------------------------------------------------------- #
# Helper umum
# --------------------------------------------------------------------------- #

def to_number(value: Any, default: Optional[float] = None) -> Optional[float]:
    """Konversi ke float finite, atau default."""
    try:
        if value is None:
            return default
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _first(df: Optional[pd.DataFrame], keys: Iterable[str], period: Any) -> Optional[float]:
    """Nilai pertama yang tidak null untuk satu periode tertentu."""
    if df is None or getattr(df, "empty", True) or period not in df.columns:
        return None
    for key in keys:
        if key in df.index:
            subset = df.loc[[key]]
            if period in subset.columns:
                values = pd.to_numeric(subset[period], errors="coerce").dropna()
                if not values.empty:
                    value = to_number(values.iloc[0])
                    if value is not None:
                        return value
    return None


def _periods(financials: pd.DataFrame, balance_sheet: pd.DataFrame) -> List[Any]:
    return sorted(set(financials.columns) & set(balance_sheet.columns), reverse=True)


def split_currency(code: Optional[str]) -> Tuple[Optional[str], float]:
    """GBp/GBX/ZAc/ILA adalah pecahan dari mata uang mayor."""
    if not code:
        return None, 1.0
    if code in FRACTIONAL:
        return FRACTIONAL[code]
    return code.upper(), 1.0


@st.cache_data(ttl=3600, show_spinner=False)
def get_fx_series(source: Optional[str], target: Optional[str]) -> Optional[pd.Series]:
    """Riwayat kurs: 1 `source` = ? `target`."""
    if not source or not target:
        return None
    if source == target:
        return pd.Series([1.0], index=[pd.Timestamp.now().normalize()])
    for pair, inverse in ((f"{source}{target}=X", False),
                          (f"{target}{source}=X", True)):
        try:
            hist = yf.Ticker(pair).history(period="6y")["Close"].dropna()
            if hist.empty:
                continue
            index = hist.index
            if getattr(index, "tz", None) is not None:
                index = index.tz_localize(None)
            series = pd.Series(hist.to_numpy(), index=index).sort_index()
            return 1.0 / series if inverse else series
        except Exception:
            continue
    return None


def fx_at(series: Optional[pd.Series], period: Any, fallback: Optional[float]) -> Optional[float]:
    if series is None or series.empty:
        return fallback
    subset = series[series.index <= pd.Timestamp(period)]
    return float(subset.iloc[-1]) if not subset.empty else fallback


def price_as_of(history: Optional[pd.DataFrame], period: Any) -> Optional[float]:
    """Harga penutupan terakhir pada/sebelum akhir periode fiskal."""
    if history is None or history.empty or "Close" not in history:
        return None
    closes = history["Close"].dropna()
    if closes.empty:
        return None
    index = closes.index
    if getattr(index, "tz", None) is not None:
        index = index.tz_localize(None)
    closes = pd.Series(closes.to_numpy(), index=index).sort_index()
    subset = closes[closes.index <= pd.Timestamp(period)]
    return float(subset.iloc[-1]) if not subset.empty else None


def _scaled_cashflow(value: Optional[float], revenue: Optional[float],
                     reference: Optional[float]) -> Optional[float]:
    """Yahoo kadang menyajikan cash flow dalam miliar, bukan satuan penuh."""
    if value is None or value == 0:
        return None
    if reference not in (None, 0):
        ratio = abs(reference / value)
        if 1e4 <= ratio <= 1e13:
            scale = 10 ** round(math.log10(ratio))
            scaled = value * scale
            if 0.05 <= abs(scaled / reference) <= 20:
                return scaled
    if revenue not in (None, 0) and abs(value) < abs(revenue) / 1e6:
        scaled = value * 1e9
        if abs(scaled / revenue) <= 2:
            return scaled
    return value


def _snapshot(financials: pd.DataFrame, balance_sheet: pd.DataFrame,
              cashflow: Optional[pd.DataFrame], period: Any,
              info: Dict[str, Any]) -> Dict[str, Any]:
    data = {
        "revenue": _first(financials, _REVENUE, period),
        "net_income": _first(financials, _NET_INCOME, period),
        "equity": _first(balance_sheet, _EQUITY, period),
        "assets": _first(balance_sheet, _ASSETS, period),
        "current_assets": _first(balance_sheet, _CURRENT_ASSETS, period),
        "current_liabilities": _first(balance_sheet, _CURRENT_LIABILITIES, period),
        "cash": _first(balance_sheet, _CASH, period),
        "gross_profit": _first(financials, _GROSS_PROFIT, period),
        "operating_income": _first(financials, _OPERATING_INCOME, period),
        "ebit": _first(financials, _EBIT, period),
        "ebitda": _first(financials, _EBITDA, period),
        "interest": _first(financials, _INTEREST, period),
        "ocf": _first(cashflow, _OCF, period),
        "capex": _first(cashflow, _CAPEX, period),
        "fcf_basis": None,
    }

    # Utang: hanya utang berbunga.
    debt = _first(balance_sheet, _DEBT, period)
    if debt is None:
        long_term = _first(balance_sheet, _DEBT_LONG, period)
        short_term = _first(balance_sheet, _DEBT_SHORT, period)
        if long_term is not None or short_term is not None:
            debt = (long_term or 0.0) + (short_term or 0.0)
    if debt is None and data["equity"] and info.get("debtToEquity") is not None:
        ratio = to_number(info.get("debtToEquity"))
        if ratio is not None:
            debt = data["equity"] * ratio / 100.0
    data["debt"] = debt

    if data["ebitda"] is None and data["ebit"] is not None:
        depreciation = _first(financials, _DEPRECIATION, period)
        if depreciation is None:
            depreciation = _first(cashflow, _DEPRECIATION, period)
        if depreciation is not None:
            data["ebitda"] = data["ebit"] + depreciation

    fcf_info = to_number(info.get("freeCashflow"))
    if fcf_info is not None:
        data["fcf"] = fcf_info
        data["fcf_basis"] = "TTM"
    else:
        fcf_row = _first(cashflow, _FCF, period)
        if fcf_row is None and data["ocf"] is not None:
            fcf_row = data["ocf"] + (data["capex"] or 0.0)
        data["fcf"] = _scaled_cashflow(fcf_row, data["revenue"], None)
        data["fcf_basis"] = "FY" if data["fcf"] is not None else None

    return data


def _shares_by_year(balance_sheet: pd.DataFrame) -> Dict[int, float]:
    """Jumlah saham beredar per tahun fiskal."""
    out: Dict[int, float] = {}
    if balance_sheet is None or getattr(balance_sheet, "empty", True):
        return out
    key = next((k for k in _SHARES if k in balance_sheet.index), None)
    if not key:
        return out
    row = balance_sheet.loc[key]
    for column in row.index:
        try:
            year = int(pd.Timestamp(column).year)
        except Exception:
            continue
        value = to_number(row[column])
        if value is not None and value > 0:
            out[year] = value
    return out


def _annual_prices(history: pd.DataFrame) -> List[Dict[str, Any]]:
    """Harga tertinggi/terendah per tahun (tahun berjalan dikecualikan)."""
    if history is None or history.empty:
        return []
    frame = history.copy()
    frame.index = pd.to_datetime(frame.index)
    if frame.index.tz is not None:
        frame.index = frame.index.tz_convert(None)
    frame["Year"] = frame.index.year
    grouped = frame.groupby("Year").agg(
        High=("High", "max"), Low=("Low", "min")
    )
    current_year = pd.Timestamp.now().year
    grouped = grouped[grouped.index < current_year].tail(5)
    return [
        {"year": int(year), "high": float(row["High"]), "low": float(row["Low"])}
        for year, row in grouped.iterrows()
        if pd.notna(row["High"]) and pd.notna(row["Low"])
    ]


def _dividend_history(ticker: Any) -> Tuple[Dict[int, float], Dict[int, float]]:
    """Total dividen per tahun dan payout ratio per tahun."""
    try:
        dividends = ticker.dividends
    except Exception:
        return {}, {}
    if dividends is None or dividends.empty:
        return {}, {}
    series = dividends.copy()
    series.index = pd.to_datetime(series.index)
    if series.index.tz is not None:
        series.index = series.index.tz_convert(None)
    dps_by_year = {
        int(year): float(values.sum())
        for year, values in series.groupby(series.index.year)
        if float(values.sum()) > 0
    }
    return dps_by_year, {}


# --------------------------------------------------------------------------- #
# Fetch terpadu
# --------------------------------------------------------------------------- #

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_stock_data(stock: str) -> Dict[str, Any]:
    """Ambil data mentah satu saham IDX. Hasil di-cache 1 jam."""
    last_error: Optional[Exception] = None
    for attempt in range(3):
        try:
            ticker = yf.Ticker(stock)
            info = ticker.info or {}
            if not info.get("sector"):
                # Yahoo kadang mengembalikan info parsial; coba sekali lagi.
                try:
                    refreshed = yf.Ticker(stock).info or {}
                    for key in ("sector", "industry", "longName", "shortName"):
                        if not info.get(key) and refreshed.get(key):
                            info[key] = refreshed[key]
                except Exception:
                    pass
            if not info.get("sector"):
                fallback = sector_for_ticker(stock)
                if fallback:
                    info["sector"] = fallback

            price = None
            for key in ("currentPrice", "regularMarketPrice", "previousClose",
                        "ask", "bid"):
                price = to_number(info.get(key))
                if price and price > 0:
                    break
            if not price:
                hist_short = ticker.history(period="5d")
                if not hist_short.empty:
                    price = to_number(hist_short["Close"].dropna().iloc[-1])
            if not price or price <= 0:
                raise ValueError("Tidak ada data harga")

            financials = ticker.financials
            balance_sheet = ticker.balance_sheet
            cashflow = ticker.cashflow
            frequency = "annual"
            if (financials is None or financials.empty
                    or balance_sheet is None or balance_sheet.empty):
                financials = ticker.quarterly_financials
                balance_sheet = ticker.quarterly_balance_sheet
                cashflow = ticker.quarterly_cashflow
                frequency = "quarterly"
            if (financials is None or financials.empty
                    or balance_sheet is None or balance_sheet.empty):
                raise ValueError("Laporan keuangan tidak tersedia")

            periods = _periods(financials, balance_sheet)
            if not periods:
                raise ValueError("Periode laporan tidak cocok")

            default_currency = "IDR" if stock.upper().endswith(".JK") else "USD"
            quote_currency = info.get("currency") or default_currency
            financial_currency = info.get("financialCurrency") or default_currency
            quote_major, price_multiplier = split_currency(quote_currency)
            financial_major, _ = split_currency(financial_currency)

            fx_series = get_fx_series(financial_major, quote_major)
            if fx_series is None:
                raise ValueError(
                    f"Kurs {financial_major}->{quote_major} tidak tersedia"
                )
            fx_now = float(fx_series.iloc[-1]) if not fx_series.empty else 1.0
            price_value = price * price_multiplier

            shares = to_number(info.get("sharesOutstanding"))
            if shares is None or shares <= 0:
                shares = to_number(info.get("impliedSharesOutstanding"))
            if shares is None or shares <= 0:
                shares = _first(balance_sheet, _SHARES, periods[0])
            if shares is not None and shares <= 0:
                shares = None

            latest_period = periods[0]
            prior_period = periods[1] if len(periods) > 1 else None
            latest = _snapshot(financials, balance_sheet, cashflow,
                               latest_period, info)
            prior = (_snapshot(financials, balance_sheet, cashflow,
                               prior_period, info) if prior_period is not None else {})

            flow_factor = 4.0 if frequency == "quarterly" else 1.0
            growth_period = (periods[4] if frequency == "quarterly" and len(periods) >= 5
                             else prior_period)
            if growth_period is not None and growth_period != prior_period:
                prior_growth = _snapshot(financials, balance_sheet, cashflow,
                                         growth_period, info)
            else:
                prior_growth = prior

            history = ticker.history(period="6y", auto_adjust=False)

            shares_history = _shares_by_year(balance_sheet)
            rows: List[Dict[str, Any]] = []
            for period in periods[:6]:
                year = pd.Timestamp(period).year
                close_price = price_as_of(history, period)
                row_shares = shares_history.get(year) or shares
                rows.append({
                    "period": period,
                    "year": year,
                    "price": (close_price * price_multiplier
                              if close_price is not None else None),
                    "fx": fx_at(fx_series, period, fx_now),
                    "ni": _first(financials, _NET_INCOME, period),
                    "equity": _first(balance_sheet, _EQUITY, period),
                    "revenue": _first(financials, _REVENUE, period),
                    "shares": row_shares,
                })

            eps_by_year: Dict[int, float] = {}
            bvps_by_year: Dict[int, float] = {}
            roe_by_year: Dict[int, float] = {}
            revenue_by_year: Dict[int, float] = {}

            if frequency == "annual":
                for row in rows:
                    shares_row = row.get("shares")
                    fx_row = row.get("fx")
                    if not shares_row or not fx_row:
                        continue
                    if row.get("ni") is not None:
                        eps = row["ni"] * fx_row / shares_row
                        if math.isfinite(eps):
                            eps_by_year[row["year"]] = float(eps)
                        if row.get("equity") and row["equity"] > 0:
                            roe_by_year[row["year"]] = float(
                                row["ni"] / row["equity"] * 100.0
                            )
                    if row.get("equity") is not None:
                        bvps = row["equity"] * fx_row / shares_row
                        if math.isfinite(bvps):
                            bvps_by_year[row["year"]] = float(bvps)
                    if row.get("revenue") is not None:
                        revenue_by_year[row["year"]] = float(row["revenue"] * fx_row)
            else:
                # Gabungkan kuartal menjadi tahun fiskal (butuh 4 kuartal).
                by_year: Dict[int, List[Dict[str, Any]]] = {}
                for row in rows:
                    by_year.setdefault(row["year"], []).append(row)
                for year, group in by_year.items():
                    if len(group) < 4:
                        continue
                    group = sorted(group, key=lambda r: pd.Timestamp(r["period"]))
                    ni_total = sum(r["ni"] for r in group if r.get("ni") is not None)
                    revenue_total = sum(r["revenue"] for r in group
                                        if r.get("revenue") is not None)
                    latest_row = group[-1]
                    shares_year = latest_row.get("shares")
                    fx_year = latest_row.get("fx")
                    equity = latest_row.get("equity")
                    if not shares_year or not fx_year:
                        continue
                    if any(r.get("ni") is not None for r in group):
                        eps_by_year[year] = float(ni_total * fx_year / shares_year)
                    if equity is not None:
                        bvps_by_year[year] = float(equity * fx_year / shares_year)
                    if equity and equity > 0:
                        roe_by_year[year] = float(ni_total / equity * 100.0)
                    revenue_by_year[year] = float(revenue_total * fx_year)

            dps_by_year, _ = _dividend_history(ticker)
            dpr_by_year: Dict[int, float] = {}
            for year, dps in dps_by_year.items():
                eps = eps_by_year.get(year)
                if eps is not None and eps > 0:
                    dpr_by_year[year] = float(dps / eps * 100.0)

            # Nilai terkini (pakai kurs terakhir, bukan kurs akhir tahun buku).
            current_eps = (latest.get("net_income") * flow_factor * fx_now / shares
                           if latest.get("net_income") is not None and shares else None)
            current_bvps = (latest.get("equity") * fx_now / shares
                            if latest.get("equity") is not None and shares else None)

            annual_prices = _annual_prices(history)

            notes: List[str] = []
            if financial_major != quote_major:
                notes.append(
                    f"Laporan dalam {financial_major}, harga dalam {quote_currency}; "
                    f"dikonversi dengan kurs terakhir 1 {financial_major} = "
                    f"{fx_now:,.2f} {quote_major}."
                )
            if frequency == "quarterly":
                notes.append(
                    "Laporan tahunan kosong; dipakai laporan kuartalan dan arus "
                    "laba/pendapatan disetahunkan (x4)."
                )
            if price_multiplier != 1.0:
                notes.append(
                    f"Harga kuotasi {quote_currency} dinormalisasi ke {quote_major}."
                )

            return {
                "info": info,
                "price": price_value,
                "price_original": price,
                "shares": shares,
                "shares_by_year": shares_history,
                "financials": financials,
                "balance_sheet": balance_sheet,
                "cashflow": cashflow,
                "frequency": frequency,
                "period": latest_period,
                "prior_period": prior_period,
                "snapshot": latest,
                "prior": prior,
                "prior_growth": prior_growth,
                "flow_factor": flow_factor,
                "rows": rows,
                "annual_prices": annual_prices,
                "eps_by_year": eps_by_year,
                "bvps_by_year": bvps_by_year,
                "roe_by_year": roe_by_year,
                "revenue_by_year": revenue_by_year,
                "dps_by_year": dps_by_year,
                "dpr_by_year": dpr_by_year,
                "current_eps": current_eps,
                "current_bvps": current_bvps,
                "fx_now": fx_now,
                "currency": quote_major,
                "financial_currency": financial_major,
                "quote_currency": quote_currency,
                "notes": notes,
            }
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt < 2:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"Gagal mengambil data {stock}: {last_error}") from last_error
