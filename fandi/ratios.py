"""Rasio fundamental, grading, dan skor (logika SAFS)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .constants import (
    GRADE_RULES,
    MAX_MULTIPLE,
    MIN_COVERAGE,
    RATIO_KEYS,
    SECTOR_OVERRIDES,
    WEIGHTS,
)
from .data import fetch_stock_data, to_number


def _median(values: List[float]) -> Optional[float]:
    clean = [v for v in values if 0 < v <= MAX_MULTIPLE]
    return float(np.median(clean)) if clean else None


def dividend_yield_pct(info: Dict[str, Any], price: Optional[float]) -> Optional[float]:
    """Dividend yield dalam persen, tahan terhadap perubahan satuan yfinance."""
    rate = to_number(info.get("dividendRate"))
    if rate is not None and rate > 0 and price:
        return rate / price * 100.0
    trailing = to_number(info.get("trailingAnnualDividendYield"))
    if trailing is not None and trailing > 0:
        return trailing * 100.0
    dividend_yield = to_number(info.get("dividendYield"))
    if dividend_yield is not None:
        # yfinance >= 0.2.54 mengembalikan persen (5.88 = 5,88%).
        return dividend_yield
    return None


def compute_metrics(data: Dict[str, Any]) -> Dict[str, Any]:
    info = data["info"]
    snapshot = data["snapshot"]
    prior = data.get("prior") or {}
    growth_prior = data.get("prior_growth") or prior
    flow_factor = data.get("flow_factor", 1.0)
    price = data["price"]
    shares = data["shares"]
    fx_now = data["fx_now"]
    notes = list(data.get("notes", []))

    sector = info.get("sector") or "Unknown"
    industry = info.get("industry") or ""
    is_financial = ("financial" in sector.lower()) or ("bank" in industry.lower())

    revenue = snapshot.get("revenue")
    net_income = snapshot.get("net_income")
    equity = snapshot.get("equity")
    assets = snapshot.get("assets")
    debt = snapshot.get("debt")
    ebitda = snapshot.get("ebitda")

    net_income_annual = net_income * flow_factor if net_income is not None else None
    revenue_annual = revenue * flow_factor if revenue is not None else None
    ebitda_annual = ebitda * flow_factor if ebitda is not None else None

    market_cap = to_number(info.get("marketCap"))
    if market_cap is None and price and shares:
        market_cap = price * shares

    ratios: Dict[str, Optional[float]] = {key: None for key in RATIO_KEYS}

    # Profitabilitas (rasio, mata uang saling menghilang).
    if net_income is not None and equity and equity > 0:
        prior_equity = prior.get("equity")
        avg_equity = ((equity + prior_equity) / 2.0
                      if prior_equity and prior_equity > 0 else equity)
        ratios["ROE"] = net_income_annual / avg_equity * 100.0
    if net_income is not None and assets and assets > 0:
        prior_assets = prior.get("assets")
        avg_assets = ((assets + prior_assets) / 2.0
                      if prior_assets and prior_assets > 0 else assets)
        ratios["ROA"] = net_income_annual / avg_assets * 100.0

    # Leverage.
    if debt is not None and equity and equity > 0:
        ratios["DER"] = debt / equity

    # Valuasi: market cap (mata uang harga) dibagi fundamental yang dikonversi.
    if market_cap and fx_now:
        if net_income_annual is not None and net_income_annual > 0:
            ratios["P/E"] = market_cap / (net_income_annual * fx_now)
        if equity is not None and equity > 0:
            ratios["P/B"] = market_cap / (equity * fx_now)
        if revenue_annual is not None and revenue_annual > 0:
            ratios["P/S"] = market_cap / (revenue_annual * fx_now)

    # Kelipatan ekstrem hampir selalu berarti satuan/mata uang data tidak cocok.
    for key in ("P/E", "P/B", "P/S"):
        if ratios[key] is not None and ratios[key] > MAX_MULTIPLE:
            ratios[key] = None
            notes.append(
                f"{key} di luar batas wajar (>{MAX_MULTIPLE:.0f}x); "
                "data dianggap tidak valid."
            )

    # Dividend yield.
    dividend_price = data.get("price_original") or price
    ratios["Dividend Yield"] = dividend_yield_pct(info, dividend_price)

    # Margin.
    if snapshot.get("operating_income") is not None and revenue and revenue > 0:
        ratios["Operating Margin"] = snapshot["operating_income"] / revenue * 100.0
    if snapshot.get("gross_profit") is not None and revenue and revenue > 0:
        ratios["GPM"] = snapshot["gross_profit"] / revenue * 100.0

    # Earnings yield.
    if ratios["P/E"] is not None and ratios["P/E"] > 0:
        ratios["Earnings Yield"] = 100.0 / ratios["P/E"]

    # Likuiditas.
    current_assets = snapshot.get("current_assets")
    current_liabilities = snapshot.get("current_liabilities")
    if (current_assets is not None and current_liabilities
            and current_liabilities > 0):
        ratios["Current Ratio"] = current_assets / current_liabilities

    # Pertumbuhan.
    prior_revenue = growth_prior.get("revenue")
    if revenue is not None and prior_revenue and prior_revenue > 0:
        ratios["Revenue Growth"] = (revenue / prior_revenue - 1.0) * 100.0
    prior_income = growth_prior.get("net_income")
    if net_income is not None and prior_income and prior_income > 0:
        ratios["EPS Growth"] = (net_income / prior_income - 1.0) * 100.0
    if (ratios["P/E"] is not None and ratios["EPS Growth"] is not None
            and ratios["EPS Growth"] > 0):
        ratios["PEG Ratio"] = ratios["P/E"] / ratios["EPS Growth"]

    # Arus kas & solvabilitas.
    fcf = snapshot.get("fcf")
    if fcf is not None and market_cap and fx_now:
        fcf_factor = flow_factor if snapshot.get("fcf_basis") == "FY" else 1.0
        ratios["FCF Yield"] = fcf * fcf_factor * fx_now / market_cap * 100.0
    if debt is not None and ebitda_annual and ebitda_annual > 0:
        cash = snapshot.get("cash") or 0.0
        ratios["Net Debt/EBITDA"] = (debt - cash) / ebitda_annual
    interest = snapshot.get("interest")
    ebit = snapshot.get("ebit")
    if interest not in (None, 0) and ebit is not None:
        ratios["Interest Coverage"] = ebit / abs(interest)

    # Per-share untuk target price.
    eps_fy = (net_income_annual * fx_now / shares
              if net_income_annual is not None and fx_now and shares and shares > 0 else None)
    bvps = (equity * fx_now / shares
            if equity is not None and fx_now and shares and shares > 0 else None)

    # Median kelipatan historis (untuk target price yang tidak sirkular).
    pe_values: List[float] = []
    pb_values: List[float] = []
    if shares and shares > 0:
        for row in data.get("rows", [])[:5]:
            row_price = row.get("price")
            row_fx = row.get("fx")
            if not row_price or not row_fx:
                continue
            if row.get("ni") and row["ni"] > 0:
                eps = row["ni"] * flow_factor * row_fx / shares
                if eps > 0:
                    pe_values.append(row_price / eps)
            if row.get("equity") and row["equity"] > 0:
                book = row["equity"] * row_fx / shares
                if book > 0:
                    pb_values.append(row_price / book)

    coverage = sum(1 for value in ratios.values() if value is not None)
    if is_financial:
        notes.append(
            "Sektor keuangan (bank/asuransi) tidak didukung aplikasi; "
            "tidak diikutkan dalam rekomendasi."
        )
    if coverage < MIN_COVERAGE:
        notes.append(
            f"Data rasio terbatas ({coverage}/{len(RATIO_KEYS)}); "
            "hasil sebaiknya tidak dipakai tanpa verifikasi."
        )
    if snapshot.get("fcf_basis") == "FY":
        notes.append("FCF dihitung dari laporan tahunan (bukan TTM).")
    elif snapshot.get("fcf_basis") == "TTM":
        notes.append("FCF memakai data TTM dari Yahoo.")

    return {
        "ratios": ratios,
        "price": price,
        "company_name": info.get("longName") or info.get("shortName") or "",
        "sector": sector,
        "industry": industry,
        "is_financial": is_financial,
        "period": data["period"],
        "frequency": data["frequency"],
        "currency": data["currency"],
        "financial_currency": data["financial_currency"],
        "fx_now": fx_now,
        "shares": shares,
        "eps_fy": eps_fy,
        "bvps": bvps,
        "median_pe": _median(pe_values),
        "median_pb": _median(pb_values),
        "coverage": coverage,
        "notes": notes,
    }


def compute_target(data: Dict[str, Any], metrics: Dict[str, Any]) -> Tuple[Optional[float], str]:
    """Target price: analis -> EPS x fair PE -> BVPS x fair PB."""
    info = data["info"]
    price = data["price"]
    notes = metrics["notes"]

    analyst = to_number(info.get("targetMeanPrice"))
    if analyst is not None and analyst > 0 and price:
        if 0.3 <= analyst / price <= 3.0:
            return analyst, "Target analis"
        notes.append("Target analis di luar rentang wajar (0,3x-3x harga); diabaikan.")

    eps = metrics.get("eps_fy")
    if eps is None or eps <= 0:
        eps = to_number(info.get("forwardEps"))

    fair_pe = metrics.get("median_pe")
    fair_pe = 15.0 if fair_pe is None else float(np.clip(fair_pe, 5.0, 25.0))
    if eps is not None and eps > 0:
        target = eps * fair_pe
        basis = f"EPS x PE {fair_pe:.1f}x"
    else:
        bvps = metrics.get("bvps")
        fair_pb = metrics.get("median_pb")
        fair_pb = 1.5 if fair_pb is None else float(np.clip(fair_pb, 0.3, 4.0))
        if bvps is None or bvps <= 0:
            return None, "Tidak ada dasar"
        target = bvps * fair_pb
        basis = f"BVPS x PB {fair_pb:.1f}x"

    if price and not (0.3 <= target / price <= 3.0):
        notes.append("Target price di luar 0,3x-3x harga; diabaikan.")
        return None, basis + " (tidak valid)"
    return float(target), basis


def get_ratio_data(stocks: List[str]) -> Tuple[Dict[str, Dict[str, Optional[float]]],
                                               Dict[str, Dict[str, Any]],
                                               List[Tuple[str, str]]]:
    results: Dict[str, Dict[str, Optional[float]]] = {}
    meta: Dict[str, Dict[str, Any]] = {}
    errors: List[Tuple[str, str]] = []

    def process(stock: str):
        try:
            data = fetch_stock_data(stock)
            metrics = compute_metrics(data)
            target, basis = compute_target(data, metrics)
            metrics["target"] = target
            metrics["target_basis"] = basis
            metrics["data"] = data
            return stock, metrics, None
        except Exception as exc:  # noqa: BLE001
            return stock, None, str(exc)

    if not stocks:
        return results, meta, errors

    with ThreadPoolExecutor(max_workers=min(4, len(stocks))) as executor:
        futures = {executor.submit(process, stock): stock for stock in stocks}
        for future in as_completed(futures):
            stock, metrics, error = future.result()
            if error:
                errors.append((stock, error))
            else:
                results[stock] = metrics["ratios"]
                meta[stock] = metrics
    return results, meta, errors


def grade_ratio(key: str, value: Any, sector: str = "Unknown") -> str:
    number = to_number(value)
    if number is None:
        return "N/A"
    rule = (SECTOR_OVERRIDES.get(sector, {}) or {}).get(key) or GRADE_RULES.get(key)
    if rule is None:
        return "N/A"
    direction, good, mid = rule

    if direction == "up":
        if number >= good:
            return "Baik"
        if number >= mid:
            return "Biasa"
        return "Buruk"

    if key in ("P/E", "P/B", "P/S", "PEG Ratio") and number <= 0:
        return "Buruk"
    if key == "DER" and number < 0:
        return "Buruk"
    if number <= good:
        return "Baik"
    if number <= mid:
        return "Biasa"
    return "Buruk"


def evaluate_ratios(ratio_data: Dict[str, Dict[str, Optional[float]]],
                    manual_values: Optional[Dict[str, Dict[str, str]]] = None,
                    meta: Optional[Dict[str, Dict[str, Any]]] = None):
    """Evaluasi rasio. Nilai manual diterapkan pada salinan, bukan data asli."""
    manual_values = manual_values or {}
    meta = meta or {}
    evaluations: Dict[str, Dict[str, str]] = {}
    scores: Dict[str, float] = {}
    good_counts: Dict[str, int] = {}
    coverage: Dict[str, int] = {}

    for stock, base in ratio_data.items():
        ratios = dict(base)
        for key, raw in (manual_values.get(stock) or {}).items():
            if str(raw).strip() == "":
                continue
            try:
                ratios[key] = float(raw)
            except (TypeError, ValueError):
                continue

        sector = (meta.get(stock) or {}).get("sector", "Unknown")
        labels = {key: grade_ratio(key, ratios.get(key), sector) for key in RATIO_KEYS}
        evaluations[stock] = labels
        scores[stock] = round(
            sum(WEIGHTS[k] for k, v in labels.items() if v == "Baik")
            + 0.5 * sum(WEIGHTS[k] for k, v in labels.items() if v == "Biasa"),
            2,
        )
        good_counts[stock] = sum(1 for v in labels.values() if v == "Baik")
        coverage[stock] = sum(1 for v in labels.values() if v != "N/A")

    return evaluations, scores, good_counts, coverage
