"""Konstanta bersama FANDI."""

from __future__ import annotations

from typing import Dict, Tuple

# --------------------------------------------------------------------------- #
# Rasio & skor (dari SAFS)
# --------------------------------------------------------------------------- #

RATIO_KEYS = [
    "ROE", "ROA", "DER", "P/E", "P/B", "P/S",
    "Dividend Yield", "Operating Margin", "GPM", "Earnings Yield",
    "Current Ratio", "PEG Ratio", "Revenue Growth", "EPS Growth",
    "FCF Yield", "Net Debt/EBITDA", "Interest Coverage",
]

WEIGHTS = {
    "ROE": 2.0, "ROA": 1.0, "DER": 1.0, "P/E": 1.5, "P/B": 1.5, "P/S": 1.0,
    "Dividend Yield": 1.0, "Operating Margin": 1.0, "GPM": 0.5,
    "Earnings Yield": 1.0, "Current Ratio": 1.0, "PEG Ratio": 1.0,
    "Revenue Growth": 1.5, "EPS Growth": 1.5, "FCF Yield": 1.5,
    "Net Debt/EBITDA": 1.0, "Interest Coverage": 1.0,
}

MIN_COVERAGE = 10      # minimal rasio terisi agar layak direkomendasikan
MIN_GOOD = 7           # minimal jumlah rasio "Baik"
MAX_MULTIPLE = 200.0   # kelipatan di atas ini dianggap data rusak

PCT_KEYS = {
    "ROE", "ROA", "Dividend Yield", "Operating Margin", "GPM", "Earnings Yield",
    "Revenue Growth", "EPS Growth", "FCF Yield",
}

# ("up", batas_baik, batas_biasa) atau ("down", batas_baik, batas_biasa)
GRADE_RULES: Dict[str, Tuple[str, float, float]] = {
    "ROE": ("up", 15.0, 5.0),
    "ROA": ("up", 5.0, 2.0),
    "DER": ("down", 0.8, 1.0),
    "P/E": ("down", 15.0, 25.0),
    "P/B": ("down", 1.5, 3.0),
    "P/S": ("down", 1.0, 2.0),
    "Dividend Yield": ("up", 3.75, 1.0),
    "Operating Margin": ("up", 20.0, 10.0),
    "GPM": ("up", 40.0, 20.0),
    "Earnings Yield": ("up", 10.0, 5.0),
    "Current Ratio": ("up", 2.0, 1.0),
    "PEG Ratio": ("down", 1.0, 1.5),
    "Revenue Growth": ("up", 10.0, 0.0),
    "EPS Growth": ("up", 10.0, 0.0),
    "FCF Yield": ("up", 5.0, 0.0),
    "Net Debt/EBITDA": ("down", 2.0, 4.0),
    "Interest Coverage": ("up", 5.0, 2.0),
}

SECTOR_OVERRIDES: Dict[str, Dict[str, Tuple[str, float, float]]] = {
    "Technology": {
        "P/E": ("down", 25.0, 40.0),
        "P/B": ("down", 3.0, 6.0),
        "P/S": ("down", 3.0, 6.0),
        "GPM": ("up", 60.0, 35.0),
    },
    "Communication Services": {
        "P/E": ("down", 20.0, 35.0),
        "P/B": ("down", 2.5, 5.0),
        "P/S": ("down", 2.5, 5.0),
    },
    "Healthcare": {
        "P/E": ("down", 20.0, 30.0),
        "P/B": ("down", 2.0, 4.0),
        "P/S": ("down", 2.0, 4.0),
    },
    "Consumer Defensive": {
        "P/E": ("down", 20.0, 30.0),
        "P/B": ("down", 2.0, 4.0),
        "P/S": ("down", 2.0, 4.0),
    },
    "Real Estate": {
        "P/B": ("down", 1.0, 2.0),
        "P/S": ("down", 2.0, 4.0),
        "DER": ("down", 1.5, 2.5),
    },
    "Utilities": {
        "DER": ("down", 1.5, 2.5),
    },
    "Energy": {
        "P/E": ("down", 10.0, 18.0),
        "P/B": ("down", 1.5, 3.0),
        "DER": ("down", 1.0, 2.0),
    },
    "Basic Materials": {
        "P/E": ("down", 12.0, 20.0),
        "P/B": ("down", 1.5, 3.0),
    },
}

# --------------------------------------------------------------------------- #
# Batas proyeksi & valuasi (dari PRHS / FPP)
# --------------------------------------------------------------------------- #

MAX_SANE_PER = 150.0       # PER di atas ini biasanya EPS mendekati nol
MAX_SANE_PBV = 30.0        # PBV di atas ini biasanya BVPS mendekati nol
MIN_CAGR = -0.30           # batas CAGR EPS tahunan
MAX_CAGR = 0.50            # batas CAGR EPS tahunan
MAX_GROWTH = 0.30          # batas pertumbuhan EPS/SPS untuk proyeksi
MAX_BV_GROWTH = 0.50       # batas pertumbuhan book value
MIN_RATIO_YEARS = 3        # minimal tahun positif untuk rata-rata rasio

MIN_VALID_PRICE_RATIO = 0.1
MAX_VALID_PRICE_RATIO = 10.0

# Mata uang kuotasi pecahan -> (mata uang mayor, pengali)
FRACTIONAL = {
    "GBp": ("GBP", 0.01),
    "GBX": ("GBP", 0.01),
    "ZAc": ("ZAR", 0.01),
    "ILA": ("ILS", 0.01),
}

DEFAULT_TICKERS = ["TLKM", "ARNA", "AUTO", "ADRO", "PTBA", "ASII", "ANTM"]

# Sektor keuangan tidak diikutkan dalam rekomendasi (tetap bisa dianalisis manual).
FINANCIAL_SECTOR = "Financial Services"
