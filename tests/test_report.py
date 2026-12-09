from __future__ import annotations

import pandas as pd

from fandi import report


def test_page1_disclaimer_has_seven_ordered_points():
    points = report.PAGE1_DISCLAIMER
    assert len(points) == 7
    assert points[0].startswith("Bukan rekomendasi investasi")
    assert "skenario berbasis asumsi" in points[1]
    assert "input pengguna" in points[2]
    assert "historis tidak menjamin" in points[3]
    assert "Proyeksi 5 tahun" in points[4]
    assert "Estimasi dividen" in points[5]
    assert "kerugian modal" in points[6]


def test_generate_pdf_returns_pdf_bytes():
    scenarios = pd.DataFrame([
        {"Skenario": "Estimasi Netral", "Batas Atas": 1500.0,
         "Batas Bawah": 1200.0,
         "_note": "PER Tertinggi median=15.9x | PER Terendah median=8.7x (n=4)"},
    ])
    projection = pd.DataFrame([
        {"Tahun": 2026, "EPS": 100.0, "BVPS": 500.0,
         "Harga Rendah": 900.0, "Harga Netral": 1000.0, "Harga Tinggi": 1200.0},
    ])
    dividends = pd.DataFrame([
        {"Tahun": 2026, "DPS Rendah": 20.0, "DPS Netral": 30.0,
         "DPS Tinggi": 40.0, "Yield Netral (%)": 3.0,
         "Kumulatif Netral": 30.0},
    ])
    results = [{
        "stock": "TEST.JK",
        "company_name": "Oil & Gas Test",
        "sector": "Energy & Mining",
        "period": "2025-12-31",
        "price": 1000.0,
        "currency": "IDR",
        "metrics": {
            "score": 12.5,
            "coverage": 16,
            "ratios": {"ROE": 20.0, "P/E": 10.0, "P/B": 1.5, "P/S": 1.0},
        },
        "evaluations": {"ROE": "Baik", "P/E": "Baik"},
        "valuation": {"scenarios": scenarios},
        "projection": {
            "frame": projection,
            "summary": {"future_mid": 1000.0, "future_low": 900.0,
                        "future_high": 1200.0, "end_year": 2030},
            "dividends": dividends,
            "notes": [],
        },
        "range_chart": None,
        "projection_chart": None,
        "dividend_chart": None,
        "notes": [],
    }]
    pdf = report.generate_pdf(results)
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 1000
