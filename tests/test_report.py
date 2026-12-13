from __future__ import annotations

import pandas as pd

from fandi import report


def _sample_results():
    scenarios = pd.DataFrame([
        {"Skenario": "Estimasi Optimis", "Batas Atas": 1500.0,
         "Batas Bawah": 1200.0, "_note": "PER Tertinggi p75=19.0x | PER Terendah p75=10.3x (n=4)"},
        {"Skenario": "Estimasi Netral", "Batas Atas": 1400.0,
         "Batas Bawah": 1100.0, "_note": "PER Tertinggi median=15.9x | PER Terendah median=8.7x (n=4)"},
    ])
    projection = pd.DataFrame([
        {"Tahun": 2026, "EPS": 100.0, "BVPS": 500.0,
         "Harga Rendah": 900.0, "Harga Netral": 1000.0, "Harga Tinggi": 1200.0},
        {"Tahun": 2027, "EPS": 105.0, "BVPS": 520.0,
         "Harga Rendah": 950.0, "Harga Netral": 1050.0, "Harga Tinggi": 1260.0},
    ])
    dividends = pd.DataFrame([
        {"Tahun": 2026, "DPS Rendah": 20.0, "DPS Netral": 30.0,
         "DPS Tinggi": 40.0, "Yield Netral (%)": 3.0, "Kumulatif Netral": 30.0},
        {"Tahun": 2027, "DPS Rendah": 21.0, "DPS Netral": 31.5,
         "DPS Tinggi": 42.0, "Yield Netral (%)": 3.15, "Kumulatif Netral": 61.5},
    ])
    return [{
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
            "summary": {"future_mid": 1050.0, "future_low": 950.0,
                        "future_high": 1260.0, "end_year": 2027},
            "dividends": dividends,
            "notes": ["Contoh catatan data."],
        },
        "range_chart": None,
        "projection_chart": None,
        "dividend_chart": None,
        "notes": ["Contoh catatan data."],
    }]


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
    pdf = report.generate_pdf(_sample_results())
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 1000


def test_generate_html_contains_report_sections_and_theme():
    html = report.generate_html(_sample_results())
    assert html.startswith("<!DOCTYPE html>")
    assert "FANDI" in html
    assert "Screening Saham" in html
    assert "Ringkasan Saham Terpilih" in html
    assert html.index("Screening Saham") < html.index("Ringkasan Saham Terpilih")
    assert "Catatan Penting &amp; Disclaimer" in html
    assert "Oil &amp; Gas Test" in html
    assert "Energy &amp; Mining" in html
    assert "<svg" in html
    assert "#4F6B3A" in html
    assert html.count("<li>") >= 7
    assert len(html) > 8000


def test_screening_table_uses_all_analyzed_stocks():
    selected = _sample_results()
    other = dict(selected[0])
    other["stock"] = "OTHER.JK"
    other["company_name"] = "Other Company"
    other["sector"] = "Energy"
    html = report.generate_html(
        selected, screening_results=selected + [other]
    )
    screening = html[html.index("Screening Saham"):html.index("Ringkasan Saham Terpilih")]
    summary = html[html.index("Ringkasan Saham Terpilih"):]
    assert "OTHER.JK" in screening
    assert "OTHER.JK" not in summary

    pdf = report.generate_pdf(
        selected, screening_results=selected + [other]
    )
    assert pdf.startswith(b"%PDF")
