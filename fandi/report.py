"""Laporan PDF gabungan FANDI."""

from __future__ import annotations

import html
import re
from datetime import datetime
from io import BytesIO
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .constants import RATIO_KEYS


PAGE1_DISCLAIMER = [
    (
        "Bukan rekomendasi investasi. Dokumen ini bersifat informatif dan "
        "edukatif; tidak mempertimbangkan tujuan, profil risiko, atau kondisi "
        "keuangan pembaca."
    ),
    (
        "Semua angka adalah skenario berbasis asumsi, bukan prediksi pasti. "
        "Hasil aktual dapat berbeda material akibat perubahan laba, harga, "
        "kurs, dan kondisi pasar."
    ),
    (
        "Nilai PER/PBV industri serta koreksi EPS/BVPS adalah input pengguna. "
        "Akurasi hasil sangat bergantung pada kebenaran input tersebut."
    ),
    (
        "Kinerja dan valuasi historis tidak menjamin kinerja masa depan. "
        "Kelipatan pasar dapat naik/turun dan tidak harus kembali ke rata-rata "
        "historis."
    ),
    (
        "Proyeksi 5 tahun dan target harga sangat sensitif terhadap asumsi "
        "pertumbuhan, margin, DPR, dan kelipatan valuasi. Perubahan kecil pada "
        "asumsi dapat mengubah hasil secara signifikan."
    ),
    (
        "Estimasi dividen tidak dijamin. Dividen bergantung pada laba, arus kas, "
        "kebijakan DPR, dan persetujuan RUPS; dividen dapat turun atau tidak "
        "dibagikan."
    ),
    (
        "Harga saham dapat berfluktuasi dan berisiko menyebabkan kerugian modal. "
        "Konsultasikan dengan penasihat keuangan berlisensi sesuai profil risiko "
        "Anda."
    ),
]


def _ascii(text: Any) -> str:
    return re.sub(r"[^\x00-\x7F]+", "", str(text)).strip()


def _esc(text: Any) -> str:
    """ASCII + escape karakter XML agar aman untuk Paragraph reportlab."""
    from xml.sax.saxutils import escape
    return escape(_ascii(text))


def _html(text: Any) -> str:
    return html.escape(_ascii(text), quote=True)


def _finite(value: Any) -> Optional[float]:
    try:
        number = float(value)
        return number if np.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _money(value: Any, currency: str = "IDR") -> str:
    try:
        number = float(value)
        if not np.isfinite(number):
            return "N/A"
    except (TypeError, ValueError):
        return "N/A"
    prefix = "Rp" if currency == "IDR" else f"{currency} "
    return f"{prefix}{number:,.0f}"


def _pct(value: Any) -> str:
    try:
        number = float(value)
        if not np.isfinite(number):
            return "N/A"
    except (TypeError, ValueError):
        return "N/A"
    return f"{number:+,.1f}%"


def _save_figure(fig: Any):
    from io import BytesIO as _BytesIO
    import matplotlib.pyplot as plt
    buffer = _BytesIO()
    fig.tight_layout()
    fig.savefig(buffer, format="png", dpi=150, facecolor="white")
    plt.close(fig)
    buffer.seek(0)
    return buffer.getvalue()


def _range_png(scenarios: pd.DataFrame, current_price: Optional[float]):
    if not isinstance(scenarios, pd.DataFrame) or scenarios.empty:
        return None
    valid = scenarios.dropna(subset=["Batas Atas", "Batas Bawah"])
    if valid.empty:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        labels = valid["Skenario"].tolist()
        lows = valid["Batas Bawah"].astype(float).tolist()
        highs = valid["Batas Atas"].astype(float).tolist()
        colors = ["#6B8E4E", "#3F5234", "#4F6B3A", "#8A6D3B", "#A7BE7A"]
        fig, ax = plt.subplots(figsize=(7.4, 3.0))
        for index, (label, low, high) in enumerate(zip(labels, lows, highs)):
            ax.barh(index, high - low, left=low,
                    color=colors[index % len(colors)], alpha=0.85)
            ax.text(high, index, f"  {low:,.0f} - {high:,.0f}",
                    va="center", fontsize=7)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        if current_price:
            ax.axvline(current_price, color="black", linestyle="--", linewidth=1)
        ax.set_title("Rentang Harga Tahun Depan", fontsize=10, color="#3F5234")
        ax.grid(axis="x", alpha=0.25)
        return _save_figure(fig)
    except Exception:
        return None


def _projection_png(frame: pd.DataFrame, current_price: Optional[float]):
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        years = frame["Tahun"].astype(int).tolist()
        low = frame["Harga Rendah"].astype(float).tolist()
        mid = frame["Harga Netral"].astype(float).tolist()
        high = frame["Harga Tinggi"].astype(float).tolist()
        fig, ax = plt.subplots(figsize=(7.4, 3.0))
        ax.fill_between(years, low, high, color="#6B8E4E", alpha=0.18, label="Rentang")
        ax.plot(years, mid, color="#6B8E4E", marker="o", linewidth=2, label="Netral")
        if current_price:
            ax.axhline(current_price, color="black", linestyle="--", linewidth=1)
        ax.set_title("Proyeksi Harga 5 Tahun", fontsize=10, color="#3F5234")
        ax.set_xlabel("Tahun")
        ax.set_ylabel("Harga")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
        return _save_figure(fig)
    except Exception:
        return None


def _dividend_png(frame: pd.DataFrame):
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        years = frame["Tahun"].astype(int).tolist()
        low = frame["DPS Rendah"].astype(float).tolist()
        mid = frame["DPS Netral"].astype(float).tolist()
        high = frame["DPS Tinggi"].astype(float).tolist()
        cumulative = frame["Kumulatif Netral"].astype(float).tolist()
        fig, ax = plt.subplots(figsize=(7.4, 3.0))
        ax.bar(years, mid, color="#4F6B3A", alpha=0.85, label="DPS Netral")
        ax.errorbar(years, mid,
                    yerr=[[max(0, m - l) for m, l in zip(mid, low)],
                          [max(0, h - m) for h, m in zip(high, mid)]],
                    fmt="none", ecolor="#7F8C7A", capsize=3)
        ax.set_title("Estimasi Dividen 5 Tahun", fontsize=10, color="#3F5234")
        ax.set_xlabel("Tahun")
        ax.set_ylabel("DPS")
        ax.grid(axis="y", alpha=0.25)
        ax2 = ax.twinx()
        ax2.plot(years, cumulative, color="#8A6D3B", marker="o",
                 linewidth=2, label="Kumulatif")
        ax2.set_ylabel("Kumulatif")
        return _save_figure(fig)
    except Exception:
        return None



def generate_pdf(results: List[Dict[str, Any]], generated_at: Optional[datetime] = None,
                 screening_results: Optional[List[Dict[str, Any]]] = None) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        HRFlowable,
        Image,
        KeepTogether,
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    NAVY = colors.HexColor("#3F5234")
    LIGHT = colors.HexColor("#F2F6EA")
    GRAY = colors.HexColor("#cccccc")
    GREEN = colors.HexColor("#4F6B3A")
    RED = colors.HexColor("#c0392b")

    buffer = BytesIO()
    page_width, _ = A4
    margin = 1.8 * cm
    width = page_width - 2 * margin

    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        rightMargin=margin, leftMargin=margin,
        topMargin=margin, bottomMargin=margin,
        title="FANDI - Analisis Fundamental",
    )

    base = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "FandiTitle", parent=base["Title"], fontSize=22, textColor=NAVY,
        spaceAfter=4, alignment=1,
    )
    subtitle_style = ParagraphStyle(
        "FandiSub", parent=base["Normal"], fontSize=9, textColor=colors.grey,
        alignment=1, spaceAfter=18,
    )
    heading_style = ParagraphStyle(
        "FandiHeading", parent=base["Heading2"], fontSize=12, textColor=NAVY,
        spaceBefore=8, spaceAfter=6,
    )
    stock_style = ParagraphStyle(
        "FandiStock", parent=base["Heading1"], fontSize=16, textColor=NAVY,
        spaceBefore=0, spaceAfter=2,
    )
    normal = base["Normal"]
    small = ParagraphStyle("FandiSmall", parent=base["Normal"], fontSize=7.5,
                           textColor=colors.grey, leading=10)
    note_cell = ParagraphStyle("FandiNoteCell", parent=base["Normal"], fontSize=7.4,
                               textColor=colors.black, leading=9)
    disclaimer_heading = ParagraphStyle(
        "FandiDisclaimerHeading", parent=base["Normal"], fontSize=9,
        textColor=NAVY, spaceBefore=2, spaceAfter=4, fontName="Helvetica-Bold",
    )
    disclaimer_style = ParagraphStyle(
        "FandiDisclaimer", parent=base["Normal"], fontSize=7.3,
        textColor=colors.HexColor("#3D4637"), leading=9, spaceAfter=2,
    )

    def table(rows, widths, header=True, align_left_from=None):
        commands = [
            ("FONTSIZE", (0, 0), (-1, -1), 8.2),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.35, GRAY),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ]
        if header:
            commands.extend([
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ALIGN", (0, 0), (-1, 0), "CENTER"),
            ])
        if align_left_from is not None:
            commands.append(("ALIGN", (align_left_from, 1), (-1, -1), "LEFT"))
        return Table(rows, colWidths=widths, style=TableStyle(commands), repeatRows=1)

    story: List[Any] = []
    stamp = generated_at or datetime.now()
    screening_source = screening_results if screening_results is not None else results

    # ---------------------------------------------------------------- cover ---
    story.append(Paragraph("FANDI", title_style))
    story.append(Paragraph(
        "Fundamental Analysis &amp; Dividend Insight<br/>"
        "Screening - Valuasi - Proyeksi 5 Tahun",
        subtitle_style,
    ))
    story.append(Paragraph(
        f"Tanggal analisis: {stamp.strftime('%d %B %Y')}",
        ParagraphStyle("date", parent=normal, fontSize=9, alignment=1, textColor=colors.grey),
    ))
    story.append(Spacer(1, 0.5 * cm))
    story.append(HRFlowable(width=width, thickness=1.2, color=NAVY))
    story.append(Spacer(1, 0.4 * cm))
    story.append(Paragraph(
        "Laporan ini menggabungkan hasil screening fundamental, rentang harga "
        "tahun depan, proyeksi harga 5 tahun, dan estimasi dividen. Semua angka "
        "adalah skenario berbasis asumsi, bukan rekomendasi investasi. Selalu "
        "verifikasi laporan keuangan emiten.",
        normal,
    ))
    story.append(Spacer(1, 0.5 * cm))

    # ------------------------------------------------------------- ringkasan ---
    if results:
        if screening_source:
            story.append(Paragraph("Screening Saham", heading_style))
            story.append(Paragraph(
                "Seluruh emiten yang dianalisis pada tahap screening: skor, "
                "coverage, dan rasio utama.",
                small,
            ))
            screening_rows = [[
                "Saham", "Sektor", "Skor", "Baik", "Coverage",
                "ROE", "ROA", "DER", "P/E", "P/B", "P/S",
            ]]
            for row in _screening_rows(screening_source):
                cells = [_ascii(cell) for cell in row]
                cells[1] = Paragraph(_esc(row[1]), note_cell)
                screening_rows.append(cells)
            story.append(table(
                screening_rows,
                [width * x for x in (0.12, 0.17, 0.07, 0.06, 0.08,
                                     0.085, 0.085, 0.08, 0.08, 0.08, 0.08)],
            ))
            story.append(Spacer(1, 0.45 * cm))

        story.append(Paragraph("Ringkasan Saham Terpilih", heading_style))
        summary_rows = [[
            "Saham", "Sektor", "Harga", "Skor", "P/E", "P/B", "P/S",
            "Target 1 th", "Proyeksi 5 th", "Div. kumulatif",
        ]]
        for item in results:
            metrics = item.get("metrics") or {}
            ratios = metrics.get("ratios") or {}
            valuation = item.get("valuation") or {}
            projection = item.get("projection") or {}
            summary = projection.get("summary") or {}
            dividend_frame = projection.get("dividends")
            cumulative = None
            if isinstance(dividend_frame, pd.DataFrame) and not dividend_frame.empty:
                cumulative = dividend_frame["Kumulatif Netral"].iloc[-1]
            scenarios = valuation.get("scenarios")
            target_1y = None
            if isinstance(scenarios, pd.DataFrame) and not scenarios.empty:
                netral = scenarios[scenarios["Skenario"] == "Estimasi Netral"]
                if not netral.empty:
                    target_1y = netral.iloc[0]["Batas Atas"]
            currency = item.get("currency", "IDR")
            summary_rows.append([
                _ascii(item.get("stock", "")),
                Paragraph(_esc(item.get("sector") or "Unknown"), note_cell),
                _money(item.get("price"), currency),
                f"{metrics.get('score', 0):.1f}",
                f"{ratios.get('P/E'):.2f}" if ratios.get("P/E") is not None else "N/A",
                f"{ratios.get('P/B'):.2f}" if ratios.get("P/B") is not None else "N/A",
                f"{ratios.get('P/S'):.2f}" if ratios.get("P/S") is not None else "N/A",
                _money(target_1y, currency),
                _money(summary.get("future_mid"), currency) if summary else "N/A",
                _money(cumulative, currency) if cumulative is not None else "N/A",
            ])
        story.append(table(
            summary_rows,
            [width * x for x in (0.11, 0.13, 0.09, 0.06, 0.065, 0.065, 0.065,
                                 0.12, 0.13, 0.12)],
        ))
        story.append(Spacer(1, 0.55 * cm))

        disclaimer_points = [
            Paragraph(f"{index}. {_esc(text)}", disclaimer_style)
            for index, text in enumerate(PAGE1_DISCLAIMER, 1)
        ]
        disclaimer_table = Table(
            [[disclaimer_points]],
            colWidths=[width],
            style=TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT),
                ("BOX", (0, 0), (-1, -1), 0.6, NAVY),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]),
        )
        story.append(KeepTogether([
            Paragraph("Catatan Penting &amp; Disclaimer", disclaimer_heading),
            disclaimer_table,
        ]))
        story.append(Spacer(1, 0.4 * cm))

    # --------------------------------------------------------- per saham ---
    for item in results:
        story.append(PageBreak())
        currency = item.get("currency", "IDR")
        stock = item.get("stock", "")
        name = item.get("company_name") or stock
        sector = item.get("sector") or "Unknown"

        story.append(Paragraph(f"{_esc(stock)} - {_esc(name)}", stock_style))
        story.append(Paragraph(f"{_esc(sector)} - {_esc(item.get('period', ''))}", small))
        story.append(HRFlowable(width=width, thickness=0.8, color=NAVY, spaceAfter=6))

        metrics = item.get("metrics") or {}
        ratios = metrics.get("ratios") or {}

        story.append(Paragraph("Metrik Utama", heading_style))
        metric_rows = [
            ["Harga", "Skor", "Coverage", "ROE", "ROA", "DER", "Dividend Yield"],
            [
                _money(item.get("price"), currency),
                f"{metrics.get('score', 0):.1f}",
                f"{metrics.get('coverage', 0)}/17",
                f"{ratios.get('ROE'):.1f}%" if ratios.get("ROE") is not None else "N/A",
                f"{ratios.get('ROA'):.1f}%" if ratios.get("ROA") is not None else "N/A",
                f"{ratios.get('DER'):.2f}" if ratios.get("DER") is not None else "N/A",
                f"{ratios.get('Dividend Yield'):.2f}%" if ratios.get("Dividend Yield") is not None else "N/A",
            ],
        ]
        story.append(table(metric_rows, [width / 7] * 7))
        story.append(Spacer(1, 0.3 * cm))

        story.append(Paragraph("Rasio Fundamental", heading_style))
        ratio_rows = [["Rasio", "Nilai", "Penilaian"]]
        evaluations = item.get("evaluations") or {}
        for key in RATIO_KEYS:
            value = ratios.get(key)
            if value is None:
                continue
            suffix = "%" if key in {
                "ROE", "ROA", "Dividend Yield", "Operating Margin", "GPM",
                "Earnings Yield", "Revenue Growth", "EPS Growth", "FCF Yield",
            } else "x" if key in {"P/E", "P/B", "P/S", "PEG Ratio"} else ""
            ratio_rows.append([
                key,
                f"{value:,.2f}{suffix}",
                _ascii(evaluations.get(key, "N/A")),
            ])
        if len(ratio_rows) > 1:
            story.append(table(ratio_rows, [width * 0.40, width * 0.30, width * 0.30]))
        story.append(Spacer(1, 0.3 * cm))

        valuation = item.get("valuation") or {}
        scenarios = valuation.get("scenarios")
        if isinstance(scenarios, pd.DataFrame) and not scenarios.empty:
            story.append(Paragraph("Rentang Harga Tahun Depan", heading_style))
            valuation_rows = [["Skenario", "Batas Bawah", "Batas Atas", "Keterangan"]]
            for _, row in scenarios.iterrows():
                note_text = _esc(row.get("_note", "")).replace(" | ", "<br/>")
                valuation_rows.append([
                    _ascii(row["Skenario"]),
                    _money(row["Batas Bawah"], currency) if pd.notna(row["Batas Bawah"]) else "N/A",
                    _money(row["Batas Atas"], currency) if pd.notna(row["Batas Atas"]) else "N/A",
                    Paragraph(note_text, note_cell),
                ])
            story.append(table(
                valuation_rows,
                [width * 0.22, width * 0.17, width * 0.17, width * 0.44],
                align_left_from=0,
            ))
            story.append(Spacer(1, 0.3 * cm))

        projection = item.get("projection") or {}
        projection_frame = projection.get("frame")
        if isinstance(projection_frame, pd.DataFrame) and not projection_frame.empty:
            story.append(Paragraph("Proyeksi 5 Tahun", heading_style))
            projection_rows = [["Tahun", "EPS", "BVPS", "Harga Rendah", "Harga Netral", "Harga Tinggi"]]
            for _, row in projection_frame.iterrows():
                projection_rows.append([
                    str(int(row["Tahun"])),
                    f"{row['EPS']:,.2f}" if pd.notna(row["EPS"]) else "N/A",
                    f"{row['BVPS']:,.2f}" if pd.notna(row["BVPS"]) else "N/A",
                    _money(row["Harga Rendah"], currency),
                    _money(row["Harga Netral"], currency),
                    _money(row["Harga Tinggi"], currency),
                ])
            story.append(table(projection_rows, [width / 6] * 6))
            story.append(Spacer(1, 0.3 * cm))

        dividend_frame = projection.get("dividends")
        if isinstance(dividend_frame, pd.DataFrame) and not dividend_frame.empty:
            story.append(Paragraph("Estimasi Dividen", heading_style))
            dividend_rows = [["Tahun", "DPS Rendah", "DPS Netral", "DPS Tinggi", "Yield", "Kumulatif"]]
            for _, row in dividend_frame.iterrows():
                dividend_rows.append([
                    str(int(row["Tahun"])),
                    f"{row['DPS Rendah']:,.2f}",
                    f"{row['DPS Netral']:,.2f}",
                    f"{row['DPS Tinggi']:,.2f}",
                    f"{row['Yield Netral (%)']:.2f}%",
                    f"{row['Kumulatif Netral']:,.2f}",
                ])
            story.append(table(dividend_rows, [width / 6] * 6))
            story.append(Spacer(1, 0.3 * cm))

        # Grafik statis (matplotlib) agar PDF tidak bergantung pada Chrome/Kaleido.
        chart_images = [
            ("Rentang Harga", _range_png(scenarios, item.get("price"))),
            ("Proyeksi 5 Tahun", _projection_png(projection_frame, item.get("price"))),
            ("Estimasi Dividen", _dividend_png(dividend_frame)),
        ]
        added_chart = False
        for label, image_bytes in chart_images:
            if image_bytes is None:
                continue
            if not added_chart:
                story.append(Paragraph("Visualisasi", heading_style))
                added_chart = True
            story.append(Paragraph(label, small))
            story.append(Image(BytesIO(image_bytes), width=width, height=width * 0.42))
            story.append(Spacer(1, 0.25 * cm))

        notes = item.get("notes") or []
        if notes:
            story.append(Paragraph("Catatan", heading_style))
            for note in notes:
                story.append(Paragraph(f"- {_esc(note)}", small))
            story.append(Spacer(1, 0.2 * cm))

    story.append(HRFlowable(width=width, thickness=0.5, color=GRAY, spaceAfter=4))
    story.append(Paragraph(
        "Dokumen dibuat otomatis oleh FANDI. Bukan rekomendasi investasi. "
        "Data bersumber dari Yahoo Finance dan dapat berbeda dengan data IDX resmi.",
        small,
    ))

    doc.build(story)
    return buffer.getvalue()


# ========================================================================== #
# Laporan HTML
# ========================================================================== #

_HTML_CSS = """
:root{
  --moss-900:#2F4027; --moss-800:#3F5234; --moss-700:#4F6B3A;
  --moss-500:#6B8E4E; --moss-300:#A7BE7A; --moss-100:#F2F6EA;
  --ink:#2D3A24; --muted:#66735C; --line:#DCE5D2; --white:#ffffff;
  --danger:#B03A2E; --bronze:#8A6D3B;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{
  margin:0;background:
    radial-gradient(circle at 8% 0%,rgba(167,190,122,.18),transparent 28rem),
    radial-gradient(circle at 96% 12%,rgba(79,107,58,.12),transparent 30rem),
    #F7F9F2;
  color:var(--ink);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
  line-height:1.55;
}
.wrap{max-width:1160px;margin:0 auto;padding:34px 20px 64px}
.hero{
  position:relative;overflow:hidden;border-radius:26px;padding:42px 44px;
  background:linear-gradient(125deg,var(--moss-900) 0%,var(--moss-700) 58%,var(--moss-500) 100%);
  color:#fff;box-shadow:0 24px 60px rgba(47,64,39,.28);
}
.hero:before{
  content:"";position:absolute;right:-60px;top:-90px;width:300px;height:300px;
  border-radius:50%;background:rgba(255,255,255,.08);
}
.hero:after{
  content:"";position:absolute;right:90px;bottom:-120px;width:240px;height:240px;
  border-radius:50%;background:rgba(167,190,122,.18);
}
.eyebrow{font-size:.72rem;letter-spacing:.22em;text-transform:uppercase;color:#DCE9C8;font-weight:700}
.hero h1{font-size:clamp(2.4rem,5vw,4rem);line-height:1;margin:.35rem 0 .55rem;letter-spacing:-.03em}
.hero p{margin:0;color:#E9F0DF;max-width:70ch}
.meta{display:flex;flex-wrap:wrap;gap:10px;margin-top:20px;position:relative;z-index:1}
.chip{display:inline-flex;align-items:center;gap:8px;padding:8px 13px;border-radius:999px;
  background:rgba(255,255,255,.13);border:1px solid rgba(255,255,255,.22);font-size:.8rem}
.dot{width:7px;height:7px;border-radius:50%;background:var(--moss-300);display:inline-block}
.section{margin-top:30px}
.section-head{display:flex;align-items:end;justify-content:space-between;gap:16px;margin-bottom:12px}
.section h2,.section-head h2{font-size:1.35rem;margin:0;color:var(--moss-900);letter-spacing:-.01em}
.section-sub{color:var(--muted);font-size:.86rem;margin:2px 0 0}
.card{background:var(--white);border:1px solid var(--line);border-radius:20px;
  box-shadow:0 14px 38px rgba(63,82,52,.07)}
.table-wrap{overflow-x:auto;border-radius:16px;border:1px solid var(--line);background:#fff}
table{width:100%;border-collapse:collapse;min-width:620px}
th{background:var(--moss-800);color:#fff;text-align:left;font-size:.74rem;
  letter-spacing:.05em;text-transform:uppercase;padding:12px 14px;white-space:nowrap}
td{padding:11px 14px;border-top:1px solid var(--line);font-size:.84rem;vertical-align:top}
tbody tr:nth-child(even) td{background:var(--moss-100)}
tbody tr:hover td{background:#E8F0DC}
.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.note{color:var(--muted);font-size:.78rem;line-height:1.45}
.pill{display:inline-block;padding:5px 10px;border-radius:999px;font-size:.72rem;font-weight:700;
  background:var(--moss-100);color:var(--moss-800);border:1px solid var(--moss-300)}
.disclaimer{margin-top:18px;padding:22px 24px;border-radius:18px;background:var(--moss-100);
  border:1px solid var(--moss-300)}
.disclaimer h3{margin:0 0 8px;color:var(--moss-900);font-size:1rem}
.disclaimer ol{margin:0;padding-left:20px;color:#3D4637;font-size:.8rem}
.disclaimer li{margin:4px 0}
.stock-card{padding:26px;margin-top:22px}
.stock-head{display:flex;flex-wrap:wrap;align-items:start;justify-content:space-between;gap:14px;
  padding-bottom:16px;border-bottom:1px solid var(--line);margin-bottom:18px}
.stock-head h2{margin:0;font-size:1.35rem;color:var(--moss-900)}
.stock-head p{margin:4px 0 0;color:var(--muted);font-size:.84rem}
.metric-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:12px;margin:16px 0}
.metric{background:var(--moss-100);border:1px solid var(--line);border-radius:14px;padding:13px 15px}
.metric span{display:block;color:var(--muted);font-size:.68rem;text-transform:uppercase;letter-spacing:.08em}
.metric strong{display:block;font-size:1.05rem;color:var(--moss-900);margin-top:3px}
.grid-2{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:18px}
h3{font-size:.95rem;color:var(--moss-800);margin:18px 0 8px}
.chart{background:#fff;border:1px solid var(--line);border-radius:16px;padding:14px;margin-top:12px}
.chart svg{display:block;width:100%;height:auto}
.notes{margin:14px 0 0;padding-left:18px;color:var(--muted);font-size:.8rem}
.footer{margin-top:38px;padding-top:18px;border-top:1px solid var(--line);color:var(--muted);font-size:.76rem}
.top-link{font-size:.76rem;color:var(--moss-700);text-decoration:none;font-weight:700}
.top-link:hover{text-decoration:underline}
@media (max-width:720px){
  .hero{padding:30px 24px;border-radius:20px}
  .stock-card{padding:18px}
  .wrap{padding:18px 12px 44px}
  table{min-width:520px}
}
@media print{
  body{background:#fff}
  .wrap{max-width:none;padding:0}
  .hero{border-radius:0;box-shadow:none}
  .card,.table-wrap,.chart{box-shadow:none;break-inside:avoid}
  .no-print{display:none}
  .section{break-inside:avoid}
  a{color:inherit;text-decoration:none}
}
"""

_HTML_PALETTE = ["#6B8E4E", "#3F5234", "#4F6B3A", "#8A6D3B", "#A7BE7A"]


def _html_table(headers: List[str], rows: List[List[str]], right_from: Optional[int] = None) -> str:
    head = "".join(f"<th>{_html(h)}</th>" for h in headers)
    body = []
    for row in rows:
        cells = []
        for index, cell in enumerate(row):
            cls = ' class="num"' if right_from is not None and index >= right_from else ""
            cells.append(f"<td{cls}>{cell}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return (
        '<div class="table-wrap"><table><thead><tr>'
        + head + "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div>"
    )


def _svg_range(scenarios: pd.DataFrame, current_price: Optional[float], currency: str) -> str:
    if not isinstance(scenarios, pd.DataFrame) or scenarios.empty:
        return ""
    rows = []
    for _, row in scenarios.iterrows():
        low = _finite(row.get("Batas Bawah"))
        high = _finite(row.get("Batas Atas"))
        if low is None or high is None:
            continue
        rows.append((str(row.get("Skenario", "")), low, high))
    if not rows:
        return ""

    width, row_h, label_w, right_pad = 920, 46, 210, 150
    plot_w = width - label_w - right_pad
    current = _finite(current_price) or 0
    max_value = max([high for _, _, high in rows] + [current, 1])
    scale = plot_w / (max_value * 1.12)
    height = 26 + row_h * len(rows) + 24

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Rentang harga tahun depan">']
    for tick in range(5):
        value = max_value * 1.12 * tick / 4
        x = label_w + value * scale
        parts.append(
            f'<line x1="{x:.1f}" y1="12" x2="{x:.1f}" y2="{height - 18}" '
            'stroke="#E3EBD9" stroke-width="1"/>'
        )
    for index, (label, low, high) in enumerate(rows):
        y = 18 + index * row_h
        x1 = label_w + low * scale
        x2 = label_w + high * scale
        color = _HTML_PALETTE[index % len(_HTML_PALETTE)]
        parts.append(
            f'<text x="0" y="{y + 19}" font-size="12" fill="#3D4637">{_html(label)}</text>'
        )
        parts.append(
            f'<rect x="{x1:.1f}" y="{y + 6}" width="{max(2.0, x2 - x1):.1f}" '
            f'height="20" rx="7" fill="{color}" opacity=".92"/>'
        )
        parts.append(
            f'<text x="{x2 + 8:.1f}" y="{y + 20}" font-size="11" fill="#4A5643">'
            f'{_html(_money(low, currency))} - {_html(_money(high, currency))}</text>'
        )
    if current:
        x = label_w + current * scale
        parts.append(
            f'<line x1="{x:.1f}" y1="8" x2="{x:.1f}" y2="{height - 18}" '
            'stroke="#2D3A24" stroke-width="1.2" stroke-dasharray="5 4"/>'
        )
        parts.append(
            f'<text x="{x + 6:.1f}" y="{height - 3}" font-size="10" fill="#2D3A24">'
            f'Harga kini {_html(_money(current, currency))}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _svg_projection(frame: pd.DataFrame, current_price: Optional[float], currency: str) -> str:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return ""
    rows = []
    for _, row in frame.iterrows():
        year = _finite(row.get("Tahun"))
        low = _finite(row.get("Harga Rendah"))
        mid = _finite(row.get("Harga Netral"))
        high = _finite(row.get("Harga Tinggi"))
        if None in (year, low, mid, high):
            continue
        rows.append((int(year), low, mid, high))
    if len(rows) < 2:
        return ""

    width, height = 920, 330
    left, right, top, bottom = 70, 30, 28, 44
    current = _finite(current_price) or 0
    values = [v for _, low, mid, high in rows for v in (low, mid, high)] + [current]
    min_value = max(0.0, min(values) * 0.92)
    max_value = max(values) * 1.06 or 1
    span = max(max_value - min_value, 1)
    plot_w, plot_h = width - left - right, height - top - bottom

    def x_at(index: int) -> float:
        return left + plot_w * index / (len(rows) - 1)

    def y_at(value: float) -> float:
        return top + plot_h * (1 - (value - min_value) / span)

    high_points = " ".join(f"{x_at(i):.1f},{y_at(high):.1f}" for i, (_, _, _, high) in enumerate(rows))
    low_points = " ".join(
        f"{x_at(i):.1f},{y_at(low):.1f}" for i, (_, low, _, _) in reversed(list(enumerate(rows)))
    )
    mid_points = " ".join(f"{x_at(i):.1f},{y_at(mid):.1f}" for i, (_, _, mid, _) in enumerate(rows))

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Proyeksi harga 5 tahun">']
    for tick in range(5):
        value = min_value + span * tick / 4
        y = y_at(value)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" '
            'stroke="#E3EBD9" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="10" '
            f'fill="#66735C">{_html(_money(value, currency))}</text>'
        )
    parts.append(
        f'<polygon points="{high_points} {low_points}" fill="#6B8E4E" opacity=".18"/>'
    )
    parts.append(
        f'<polyline points="{mid_points}" fill="none" stroke="#4F6B3A" stroke-width="3" '
        'stroke-linejoin="round" stroke-linecap="round"/>'
    )
    for index, (year, _, mid, _) in enumerate(rows):
        parts.append(
            f'<circle cx="{x_at(index):.1f}" cy="{y_at(mid):.1f}" r="5" fill="#4F6B3A" '
            'stroke="#ffffff" stroke-width="2"/>'
        )
        parts.append(
            f'<text x="{x_at(index):.1f}" y="{height - 18}" text-anchor="middle" '
            f'font-size="10" fill="#66735C">{year}</text>'
        )
    if current:
        y = y_at(current)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" '
            'stroke="#2D3A24" stroke-width="1.2" stroke-dasharray="5 4"/>'
        )
        parts.append(
            f'<text x="{width - right}" y="{y - 5:.1f}" text-anchor="end" font-size="10" '
            f'fill="#2D3A24">Harga kini {_html(_money(current, currency))}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _svg_dividends(frame: pd.DataFrame) -> str:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return ""
    rows = []
    for _, row in frame.iterrows():
        year = _finite(row.get("Tahun"))
        low = _finite(row.get("DPS Rendah"))
        mid = _finite(row.get("DPS Netral"))
        high = _finite(row.get("DPS Tinggi"))
        cumulative = _finite(row.get("Kumulatif Netral"))
        if None in (year, low, mid, high, cumulative):
            continue
        rows.append((int(year), low, mid, high, cumulative))
    if not rows:
        return ""

    width, height = 920, 320
    left, right, top, bottom = 70, 70, 28, 46
    plot_w, plot_h = width - left - right, height - top - bottom
    max_dps = max(max(high for _, _, _, high, _ in rows), 1)
    max_cum = max(max(cum for *_, cum in rows), 1)
    bar_w = min(44, plot_w / len(rows) * 0.45)

    def x_at(index: int) -> float:
        return left + plot_w * (index + 0.5) / len(rows)

    def y_dps(value: float) -> float:
        return top + plot_h * (1 - value / (max_dps * 1.15))

    def y_cum(value: float) -> float:
        return top + plot_h * (1 - value / (max_cum * 1.15))

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Estimasi dividen 5 tahun">']
    for index, (year, low, mid, high, _) in enumerate(rows):
        x = x_at(index)
        y_mid = y_dps(mid)
        parts.append(
            f'<rect x="{x - bar_w / 2:.1f}" y="{y_mid:.1f}" width="{bar_w:.1f}" '
            f'height="{max(1.0, top + plot_h - y_mid):.1f}" rx="6" fill="#4F6B3A" opacity=".88"/>'
        )
        parts.append(
            f'<line x1="{x:.1f}" y1="{y_dps(low):.1f}" x2="{x:.1f}" y2="{y_dps(high):.1f}" '
            'stroke="#66735C" stroke-width="2"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{height - 18}" text-anchor="middle" font-size="10" '
            f'fill="#66735C">{year}</text>'
        )
    cum_points = " ".join(
        f"{x_at(i):.1f},{y_cum(cum):.1f}" for i, (*_, cum) in enumerate(rows)
    )
    parts.append(
        f'<polyline points="{cum_points}" fill="none" stroke="#8A6D3B" stroke-width="2.5" '
        'stroke-linejoin="round" stroke-linecap="round"/>'
    )
    for index, (*_, cum) in enumerate(rows):
        parts.append(
            f'<circle cx="{x_at(index):.1f}" cy="{y_cum(cum):.1f}" r="4" fill="#8A6D3B"/>'
        )
    parts.append(
        f'<text x="{width - right + 8}" y="{y_cum(max_cum):.1f}" font-size="10" '
        f'fill="#66735C">Kumulatif</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def _ratio_suffix(key: str) -> str:
    if key in {"ROE", "ROA", "Dividend Yield", "Operating Margin", "GPM",
               "Earnings Yield", "Revenue Growth", "EPS Growth", "FCF Yield"}:
        return "%"
    if key in {"P/E", "P/B", "P/S", "PEG Ratio"}:
        return "x"
    return ""


def _screening_rows(results: List[Dict[str, Any]]) -> List[List[str]]:
    """Baris tabel screening: skor, coverage, dan rasio utama."""
    rows = []
    for item in results:
        metrics = item.get("metrics") or {}
        ratios = metrics.get("ratios") or {}
        rows.append([
            item.get("stock", ""),
            item.get("sector") or "Unknown",
            f"{metrics.get('score', 0):.1f}",
            str(metrics.get("good", 0)),
            f"{metrics.get('coverage', 0)}/17",
            f"{ratios.get('ROE'):.1f}%" if ratios.get("ROE") is not None else "N/A",
            f"{ratios.get('ROA'):.1f}%" if ratios.get("ROA") is not None else "N/A",
            f"{ratios.get('DER'):.2f}" if ratios.get("DER") is not None else "N/A",
            f"{ratios.get('P/E'):.2f}" if ratios.get("P/E") is not None else "N/A",
            f"{ratios.get('P/B'):.2f}" if ratios.get("P/B") is not None else "N/A",
            f"{ratios.get('P/S'):.2f}" if ratios.get("P/S") is not None else "N/A",
        ])
    return rows


def _html_summary(results: List[Dict[str, Any]]) -> str:
    if not results:
        return ""
    rows = []
    for item in results:
        metrics = item.get("metrics") or {}
        ratios = metrics.get("ratios") or {}
        valuation = item.get("valuation") or {}
        projection = item.get("projection") or {}
        summary = projection.get("summary") or {}
        currency = item.get("currency", "IDR")
        target_1y = None
        scenarios = valuation.get("scenarios")
        if isinstance(scenarios, pd.DataFrame) and not scenarios.empty:
            netral = scenarios[scenarios["Skenario"] == "Estimasi Netral"]
            if not netral.empty:
                target_1y = netral.iloc[0]["Batas Atas"]
        cumulative = None
        dividends = projection.get("dividends")
        if isinstance(dividends, pd.DataFrame) and not dividends.empty:
            cumulative = dividends["Kumulatif Netral"].iloc[-1]
        rows.append([
            f"<strong>{_html(item.get('stock', ''))}</strong>",
            _html(item.get("sector", "Unknown")),
            _html(_money(item.get("price"), currency)),
            f"{metrics.get('score', 0):.1f}",
            f"{ratios.get('P/E'):.2f}" if ratios.get("P/E") is not None else "N/A",
            f"{ratios.get('P/B'):.2f}" if ratios.get("P/B") is not None else "N/A",
            f"{ratios.get('P/S'):.2f}" if ratios.get("P/S") is not None else "N/A",
            _html(_money(target_1y, currency)),
            _html(_money(summary.get("future_mid"), currency)) if summary else "N/A",
            _html(_money(cumulative, currency)) if cumulative is not None else "N/A",
        ])
    return _html_table(
        ["Saham", "Sektor", "Harga", "Skor", "P/E", "P/B", "P/S",
         "Target 1 th", "Proyeksi 5 th", "Div. kumulatif"],
        rows, right_from=2,
    )


def _html_screening(results: List[Dict[str, Any]]) -> str:
    rows = [
        [_html(cell) for cell in row]
        for row in _screening_rows(results)
    ]
    return _html_table(
        ["Saham", "Sektor", "Skor", "Baik", "Coverage",
         "ROE", "ROA", "DER", "P/E", "P/B", "P/S"],
        rows, right_from=2,
    )


def _html_stock(item: Dict[str, Any]) -> str:
    metrics = item.get("metrics") or {}
    ratios = metrics.get("ratios") or {}
    evaluations = item.get("evaluations") or {}
    valuation = item.get("valuation") or {}
    projection = item.get("projection") or {}
    currency = item.get("currency", "IDR")
    stock = item.get("stock", "")
    name = item.get("company_name") or stock
    sector = item.get("sector") or "Unknown"
    period = item.get("period") or "-"

    metric_cards = [
        ("Harga", _money(item.get("price"), currency)),
        ("Skor", f"{metrics.get('score', 0):.1f}"),
        ("Coverage", f"{metrics.get('coverage', 0)}/17"),
        ("ROE", f"{ratios.get('ROE'):.1f}%" if ratios.get("ROE") is not None else "N/A"),
        ("ROA", f"{ratios.get('ROA'):.1f}%" if ratios.get("ROA") is not None else "N/A"),
        ("DER", f"{ratios.get('DER'):.2f}" if ratios.get("DER") is not None else "N/A"),
        ("Dividend Yield", f"{ratios.get('Dividend Yield'):.2f}%" if ratios.get("Dividend Yield") is not None else "N/A"),
    ]
    metric_html = "".join(
        f'<div class="metric"><span>{_html(label)}</span><strong>{_html(value)}</strong></div>'
        for label, value in metric_cards
    )

    ratio_rows = []
    for key in RATIO_KEYS:
        value = ratios.get(key)
        if value is None:
            continue
        ratio_rows.append([
            _html(key),
            f"{value:,.2f}{_ratio_suffix(key)}",
            _html(evaluations.get(key, "N/A")),
        ])
    ratio_table = _html_table(["Rasio", "Nilai", "Penilaian"], ratio_rows, right_from=1)

    scenarios = valuation.get("scenarios")
    valuation_table = ""
    range_svg = ""
    if isinstance(scenarios, pd.DataFrame) and not scenarios.empty:
        scenario_rows = []
        for _, row in scenarios.iterrows():
            scenario_rows.append([
                _html(row.get("Skenario", "")),
                _html(_money(row.get("Batas Bawah"), currency)) if pd.notna(row.get("Batas Bawah")) else "N/A",
                _html(_money(row.get("Batas Atas"), currency)) if pd.notna(row.get("Batas Atas")) else "N/A",
                f'<span class="note">{_html(row.get("_note", ""))}</span>',
            ])
        valuation_table = _html_table(
            ["Skenario", "Batas Bawah", "Batas Atas", "Keterangan"],
            scenario_rows, right_from=1,
        )
        range_svg = _svg_range(scenarios, item.get("price"), currency)

    frame = projection.get("frame")
    projection_table = ""
    projection_svg = ""
    if isinstance(frame, pd.DataFrame) and not frame.empty:
        projection_rows = []
        for _, row in frame.iterrows():
            projection_rows.append([
                str(int(row["Tahun"])),
                f"{row['EPS']:,.2f}" if pd.notna(row["EPS"]) else "N/A",
                f"{row['BVPS']:,.2f}" if pd.notna(row["BVPS"]) else "N/A",
                _html(_money(row["Harga Rendah"], currency)),
                _html(_money(row["Harga Netral"], currency)),
                _html(_money(row["Harga Tinggi"], currency)),
            ])
        projection_table = _html_table(
            ["Tahun", "EPS", "BVPS", "Harga Rendah", "Harga Netral", "Harga Tinggi"],
            projection_rows, right_from=1,
        )
        projection_svg = _svg_projection(frame, item.get("price"), currency)

    dividends = projection.get("dividends")
    dividend_table = ""
    dividend_svg = ""
    if isinstance(dividends, pd.DataFrame) and not dividends.empty:
        dividend_rows = []
        for _, row in dividends.iterrows():
            dividend_rows.append([
                str(int(row["Tahun"])),
                f"{row['DPS Rendah']:,.2f}",
                f"{row['DPS Netral']:,.2f}",
                f"{row['DPS Tinggi']:,.2f}",
                f"{row['Yield Netral (%)']:.2f}%",
                f"{row['Kumulatif Netral']:,.2f}",
            ])
        dividend_table = _html_table(
            ["Tahun", "DPS Rendah", "DPS Netral", "DPS Tinggi", "Yield", "Kumulatif"],
            dividend_rows, right_from=1,
        )
        dividend_svg = _svg_dividends(dividends)

    charts = []
    if range_svg:
        charts.append(f'<div class="chart"><h3>Rentang Harga Tahun Depan</h3>{range_svg}</div>')
    if projection_svg:
        charts.append(f'<div class="chart"><h3>Proyeksi Harga 5 Tahun</h3>{projection_svg}</div>')
    if dividend_svg:
        charts.append(f'<div class="chart"><h3>Estimasi Dividen 5 Tahun</h3>{dividend_svg}</div>')

    notes = item.get("notes") or []
    notes_html = ""
    if notes:
        notes_html = (
            '<h3>Catatan</h3><ul class="notes">'
            + "".join(f"<li>{_html(note)}</li>" for note in notes)
            + "</ul>"
        )

    return f"""
<article class="card stock-card">
  <div class="stock-head">
    <div>
      <h2>{_html(stock)} &mdash; {_html(name)}</h2>
      <p>{_html(sector)} &middot; {_html(period)} &middot; skor {metrics.get('score', 0):.1f}</p>
    </div>
    <span class="pill">Coverage {metrics.get('coverage', 0)}/17</span>
  </div>
  <div class="metric-grid">{metric_html}</div>
  <h3>Rasio Fundamental</h3>
  {ratio_table}
  <h3>Rentang Harga Tahun Depan</h3>
  {valuation_table}
  <h3>Proyeksi 5 Tahun</h3>
  {projection_table}
  <h3>Estimasi Dividen</h3>
  {dividend_table}
  {''.join(charts)}
  {notes_html}
</article>
"""


def generate_html(results: List[Dict[str, Any]], generated_at: Optional[datetime] = None,
                  screening_results: Optional[List[Dict[str, Any]]] = None) -> str:
    """Laporan HTML mandiri (tanpa aset eksternal) bertema hijau lumut."""
    stamp = generated_at or datetime.now()
    summary = _html_summary(results)
    screening = _html_screening(
        screening_results if screening_results is not None else results
    )
    stocks = "".join(_html_stock(item) for item in results)
    disclaimer = "".join(
        f"<li>{_html(point)}</li>" for point in PAGE1_DISCLAIMER
    )
    return f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FANDI &mdash; Laporan Analisis Fundamental</title>
<style>{_HTML_CSS}</style>
</head>
<body>
<main class="wrap">
  <header class="hero">
    <div class="eyebrow">Fundamental Analysis &amp; Dividend Insight</div>
    <h1>FANDI</h1>
    <p>Laporan analisis fundamental saham IDX: screening, rentang harga tahun depan,
       proyeksi 5 tahun, dan estimasi dividen.</p>
    <div class="meta">
      <span class="chip"><span class="dot"></span> {stamp.strftime('%d %B %Y')}</span>
      <span class="chip"><span class="dot"></span> {len(results)} saham</span>
      <span class="chip"><span class="dot"></span> Skenario, bukan rekomendasi investasi</span>
    </div>
  </header>

  <section class="section">
    <div class="section-head">
      <div>
        <h2>Screening Saham</h2>
        <p class="section-sub">Seluruh emiten yang dianalisis pada tahap screening: skor, coverage, dan rasio utama.</p>
      </div>
    </div>
    {screening}
  </section>

  <section class="section">
    <div class="section-head">
      <div>
        <h2>Ringkasan Saham Terpilih</h2>
        <p class="section-sub">Perbandingan singkat hasil screening, valuasi, dan proyeksi.</p>
      </div>
    </div>
    {summary}
    <div class="disclaimer">
      <h3>Catatan Penting &amp; Disclaimer</h3>
      <ol>{disclaimer}</ol>
    </div>
  </section>

  {stocks}

  <footer class="footer">
    <p><strong>FANDI</strong> &mdash; dibuat otomatis pada {stamp.strftime('%d %B %Y')}.
       Sumber data: Yahoo Finance. Bukan rekomendasi investasi; selalu verifikasi
       laporan keuangan emiten dan data resmi IDX.</p>
  </footer>
</main>
</body>
</html>
"""
