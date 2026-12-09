"""Laporan PDF gabungan FANDI."""

from __future__ import annotations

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



def generate_pdf(results: List[Dict[str, Any]], generated_at: Optional[datetime] = None) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        HRFlowable,
        Image,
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
        story.append(Paragraph("Ringkasan Saham Terpilih", heading_style))
        summary_rows = [[
            "Saham", "Harga", "Skor", "P/E", "P/B", "P/S",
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
                _money(item.get("price"), currency),
                f"{metrics.get('score', 0):.1f}",
                f"{ratios.get('P/E'):.2f}" if ratios.get("P/E") is not None else "N/A",
                f"{ratios.get('P/B'):.2f}" if ratios.get("P/B") is not None else "N/A",
                f"{ratios.get('P/S'):.2f}" if ratios.get("P/S") is not None else "N/A",
                _money(target_1y, currency),
                _money(summary.get("future_mid"), currency) if summary else "N/A",
                _money(cumulative, currency) if cumulative is not None else "N/A",
            ])
        story.append(table(summary_rows, [width * x for x in (0.13, 0.10, 0.07, 0.07, 0.07, 0.07, 0.12, 0.13, 0.13)]))
        story.append(Spacer(1, 0.55 * cm))

        story.append(Paragraph("Catatan Penting &amp; Disclaimer", disclaimer_heading))
        disclaimer_points = [
            Paragraph(f"{index}. {_esc(text)}", disclaimer_style)
            for index, text in enumerate(PAGE1_DISCLAIMER, 1)
        ]
        story.append(Table(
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
        ))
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
