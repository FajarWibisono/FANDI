"""FANDI - Fundamental Analysis & Dividend Insight.

Wizard satu halaman:
1. Screening (SAFS)
2. Valuasi rentang harga tahun depan (PRHS)
3. Proyeksi 5 tahun + estimasi dividen (FPP)
4. Ringkasan + PDF
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

from fandi import charts, peers, projection, ratios, valuation
from fandi.constants import (
    DEFAULT_TICKERS,
    MIN_COVERAGE,
    MIN_GOOD,
    RATIO_KEYS,
)
from fandi.data import fetch_stock_data
from fandi.report import generate_html, generate_pdf

st.set_page_config(page_title="FANDI", page_icon="📊", layout="wide")

st.markdown("""
<style>
    .block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
    .fandi-header {
        background: linear-gradient(120deg, #2F4027 0%, #4F6B3A 55%, #6B8E4E 100%);
        color: white; border-radius: 16px; padding: 22px 26px; margin-bottom: 18px;
    }
    .fandi-header h1 {color: white; margin: 0 0 4px 0; font-size: 2.0rem;}
    .fandi-header p {color: #E9F0DF; margin: 0; font-size: 0.95rem;}
    .step-pill {
        display: inline-block; padding: 5px 12px; border-radius: 999px;
        font-size: 0.82rem; margin-right: 6px; background: #F2F6EA; color: #3F5234;
    }
    .step-pill.active {background: #4F6B3A; color: white; font-weight: 600;}
    .metric-note {color: #5E6B55; font-size: 0.85rem;}
    div[data-testid="stSidebar"] .st-key-sidebar_restart button {
        background-color: #FF4B4B !important;
        border-color: #FF4B4B !important;
        color: #ffffff !important;
        font-weight: 600;
    }
    div[data-testid="stSidebar"] .st-key-sidebar_restart button:hover {
        background-color: #E03C3C !important;
        border-color: #E03C3C !important;
    }
    div[data-testid="stSidebar"] .st-key-sidebar_restart button:active {
        background-color: #C62828 !important;
        border-color: #C62828 !important;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="fandi-header">
  <h1>📊 FANDI</h1>
  <p>Fundamental Analysis &amp; Dividend Insight &mdash; screening, valuasi, dan proyeksi 5 tahun dalam satu alur.</p>
</div>
""", unsafe_allow_html=True)

_DEFAULTS: Dict[str, Any] = {
    "step": 1,
    "stocks": [],
    "ratio_data": {},
    "meta": {},
    "errors": [],
    "selected": [],
    "val_results": {},
    "proj_results": {},
    "pdf_bytes": None,
    "html_report": None,
    "active_stock": None,
}
for _key, _value in _DEFAULTS.items():
    if _key not in st.session_state:
        st.session_state[_key] = _value


# --------------------------------------------------------------------------- #
# Helper
# --------------------------------------------------------------------------- #

def normalize_ticker(text: str) -> str:
    ticker = text.strip().upper()
    if ":" in ticker:
        ticker = ticker.split(":")[-1]
    if ticker and "." not in ticker:
        ticker += ".JK"
    return ticker


def fmt_value(key: str, value: Optional[float]) -> str:
    if value is None or not np.isfinite(value):
        return "N/A"
    if key in {
        "ROE", "ROA", "Dividend Yield", "Operating Margin", "GPM",
        "Earnings Yield", "Revenue Growth", "EPS Growth", "FCF Yield",
    }:
        return f"{value:.2f}%"
    return f"{value:.2f}"


def fmt_money(value: Optional[float], currency: str = "IDR") -> str:
    if value is None or not np.isfinite(value):
        return "N/A"
    prefix = "Rp" if currency == "IDR" else f"{currency} "
    return f"{prefix}{value:,.0f}"


def fmt_percent(value: Optional[float]) -> str:
    if value is None or not np.isfinite(value):
        return "N/A"
    return f"{value:+.1f}%"


def period_label(value: Any) -> str:
    try:
        return pd.Timestamp(value).strftime("%Y-%m-%d")
    except Exception:
        return str(value or "")


def show_df(frame: pd.DataFrame, **kwargs) -> None:
    try:
        st.dataframe(frame, width="stretch", **kwargs)
    except TypeError:
        st.dataframe(frame, use_container_width=True, **kwargs)


def show_chart(fig: Any) -> None:
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def step_bar(current: int) -> None:
    labels = ["1. Screening", "2. Valuasi", "3. Proyeksi", "4. Ringkasan"]
    html = "".join(
        f'<span class="step-pill{" active" if index + 1 == current else ""}">{label}</span>'
        for index, label in enumerate(labels)
    )
    st.markdown(html, unsafe_allow_html=True)


def goto(step: int) -> None:
    st.session_state.step = step
    st.rerun()


def score_table() -> pd.DataFrame:
    ratio_data = st.session_state.ratio_data
    meta = st.session_state.meta
    evaluations, scores, good_counts, coverage = ratios.evaluate_ratios(
        ratio_data, {}, meta
    )
    rows = []
    for stock in st.session_state.stocks:
        if stock not in ratio_data:
            continue
        info = meta.get(stock, {})
        data = info.get("data") or {}
        ratio = ratio_data[stock]
        rows.append({
            "Saham": stock,
            "Sektor": (
                info.get("sector")
                or (data.get("info") or {}).get("sector")
                or "Unknown"
            ),
            "Harga": fmt_money(info.get("price"), data.get("currency", "IDR")),
            "ROE": fmt_value("ROE", ratio.get("ROE")),
            "ROA": fmt_value("ROA", ratio.get("ROA")),
            "DER": fmt_value("DER", ratio.get("DER")),
            "P/E": fmt_value("P/E", ratio.get("P/E")),
            "P/B": fmt_value("P/B", ratio.get("P/B")),
            "P/S": fmt_value("P/S", ratio.get("P/S")),
            "DY": fmt_value("Dividend Yield", ratio.get("Dividend Yield")),
            "Skor": scores.get(stock, 0),
            "Baik": good_counts.get(stock, 0),
            "Coverage": f"{coverage.get(stock, 0)}/{len(RATIO_KEYS)}",
        })
    return pd.DataFrame(rows)


def recommendations() -> List[str]:
    ratio_data = st.session_state.ratio_data
    meta = st.session_state.meta
    _, scores, good_counts, coverage = ratios.evaluate_ratios(ratio_data, {}, meta)
    eligible = []
    for stock in st.session_state.stocks:
        info = meta.get(stock) or {}
        if not info or stock not in ratio_data:
            continue
        if info.get("is_financial"):
            continue
        if coverage.get(stock, 0) < MIN_COVERAGE:
            continue
        if good_counts.get(stock, 0) < MIN_GOOD:
            continue
        eligible.append(stock)
    eligible.sort(key=lambda s: (-scores.get(s, 0), -good_counts.get(s, 0)))
    return eligible[:3]


def render_sidebar() -> None:
    """Sidebar rekomendasi untuk navigasi cepat ke form valuasi."""
    st.sidebar.markdown("## 🌿 Rekomendasi Screening")
    if not st.session_state.ratio_data:
        st.sidebar.caption("Jalankan screening untuk melihat rekomendasi.")
    else:
        top = recommendations()
        if not top:
            st.sidebar.info(
                "Belum ada saham yang memenuhi syarat rekomendasi. "
                "Anda tetap bisa memilih saham di langkah Screening."
            )
        else:
            _, scores, _, coverage = ratios.evaluate_ratios(
                st.session_state.ratio_data, {}, st.session_state.meta
            )
            st.sidebar.caption("Klik saham untuk langsung membuka form valuasi.")
            for stock in top:
                label = (
                    f"{stock} · skor {scores.get(stock, 0):.1f} "
                    f"· {coverage.get(stock, 0)}/{len(RATIO_KEYS)}"
                )
                clicked = st.sidebar.button(
                    label, key=f"sidebar_{stock}", use_container_width=True
                )
                sector = ((st.session_state.meta.get(stock) or {}).get("sector")
                          or "Sektor tidak diketahui")
                st.sidebar.caption(f"↳ Sektor: **{sector}**")
                if clicked:
                    st.session_state.active_stock = stock
                    selected = list(st.session_state.selected)
                    if stock not in selected:
                        selected.append(stock)
                    st.session_state.selected = selected
                    st.session_state.pop("selected_widget", None)
                    st.session_state.step = 2
                    st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "[📄 Data PER/PBV industri di IDX]"
        "(https://www.idx.co.id/id/data-pasar/laporan-statistik/digital-statistic/)"
    )
    if st.sidebar.button(
        "🔄 Restart Aplikasi",
        key="sidebar_restart",
        use_container_width=True,
    ):
        st.session_state.clear()
        st.rerun()


# --------------------------------------------------------------------------- #
# Step 1 - Screening
# --------------------------------------------------------------------------- #

def render_screening() -> None:
    st.subheader("1. Screening Fundamental")
    ticker_input = st.text_input(
        "Masukkan kode saham (maks. 7, pisahkan dengan koma)",
        value=", ".join(DEFAULT_TICKERS),
        help="Contoh: TLKM, ARNA, AUTO, ADRO. Akhiran .JK ditambahkan otomatis.",
        key="ticker_input",
    )
    raw = [part for part in ticker_input.split(",") if part.strip()]
    stocks = list(dict.fromkeys(normalize_ticker(part) for part in raw))[:7]

    if st.button("🔍 Analisis Fundamental", type="primary"):
        if not stocks:
            st.error("Masukkan minimal satu kode saham.")
        else:
            with st.spinner("Mengambil data dan menghitung rasio..."):
                ratio_data, meta, errors = ratios.get_ratio_data(stocks)
            st.session_state.stocks = stocks
            st.session_state.ratio_data = ratio_data
            st.session_state.meta = meta
            st.session_state.errors = errors
            st.session_state.val_results = {}
            st.session_state.proj_results = {}
            st.session_state.pdf_bytes = None
            st.session_state.html_report = None
            top = recommendations()
            st.session_state.selected = top if top else list(ratio_data.keys())
            st.session_state.active_stock = (
                top[0] if top else (next(iter(ratio_data), None))
            )
            st.session_state.pop("selected_widget", None)
            st.rerun()

    if not st.session_state.ratio_data:
        return

    for stock, message in st.session_state.errors:
        st.warning(f"Gagal mengambil data **{stock}**: {message}")

    frame = score_table()
    if frame.empty:
        st.info("Belum ada data yang berhasil diambil.")
        return

    show_df(frame, hide_index=True)
    chart = charts.score_chart(
        frame["Saham"].tolist(),
        frame["Skor"].astype(float).tolist(),
    )
    show_chart(chart)

    top = recommendations()
    if top:
        st.markdown("**Rekomendasi awal (lolos screening):**")
        for stock in top:
            sector = ((st.session_state.meta.get(stock) or {}).get("sector")
                      or "Sektor tidak diketahui")
            st.markdown(f"- **{stock}** — {sector}")
    else:
        st.warning(
            f"Tidak ada saham yang memenuhi syarat rekomendasi "
            f"(min. {MIN_GOOD} rasio Baik dan {MIN_COVERAGE} rasio terisi; "
            "sektor keuangan dikecualikan)."
        )

    analyzed = [stock for stock in st.session_state.stocks
                if stock in st.session_state.ratio_data]
    selected = st.multiselect(
        "Saham yang dilanjutkan ke valuasi & proyeksi",
        options=analyzed,
        default=[s for s in st.session_state.selected if s in analyzed],
        key="selected_widget",
    )
    st.session_state.selected = selected

    col1, col2 = st.columns([1, 4])
    with col1:
        if st.button("Lanjut ke Valuasi →", type="primary", disabled=not selected):
            goto(2)


# --------------------------------------------------------------------------- #
# Step 2 - Valuasi
# --------------------------------------------------------------------------- #

def _ensure_state(key: str, value: Any) -> None:
    if key not in st.session_state:
        st.session_state[key] = value


def render_valuation() -> None:
    st.subheader("2. Valuasi & Rentang Harga Tahun Depan")
    selected = st.session_state.selected
    if not selected:
        st.info("Pilih minimal satu saham di langkah Screening.")
        if st.button("← Kembali ke Screening"):
            goto(1)
        return

    active = st.session_state.get("active_stock")
    if active in selected:
        selected = [active] + [stock for stock in selected if stock != active]

    tabs = st.tabs(selected)
    for index, stock in enumerate(selected):
        with tabs[index]:
            info = st.session_state.meta.get(stock) or {}
            data = info.get("data")
            if not data:
                st.error(f"Data {stock} tidak tersedia.")
                continue

            currency = data.get("currency", "IDR")
            try:
                hist = valuation.build_hist_table(data)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Gagal menyiapkan tabel historis {stock}: {exc}")
                continue
            if hist.empty:
                st.warning("Data harga tahunan tidak tersedia.")
                continue

            st.caption(
                f"{info.get('sector', 'Unknown')} · laporan "
                f"{data.get('financial_currency')} → {currency} · "
                f"periode {period_label(data.get('period'))}"
            )

            edited = st.data_editor(
                hist,
                column_config={
                    "Tahun": st.column_config.NumberColumn("Tahun", disabled=True, format="%d"),
                    "Harga Tertinggi": st.column_config.NumberColumn("Harga Tertinggi", format="%.0f", disabled=True),
                    "Harga Terendah": st.column_config.NumberColumn("Harga Terendah", format="%.0f", disabled=True),
                    "EPS": st.column_config.NumberColumn("EPS ✏️", format="%.2f"),
                    "BVPS": st.column_config.NumberColumn("BVPS ✏️", format="%.2f"),
                    "PER Tertinggi": st.column_config.NumberColumn("PER Tertinggi", format="%.2f", disabled=True),
                    "PER Terendah": st.column_config.NumberColumn("PER Terendah", format="%.2f", disabled=True),
                    "PBV Tertinggi": st.column_config.NumberColumn("PBV Tertinggi", format="%.2f", disabled=True),
                    "PBV Terendah": st.column_config.NumberColumn("PBV Terendah", format="%.2f", disabled=True),
                },
                hide_index=True,
                num_rows="fixed",
                key=f"hist_editor_{stock}",
            )
            try:
                edited = valuation.recalc_derived(edited)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Gagal menghitung rasio historis {stock}: {exc}")
                continue

            eps_hist = {
                int(row["Tahun"]): float(row["EPS"])
                for _, row in edited.iterrows()
                if pd.notna(row["EPS"]) and float(row["EPS"]) > 0
            }
            cagr, eps_auto = valuation.estimate_eps_growth(eps_hist)

            latest_bvps = None
            if not edited.empty:
                valid_bvps = edited["BVPS"].dropna()
                if not valid_bvps.empty:
                    latest_bvps = float(valid_bvps.iloc[-1])

            _ensure_state(f"val_eps_{stock}", float(eps_auto or data.get("current_eps") or 0))
            _ensure_state(f"val_bvps_{stock}", float(data.get("current_bvps") or latest_bvps or 0))
            _ensure_state(f"val_per_{stock}", 0.0)
            _ensure_state(f"val_pbv_{stock}", 0.0)

            left, right = st.columns(2)
            with left:
                if cagr is not None and eps_auto is not None:
                    st.info(
                        f"CAGR EPS historis: **{cagr * 100:.1f}%/tahun** · "
                        f"EPS estimasi otomatis: **{fmt_money(eps_auto, currency)}**"
                    )
                else:
                    st.warning("Data EPS historis terbatas; isi EPS estimasi manual.")
                eps_est = st.number_input(
                    "EPS Estimasi Tahun Depan",
                    min_value=0.0,
                    step=10.0,
                    format="%.2f",
                    key=f"val_eps_{stock}",
                )
                bvps = st.number_input(
                    "BVPS Saat Ini",
                    min_value=0.0,
                    step=10.0,
                    format="%.2f",
                    key=f"val_bvps_{stock}",
                )

            with right:
                st.markdown("**Rata-rata industri** (auto-suggest dari peer, bisa dioverride)")
                st.markdown(
                    "📄 **Petunjuk:** ambil angka rata-rata PER dan PBV industri "
                    "dari [Digital Statistic IDX]"
                    "(https://www.idx.co.id/id/data-pasar/laporan-statistik/digital-statistic/) "
                    "→ *Summary Financial Ratio by Industry*, lalu isi manual di bawah."
                )
                if st.button("🔎 Hitung median peer", key=f"peer_btn_{stock}"):
                    with st.spinner("Menghitung median peer..."):
                        peer_result = peers.median_peer_multiples(
                            stock, info.get("sector", ""), info.get("industry", "")
                        )
                    st.session_state[f"peer_result_{stock}"] = peer_result
                    if peer_result:
                        if peer_result.get("per") is not None:
                            st.session_state[f"val_per_{stock}"] = float(peer_result["per"])
                        if peer_result.get("pbv") is not None:
                            st.session_state[f"val_pbv_{stock}"] = float(peer_result["pbv"])
                    st.rerun()

                peer_result = st.session_state.get(f"peer_result_{stock}")
                if peer_result:
                    st.caption(
                        f"Median peer: PER {peer_result.get('per'):.2f}x "
                        f"(n={peer_result.get('n_per', 0)}), "
                        f"PBV {peer_result.get('pbv'):.2f}x "
                        f"(n={peer_result.get('n_pbv', 0)})"
                        if peer_result.get("per") is not None and peer_result.get("pbv") is not None
                        else "Median peer belum lengkap; isi manual."
                    )

                per_industri = st.number_input(
                    "PER Industri", min_value=0.0, step=0.5, format="%.2f",
                    key=f"val_per_{stock}",
                )
                pbv_industri = st.number_input(
                    "PBV Industri", min_value=0.0, step=0.1, format="%.2f",
                    key=f"val_pbv_{stock}",
                )

            try:
                scenarios = valuation.calculate_scenarios(
                    edited, eps_est, bvps if bvps > 0 else None,
                    per_industri if per_industri > 0 else None,
                    pbv_industri if pbv_industri > 0 else None,
                )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Gagal menghitung skenario {stock}: {exc}")
                continue
            display = scenarios.copy()
            display["Batas Atas"] = display["Batas Atas"].apply(
                lambda v: fmt_money(v, currency)
            )
            display["Batas Bawah"] = display["Batas Bawah"].apply(
                lambda v: fmt_money(v, currency)
            )
            display = display.rename(columns={"_note": "Keterangan"})
            show_df(display, hide_index=True)

            range_chart = charts.range_chart(scenarios, info.get("price"))
            if range_chart is not None:
                show_chart(range_chart)

            current_price = info.get("price")
            upper_values = pd.to_numeric(scenarios["Batas Atas"], errors="coerce").dropna()
            lower_values = pd.to_numeric(scenarios["Batas Bawah"], errors="coerce").dropna()
            if current_price and not upper_values.empty and float(upper_values.max()) > 5 * current_price:
                st.warning(
                    "Hasil estimasi sangat tinggi (>5x harga saat ini). "
                    "Periksa EPS/BVPS dan angka industri sebelum memakai estimasi."
                )
            if current_price and not lower_values.empty and float(lower_values.min()) < 0.2 * current_price:
                st.info(
                    "Sebagian skenario jauh di bawah harga saat ini. Ini bisa wajar "
                    "jika laba sedang menurun, tetapi verifikasi data historisnya."
                )

            st.session_state.val_results[stock] = {
                "scenarios": scenarios,
                "eps_est": eps_est,
                "bvps": bvps,
                "eps_history": eps_hist,
                "per_industri": per_industri,
                "pbv_industri": pbv_industri,
                "range_chart": range_chart,
            }

    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Kembali ke Screening"):
            goto(1)
    with col2:
        if st.button("Lanjut ke Proyeksi →", type="primary"):
            goto(3)


# --------------------------------------------------------------------------- #
# Step 3 - Proyeksi
# --------------------------------------------------------------------------- #

def render_projection() -> None:
    st.subheader("3. Proyeksi Harga 5 Tahun & Estimasi Dividen")
    selected = st.session_state.selected
    if not selected:
        st.info("Pilih saham di langkah Screening.")
        if st.button("← Kembali"):
            goto(1)
        return

    tabs = st.tabs(selected)
    for index, stock in enumerate(selected):
        with tabs[index]:
            info = st.session_state.meta.get(stock) or {}
            data = info.get("data")
            if not data:
                st.error(f"Data {stock} tidak tersedia.")
                continue

            currency = data.get("currency", "IDR")
            val = st.session_state.val_results.get(stock) or {}
            try:
                result = projection.build_projection(
                    data, horizon=5, multiple_source="median",
                    eps_history=val.get("eps_history"),
                    bvps_current=val.get("bvps"),
                )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Gagal menghitung proyeksi {stock}: {exc}")
                continue
            summary = result.get("summary") or {}

            if not summary:
                st.warning("Proyeksi tidak dapat dihitung: " + " ".join(result.get("notes", [])))
                continue

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Harga Saat Ini", fmt_money(summary.get("price"), currency))
            c2.metric(
                f"Proyeksi {summary.get('end_year')} (netral)",
                fmt_money(summary.get("future_mid"), currency),
                delta=fmt_percent(summary.get("upside_mid")),
            )
            c3.metric("Rentang", f"{fmt_money(summary.get('future_low'), currency)} – "
                                 f"{fmt_money(summary.get('future_high'), currency)}")
            c4.metric("CAGR / MoS", f"{fmt_percent(summary.get('cagr_mid'))} · "
                                    f"{fmt_percent(summary.get('mos_mid'))}")

            frame = result.get("frame")
            if isinstance(frame, pd.DataFrame) and not frame.empty:
                display = frame.copy()
                for column in ("Harga Rendah", "Harga Netral", "Harga Tinggi"):
                    display[column] = display[column].apply(
                        lambda v: fmt_money(v, currency)
                    )
                show_df(display, hide_index=True)

            projection_chart = charts.projection_chart(frame, summary.get("price"))
            if projection_chart is not None:
                show_chart(projection_chart)

            dividends = result.get("dividends")
            if isinstance(dividends, pd.DataFrame) and not dividends.empty:
                st.markdown("#### Estimasi Dividen")
                display_div = dividends.copy()
                display_div["Yield Netral (%)"] = display_div["Yield Netral (%)"].apply(
                    lambda v: f"{v:.2f}%"
                )
                show_df(display_div, hide_index=True)
                dividend_chart = charts.dividend_chart(dividends)
                if dividend_chart is not None:
                    show_chart(dividend_chart)
                cumulative = dividends["Kumulatif Netral"].iloc[-1]
                st.caption(
                    f"Total dividen kumulatif 5 tahun (netral): "
                    f"**{fmt_money(cumulative, currency)}** per saham."
                )

            for note in result.get("notes", []):
                st.caption(f"• {note}")

            st.session_state.proj_results[stock] = {
                **result,
                "projection_chart": projection_chart,
                "dividend_chart": charts.dividend_chart(dividends)
                if isinstance(dividends, pd.DataFrame) else None,
            }

    col1, col2 = st.columns(2)
    with col1:
        if st.button("← Kembali ke Valuasi"):
            goto(2)
    with col2:
        if st.button("Lanjut ke Ringkasan →", type="primary"):
            goto(4)


# --------------------------------------------------------------------------- #
# Step 4 - Ringkasan & PDF
# --------------------------------------------------------------------------- #

def build_report_results(selected: List[str]) -> List[Dict[str, Any]]:
    results = []
    for stock in selected:
        info = st.session_state.meta.get(stock) or {}
        data = info.get("data") or {}
        proj = st.session_state.proj_results.get(stock) or {}
        val = st.session_state.val_results.get(stock) or {}
        evaluations, scores, good_counts, coverage = ratios.evaluate_ratios(
            {stock: st.session_state.ratio_data.get(stock, {})},
            {},
            {stock: info},
        )
        notes = list(info.get("notes", [])) + list(proj.get("notes", []))
        results.append({
            "stock": stock,
            "company_name": info.get("company_name") or stock,
            "sector": (
                info.get("sector")
                or (data.get("info") or {}).get("sector")
                or "Unknown"
            ),
            "period": str(info.get("period", ""))[:10],
            "price": info.get("price"),
            "currency": data.get("currency", "IDR"),
            "metrics": {
                "score": scores.get(stock, 0),
                "coverage": coverage.get(stock, 0),
                "good": good_counts.get(stock, 0),
                "ratios": st.session_state.ratio_data.get(stock, {}),
            },
            "evaluations": evaluations.get(stock, {}),
            "valuation": val,
            "projection": proj,
            "range_chart": val.get("range_chart"),
            "projection_chart": proj.get("projection_chart"),
            "dividend_chart": proj.get("dividend_chart"),
            "notes": notes,
        })
    return results


def report_data(selected: List[str]):
    """Kembalikan (hasil saham terpilih, hasil seluruh emiten screening)."""
    all_stocks = [
        stock for stock in st.session_state.stocks
        if stock in st.session_state.ratio_data
    ]
    screening_results = build_report_results(all_stocks)
    by_stock = {item["stock"]: item for item in screening_results}
    results = [by_stock[stock] for stock in selected if stock in by_stock]
    return results, screening_results


def render_summary() -> None:
    st.subheader("4. Ringkasan & Unduh Laporan")
    selected = st.session_state.selected
    if not selected:
        st.info("Pilih saham di langkah Screening.")
        if st.button("← Kembali"):
            goto(1)
        return

    rows = []
    for stock in selected:
        info = st.session_state.meta.get(stock) or {}
        data = info.get("data") or {}
        proj = st.session_state.proj_results.get(stock) or {}
        summary = proj.get("summary") or {}
        val = st.session_state.val_results.get(stock) or {}
        scenarios = val.get("scenarios")
        target_1y = None
        if isinstance(scenarios, pd.DataFrame) and not scenarios.empty:
            netral = scenarios[scenarios["Skenario"] == "Estimasi Netral"]
            if not netral.empty:
                target_1y = netral.iloc[0]["Batas Atas"]
        dividends = proj.get("dividends")
        cumulative = None
        if isinstance(dividends, pd.DataFrame) and not dividends.empty:
            cumulative = dividends["Kumulatif Netral"].iloc[-1]
        rows.append({
            "Saham": stock,
            "Harga": fmt_money(info.get("price"), data.get("currency", "IDR")),
            "Target 1 th (netral)": fmt_money(target_1y, data.get("currency", "IDR")),
            "Proyeksi 5 th (netral)": fmt_money(summary.get("future_mid"), data.get("currency", "IDR")),
            "Rentang 5 th": (
                f"{fmt_money(summary.get('future_low'), data.get('currency', 'IDR'))} – "
                f"{fmt_money(summary.get('future_high'), data.get('currency', 'IDR'))}"
                if summary else "N/A"
            ),
            "CAGR": fmt_percent(summary.get("cagr_mid")) if summary else "N/A",
            "Dividen kumulatif": fmt_money(cumulative, data.get("currency", "IDR")) if cumulative is not None else "N/A",
        })
    show_df(pd.DataFrame(rows), hide_index=True)

    col_pdf, col_html = st.columns(2)
    with col_pdf:
        if st.button("📄 Buat Laporan PDF", type="primary", use_container_width=True):
            results, screening_results = report_data(selected)
            with st.spinner("Menyusun PDF..."):
                try:
                    st.session_state.pdf_bytes = generate_pdf(
                        results, screening_results=screening_results
                    )
                except Exception as exc:  # noqa: BLE001
                    st.session_state.pdf_bytes = None
                    st.error(f"Gagal membuat PDF: {exc}")
    with col_html:
        if st.button("🌐 Buat Laporan HTML", type="primary", use_container_width=True):
            results, screening_results = report_data(selected)
            with st.spinner("Menyusun HTML..."):
                try:
                    st.session_state.html_report = generate_html(
                        results, screening_results=screening_results
                    )
                except Exception as exc:  # noqa: BLE001
                    st.session_state.html_report = None
                    st.error(f"Gagal membuat HTML: {exc}")

    if st.session_state.get("pdf_bytes"):
        st.download_button(
            "⬇️ Unduh Laporan PDF",
            data=st.session_state.pdf_bytes,
            file_name=f"FANDI_{dt.datetime.now():%Y%m%d}.pdf",
            mime="application/pdf",
            type="primary",
        )

    if st.session_state.get("html_report"):
        st.download_button(
            "⬇️ Unduh Laporan HTML",
            data=st.session_state.html_report.encode("utf-8"),
            file_name=f"FANDI_{dt.datetime.now():%Y%m%d}.html",
            mime="text/html",
            type="primary",
        )

    if st.button("← Kembali ke Proyeksi"):
        goto(3)


# --------------------------------------------------------------------------- #
# Router
# --------------------------------------------------------------------------- #

step = st.session_state.step
render_sidebar()
step_bar(step)

if step == 1:
    render_screening()
elif step == 2:
    render_valuation()
elif step == 3:
    render_projection()
elif step == 4:
    render_summary()
else:
    st.session_state.step = 1
    st.rerun()

st.caption(
    "FANDI menggunakan data Yahoo Finance dan asumsi proyeksi. "
    "Semua angka adalah skenario, bukan rekomendasi investasi. "
    "Verifikasi selalu ke laporan keuangan emiten/IDX."
)
