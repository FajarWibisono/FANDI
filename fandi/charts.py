"""Visual Plotly untuk FANDI."""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go


NAVY = "#1a5276"
BLUE = "#2980b9"
GREEN = "#1e8449"
ORANGE = "#d68910"
RED = "#c0392b"
GRAY = "#7f8c8d"


def _short(value: Optional[float]) -> str:
    if value is None or not np.isfinite(value):
        return "N/A"
    return f"Rp {value:,.0f}"


def score_chart(labels: Sequence[str], scores: Sequence[float]) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=list(scores),
        y=list(labels),
        orientation="h",
        marker_color=BLUE,
        text=[f"{s:.1f}" for s in scores],
        textposition="outside",
        hovertemplate="%{y}: skor %{x:.2f}<extra></extra>",
    ))
    fig.update_layout(
        title="Skor Fundamental",
        xaxis_title="Skor",
        yaxis_title="",
        height=max(260, 44 * len(labels)),
        margin=dict(l=10, r=30, t=50, b=10),
        plot_bgcolor="#f8f9fb",
        paper_bgcolor="white",
    )
    fig.update_yaxes(autorange="reversed")
    return fig


def range_chart(scenarios: pd.DataFrame, current_price: Optional[float]) -> Optional[go.Figure]:
    if scenarios is None or scenarios.empty:
        return None
    valid = scenarios[scenarios["Batas Atas"].notna() & scenarios["Batas Bawah"].notna()]
    if valid.empty:
        return None

    labels = valid["Skenario"].tolist()
    highs = valid["Batas Atas"].tolist()
    lows = valid["Batas Bawah"].tolist()

    fig = go.Figure()
    colors = [BLUE, GREEN, ORANGE, "#8e44ad", "#16a085"]
    for index, (label, high, low) in enumerate(zip(labels, highs, lows)):
        fig.add_trace(go.Bar(
            name=label,
            x=[label],
            y=[high - low],
            base=[low],
            marker_color=colors[index % len(colors)],
            opacity=0.8,
            text=[f"{_short(low)} - {_short(high)}"],
            textposition="outside" if high == low else "inside",
            hovertemplate=(
                f"<b>{label}</b><br>Batas Atas: {_short(high)}"
                f"<br>Batas Bawah: {_short(low)}<extra></extra>"
            ),
        ))

    if current_price:
        fig.add_hline(
            y=current_price,
            line_dash="dash",
            line_color="black",
            annotation_text=f"Harga saat ini: {_short(current_price)}",
            annotation_position="top right",
        )

    fig.update_layout(
        title="Rentang Harga Tahun Depan",
        yaxis_title="Harga",
        xaxis_title="",
        showlegend=False,
        height=420,
        plot_bgcolor="#f8f9fb",
        paper_bgcolor="white",
        margin=dict(l=10, r=10, t=50, b=40),
    )
    return fig


def projection_chart(frame: pd.DataFrame, current_price: Optional[float]) -> Optional[go.Figure]:
    if frame is None or frame.empty:
        return None
    years = frame["Tahun"].tolist()
    low = frame["Harga Rendah"].tolist()
    mid = frame["Harga Netral"].tolist()
    high = frame["Harga Tinggi"].tolist()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=years, y=high, mode="lines", line=dict(width=0),
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=years, y=low, mode="lines", line=dict(width=0),
        fill="tonexty", fillcolor="rgba(41,128,185,0.18)",
        name="Rentang", hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=years, y=mid, mode="lines+markers", name="Netral",
        line=dict(color=BLUE, width=3), marker=dict(size=7),
        hovertemplate="%{x}: " + "%{y:,.0f}<extra>Netral</extra>",
    ))
    if current_price:
        fig.add_hline(
            y=current_price, line_dash="dash", line_color="black",
            annotation_text=f"Harga saat ini: {_short(current_price)}",
            annotation_position="bottom right",
        )
    fig.update_layout(
        title="Proyeksi Harga 5 Tahun",
        xaxis_title="Tahun",
        yaxis_title="Harga",
        height=420,
        plot_bgcolor="#f8f9fb",
        paper_bgcolor="white",
        margin=dict(l=10, r=10, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def dividend_chart(frame: pd.DataFrame) -> Optional[go.Figure]:
    if frame is None or frame.empty:
        return None
    years = frame["Tahun"].tolist()
    low = frame["DPS Rendah"].tolist()
    mid = frame["DPS Netral"].tolist()
    high = frame["DPS Tinggi"].tolist()
    cumulative = frame["Kumulatif Netral"].tolist()

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=years, y=mid, name="DPS Netral",
        marker_color=GREEN, opacity=0.85,
        error_y=dict(
            type="data",
            symmetric=False,
            array=[max(0, h - m) for h, m in zip(high, mid)],
            arrayminus=[max(0, m - l) for m, l in zip(mid, low)],
            color=GRAY,
        ),
        hovertemplate="%{x}: DPS %{y:,.2f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=years, y=cumulative, name="Kumulatif",
        mode="lines+markers", yaxis="y2",
        line=dict(color=ORANGE, width=2),
        hovertemplate="%{x}: kumulatif %{y:,.2f}<extra></extra>",
    ))
    fig.update_layout(
        title="Estimasi Dividen 5 Tahun",
        xaxis_title="Tahun",
        yaxis=dict(title="DPS"),
        yaxis2=dict(title="Kumulatif", overlaying="y", side="right", showgrid=False),
        height=400,
        plot_bgcolor="#f8f9fb",
        paper_bgcolor="white",
        margin=dict(l=10, r=10, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig
