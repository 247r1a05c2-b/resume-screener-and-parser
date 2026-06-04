"""
utils.py — Utility helpers: PDF report generation, chart builders, formatting.
"""

import io
import logging
from datetime import datetime
from typing import Optional

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable,
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Color palette
# ---------------------------------------------------------------------------
BRAND_COLOR = "#4F46E5"       # Indigo primary
BRAND_LIGHT = "#EEF2FF"
SUCCESS_COLOR = "#10B981"
WARNING_COLOR = "#F59E0B"
DANGER_COLOR = "#EF4444"
TEXT_DARK = "#1E1B4B"
TEXT_MID = "#6366F1"


# ---------------------------------------------------------------------------
# ATS score helpers
# ---------------------------------------------------------------------------
def score_label(score: float) -> str:
    if score >= 80:
        return "Excellent"
    elif score >= 60:
        return "Good"
    elif score >= 40:
        return "Fair"
    else:
        return "Needs Improvement"


def score_color(score: float) -> str:
    if score >= 80:
        return SUCCESS_COLOR
    elif score >= 60:
        return BRAND_COLOR
    elif score >= 40:
        return WARNING_COLOR
    else:
        return DANGER_COLOR


# ---------------------------------------------------------------------------
# Plotly chart builders
# ---------------------------------------------------------------------------
def gauge_chart(score: float, title: str = "ATS Score") -> go.Figure:
    """Animated gauge chart for ATS score (0-100)."""
    color = score_color(score)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=score,
            title={"text": title, "font": {"size": 20, "color": TEXT_DARK}},
            delta={"reference": 60, "valueformat": ".1f"},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#888"},
                "bar": {"color": color},
                "bgcolor": "white",
                "steps": [
                    {"range": [0, 40], "color": "#FEE2E2"},
                    {"range": [40, 60], "color": "#FEF9C3"},
                    {"range": [60, 80], "color": "#D1FAE5"},
                    {"range": [80, 100], "color": "#A7F3D0"},
                ],
                "threshold": {
                    "line": {"color": DANGER_COLOR, "width": 3},
                    "thickness": 0.8,
                    "value": 60,
                },
            },
            number={"font": {"size": 48, "color": color}, "suffix": "/100"},
        )
    )
    fig.update_layout(
        height=300,
        margin=dict(l=20, r=20, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def skill_match_bar(matched: list[str], missing: list[str]) -> go.Figure:
    """Horizontal bar chart showing matched vs missing skills."""
    m_count = len(matched)
    x_count = len(missing)
    total = m_count + x_count or 1

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=["Skills"],
            x=[m_count / total * 100],
            name=f"Matched ({m_count})",
            orientation="h",
            marker_color=SUCCESS_COLOR,
            text=f"{m_count} matched",
            textposition="inside",
        )
    )
    fig.add_trace(
        go.Bar(
            y=["Skills"],
            x=[x_count / total * 100],
            name=f"Missing ({x_count})",
            orientation="h",
            marker_color=DANGER_COLOR,
            text=f"{x_count} missing",
            textposition="inside",
        )
    )
    fig.update_layout(
        barmode="stack",
        height=130,
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            showticklabels=True,
            ticksuffix="%",
            range=[0, 100],
            showgrid=False,
        ),
        yaxis=dict(showticklabels=False),
    )
    return fig


def keyword_frequency_chart(kw_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of JD keyword frequency, colored by resume presence."""
    if kw_df.empty:
        return go.Figure()

    kw_df = kw_df.sort_values("jd_count", ascending=True)
    colors_list = [
        SUCCESS_COLOR if row["in_resume"] else DANGER_COLOR
        for _, row in kw_df.iterrows()
    ]

    fig = go.Figure(
        go.Bar(
            y=kw_df["keyword"],
            x=kw_df["jd_count"],
            orientation="h",
            marker_color=colors_list,
            text=[
                "✓ in resume" if r else "✗ missing"
                for r in kw_df["in_resume"]
            ],
            textposition="outside",
            textfont=dict(size=10),
        )
    )
    fig.update_layout(
        title="Top JD Keywords in Your Resume",
        height=max(300, len(kw_df) * 28),
        margin=dict(l=0, r=80, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title="Occurrences in JD", showgrid=True, gridcolor="#E5E7EB"),
        yaxis=dict(showgrid=False),
    )
    return fig


def radar_chart(scores: dict[str, float]) -> go.Figure:
    """Spider/radar chart for multi-dimension score breakdown."""
    categories = list(scores.keys())
    values = list(scores.values())
    values_closed = values + [values[0]]
    cats_closed = categories + [categories[0]]

    fig = go.Figure(
        go.Scatterpolar(
            r=values_closed,
            theta=cats_closed,
            fill="toself",
            fillcolor=f"rgba(79, 70, 229, 0.25)",
            line=dict(color=BRAND_COLOR, width=2),
            marker=dict(size=6, color=BRAND_COLOR),
        )
    )
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100]),
        ),
        height=350,
        margin=dict(l=40, r=40, t=30, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    return fig


def ranking_bar(ranking: list[dict]) -> go.Figure:
    """Bar chart ranking multiple candidates by ATS score."""
    names = [r.get("name") or r.get("filename", f"Candidate {r['rank']}") for r in ranking]
    scores = [r["ats_score"] for r in ranking]
    bar_colors = [score_color(s) for s in scores]

    fig = go.Figure(
        go.Bar(
            x=names,
            y=scores,
            marker_color=bar_colors,
            text=[f"{s}" for s in scores],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Candidate Ranking by ATS Score",
        yaxis=dict(range=[0, 110], title="ATS Score"),
        height=380,
        margin=dict(l=0, r=0, t=50, b=60),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False),
        yaxis_showgrid=True,
    )
    return fig


# ---------------------------------------------------------------------------
# PDF report generator
# ---------------------------------------------------------------------------
def generate_pdf_report(parsed: dict, ats: dict, filename: str = "report.pdf") -> bytes:
    """
    Generate a professional PDF report summarising parse results and ATS scores.
    Returns the PDF as raw bytes.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )

    styles = getSampleStyleSheet()
    elements = []

    # ---- Custom styles ----
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=22,
        textColor=colors.HexColor(BRAND_COLOR),
        spaceAfter=6,
        alignment=TA_CENTER,
    )
    h2_style = ParagraphStyle(
        "H2",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor(TEXT_DARK),
        spaceBefore=14,
        spaceAfter=4,
        borderPad=4,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=10,
        spaceAfter=4,
        leading=14,
    )
    score_style = ParagraphStyle(
        "Score",
        parent=styles["Normal"],
        fontSize=32,
        textColor=colors.HexColor(score_color(ats.get("ats_score", 0))),
        alignment=TA_CENTER,
        spaceAfter=4,
    )

    def hr():
        return HRFlowable(width="100%", thickness=1, color=colors.HexColor("#E5E7EB"))

    # ---- Header ----
    elements.append(Paragraph("AI Resume ATS Report", title_style))
    elements.append(Paragraph(
        f"Generated: {datetime.now().strftime('%B %d, %Y %H:%M')} | File: {parsed.get('filename', '')}",
        ParagraphStyle("sub", parent=styles["Normal"], fontSize=9,
                       textColor=colors.grey, alignment=TA_CENTER)
    ))
    elements.append(Spacer(1, 0.3 * cm))
    elements.append(hr())
    elements.append(Spacer(1, 0.3 * cm))

    # ---- ATS Score ----
    elements.append(Paragraph("ATS Score", h2_style))
    elements.append(Paragraph(f"{ats.get('ats_score', 0)}/100", score_style))
    elements.append(Paragraph(
        f"Rating: <b>{score_label(ats.get('ats_score', 0))}</b>",
        ParagraphStyle("rating", parent=styles["Normal"], fontSize=12, alignment=TA_CENTER)
    ))
    elements.append(Spacer(1, 0.4 * cm))

    # Score breakdown table
    breakdown = [
        ["Metric", "Score"],
        ["Skill Match", f"{ats.get('skill_match_pct', 0):.1f}%"],
        ["Keyword Density", f"{ats.get('keyword_score', 0):.1f}%"],
        ["Section Completeness", f"{ats.get('section_score', 0):.1f}%"],
        ["Contact Info", f"{ats.get('contact_score', 0):.1f}%"],
    ]
    t = Table(breakdown, colWidths=[10 * cm, 5 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(BRAND_COLOR)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor(BRAND_LIGHT), colors.white]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E5E7EB")),
        ("ALIGN", (1, 0), (1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(t)
    elements.append(Spacer(1, 0.5 * cm))
    elements.append(hr())

    # ---- Candidate Info ----
    elements.append(Paragraph("Candidate Information", h2_style))
    info_rows = [
        ("Name", parsed.get("name", "N/A")),
        ("Email", parsed.get("email", "N/A")),
        ("Phone", parsed.get("phone", "N/A")),
        ("LinkedIn", parsed.get("linkedin", "N/A")),
        ("GitHub", parsed.get("github", "N/A")),
    ]
    for label, value in info_rows:
        elements.append(Paragraph(f"<b>{label}:</b> {value or 'Not found'}", body_style))

    elements.append(Spacer(1, 0.3 * cm))
    elements.append(hr())

    # ---- Skills ----
    elements.append(Paragraph("Matched Skills", h2_style))
    matched = ats.get("matched_skills", [])
    if matched:
        elements.append(Paragraph(", ".join(matched), body_style))
    else:
        elements.append(Paragraph("No skills matched from job description.", body_style))

    elements.append(Paragraph("Missing Skills", h2_style))
    missing = ats.get("missing_skills", [])
    if missing:
        elements.append(Paragraph(", ".join(missing), body_style))
    else:
        elements.append(Paragraph("All required skills matched!", body_style))

    elements.append(Spacer(1, 0.3 * cm))
    elements.append(hr())

    # ---- Resume Sections ----
    for section_key, section_title in [
        ("education", "Education"),
        ("experience", "Experience"),
        ("certifications", "Certifications"),
    ]:
        content = parsed.get(section_key, "").strip()
        if content:
            elements.append(Paragraph(section_title, h2_style))
            # Truncate very long sections
            truncated = content[:1200] + ("..." if len(content) > 1200 else "")
            elements.append(Paragraph(truncated.replace("\n", "<br/>"), body_style))
            elements.append(Spacer(1, 0.2 * cm))

    elements.append(Spacer(1, 0.3 * cm))
    elements.append(hr())

    # ---- Footer ----
    elements.append(Spacer(1, 0.3 * cm))
    elements.append(Paragraph(
        "Generated by AI Resume Parser & ATS Screener",
        ParagraphStyle("footer", parent=styles["Normal"],
                       fontSize=8, textColor=colors.grey, alignment=TA_CENTER)
    ))

    doc.build(elements)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def format_skills_chips(skills: list[str], color: str = BRAND_COLOR) -> str:
    """Return an HTML string of pill-shaped skill badges."""
    chips = "".join(
        f'<span style="background:{color};color:white;padding:2px 10px;'
        f'border-radius:999px;margin:3px 3px;display:inline-block;font-size:13px;">'
        f'{skill}</span>'
        for skill in skills
    )
    return f'<div style="line-height:2;">{chips}</div>'
