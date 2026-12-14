"""Reusable Plotly charts and styled EdTech UI components for SmartStudy AI."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import COLORS, SUBJECT_COLORS

PLOTLY_LAYOUT_BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(248,250,252,0.7)",
    font=dict(family="Inter, Segoe UI, sans-serif", color=COLORS["text_dark"], size=13),
    margin=dict(l=20, r=20, t=42, b=20),
    hoverlabel=dict(bgcolor=COLORS["white"], font_size=13, font_color=COLORS["text_dark"]),
)


def inject_custom_css() -> None:
    """Apply clean light theme styling with blue, purple, and white EdTech accents."""
    st.markdown(
        f"""
        <style>
        /* Global app surface */
        .stApp {{
            background: linear-gradient(180deg, #F8FAFC 0%, #F1F5FF 100%);
            color: {COLORS['text_dark']};
        }}
        /* Sidebar styling */
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #FFFFFF 0%, #F5F3FF 100%);
            border-right: 1px solid {COLORS['border']};
        }}
        /* Hero banner */
        .hero-card {{
            background: linear-gradient(135deg, #2563EB 0%, #7C3AED 100%);
            color: #FFFFFF;
            padding: 1.4rem 1.8rem;
            border-radius: 16px;
            box-shadow: 0 10px 25px rgba(37, 99, 235, 0.18);
            margin-bottom: 1.25rem;
        }}
        .hero-card h2 {{
            margin: 0 0 0.3rem 0;
            color: #FFFFFF;
            font-size: 1.55rem;
            font-weight: 700;
        }}
        .hero-card p {{
            margin: 0;
            color: rgba(255,255,255,0.92);
            font-size: 0.96rem;
        }}
        /* KPI metric cards */
        .kpi-card {{
            background: #FFFFFF;
            border: 1px solid {COLORS['border']};
            border-top: 4px solid #2563EB;
            border-radius: 14px;
            padding: 1rem 1.15rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
            height: 100%;
        }}
        .kpi-card.purple {{
            border-top-color: #7C3AED;
        }}
        .kpi-label {{
            font-size: 0.82rem;
            font-weight: 600;
            color: {COLORS['text_muted']};
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.35rem;
        }}
        .kpi-value {{
            font-size: 1.7rem;
            font-weight: 700;
            color: {COLORS['text_dark']};
            line-height: 1.2;
        }}
        .kpi-sub {{
            font-size: 0.84rem;
            color: {COLORS['text_muted']};
            margin-top: 0.3rem;
        }}
        /* Recommendation / Content cards */
        .info-card {{
            background: #FFFFFF;
            border: 1px solid {COLORS['border']};
            border-radius: 14px;
            padding: 1.15rem 1.3rem;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.9rem;
        }}
        .priority-card {{
            background: linear-gradient(135deg, #EFF6FF 0%, #F5F3FF 100%);
            border: 1px solid #C7D2FE;
            border-left: 6px solid #7C3AED;
            border-radius: 14px;
            padding: 1.25rem 1.4rem;
            margin-bottom: 1rem;
        }}
        /* Pill badges */
        .badge {{
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            margin-right: 0.35rem;
        }}
        .badge-blue {{ background: #DBEAFE; color: #1E40AF; }}
        .badge-purple {{ background: #EDE9FE; color: #5B21B6; }}
        .badge-green {{ background: #D1FAE5; color: #065F46; }}
        .badge-amber {{ background: #FEF3C7; color: #92400E; }}
        .badge-red {{ background: #FEE2E2; color: #991B1B; }}
        /* Primary buttons */
        .stButton > button[kind="primary"] {{
            background: linear-gradient(90deg, #2563EB 0%, #7C3AED 100%);
            border: none;
            color: white;
            border-radius: 10px;
            font-weight: 600;
        }}
        .stButton > button {{
            border-radius: 10px;
        }}
        /* Mobile responsive adjustments */
        @media (max-width: 768px) {{
            .hero-card h2 {{ font-size: 1.25rem; }}
            .kpi-value {{ font-size: 1.35rem; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str, accent: str = "blue") -> None:
    """Render a clean KPI card with optional purple or blue top accent."""
    cls = "kpi-card purple" if accent == "purple" else "kpi-card"
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def subject_performance_bar(subject_df: pd.DataFrame, target_score: float = 85.0) -> go.Figure:
    """Create an interactive bar chart of average scores by subject."""
    plot_df = subject_df.dropna(subset=["avg_score"]).sort_values("avg_score", ascending=True)
    if plot_df.empty:
        fig = go.Figure()
        fig.update_layout(**PLOTLY_LAYOUT_BASE, title="Subject Performance (No quizzes logged yet)")
        return fig

    bar_colors = []
    for tier in plot_df["strength_tier"]:
        if tier == "Strong":
            bar_colors.append("#2563EB")
        elif tier == "Moderate":
            bar_colors.append("#7C3AED")
        else:
            bar_colors.append("#EF4444")

    fig = go.Figure(
        data=[
            go.Bar(
                x=plot_df["avg_score"],
                y=plot_df["subject"],
                orientation="h",
                marker=dict(color=bar_colors, line=dict(width=0)),
                text=[f"{v:.1f}%" for v in plot_df["avg_score"]],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Average: %{x:.1f}%<extra></extra>",
            )
        ]
    )
    fig.add_vline(
        x=target_score,
        line_dash="dash",
        line_color="#7C3AED",
        annotation_text=f"Goal {target_score:.0f}%",
        annotation_position="top right",
    )
    fig.update_layout(
        **PLOTLY_LAYOUT_BASE,
        title="Subject-Wise Average Performance",
        xaxis=dict(range=[0, 108], title="Score (%)", gridcolor="#E2E8F0"),
        yaxis=dict(title=""),
        height=340,
    )
    return fig


def subject_radar_chart(subject_df: pd.DataFrame) -> go.Figure:
    """Create a radar chart showing subject balance across assessed subjects."""
    plot_df = subject_df.dropna(subset=["avg_score"])
    if len(plot_df) < 3:
        fig = go.Figure()
        fig.update_layout(**PLOTLY_LAYOUT_BASE, title="Mastery Radar (Requires 3+ assessed subjects)")
        return fig

    subjects = plot_df["subject"].tolist()
    scores = plot_df["avg_score"].tolist()
    subjects_closed = subjects + [subjects[0]]
    scores_closed = scores + [scores[0]]

    fig = go.Figure(
        data=[
            go.Scatterpolar(
                r=scores_closed,
                theta=subjects_closed,
                fill="toself",
                fillcolor="rgba(124, 58, 237, 0.18)",
                line=dict(color="#2563EB", width=2.5),
                marker=dict(size=7, color="#7C3AED"),
                name="Average Score",
            )
        ]
    )
    fig.update_layout(
        **PLOTLY_LAYOUT_BASE,
        title="Subject Mastery Balance",
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], gridcolor="#E2E8F0"),
            angularaxis=dict(gridcolor="#E2E8F0"),
            bgcolor="rgba(255,255,255,0.8)",
        ),
        showlegend=False,
        height=340,
    )
    return fig


def quiz_trend_chart(
    quiz_df: pd.DataFrame,
    window_days: Optional[int] = None,
    subject_filter: str = "All Subjects",
) -> go.Figure:
    """Plot interactive quiz score trajectory over time (weekly, monthly, or all-time)."""
    if quiz_df.empty:
        fig = go.Figure()
        fig.update_layout(**PLOTLY_LAYOUT_BASE, title="Quiz Score Trend (No records yet)")
        return fig

    df = quiz_df.copy()
    if window_days is not None:
        cutoff = date.today() - timedelta(days=window_days)
        df = df[df["date_dt"].dt.date >= cutoff]
    if subject_filter != "All Subjects":
        df = df[df["subject"] == subject_filter]

    if df.empty:
        fig = go.Figure()
        fig.update_layout(**PLOTLY_LAYOUT_BASE, title="No quizzes found for selected period/subject")
        return fig

    fig = px.line(
        df,
        x="date_dt",
        y="percentage",
        color="subject",
        markers=True,
        color_discrete_map=SUBJECT_COLORS,
        hover_data=["topic", "score", "max_score", "source"],
        labels={"date_dt": "Date", "percentage": "Score (%)", "subject": "Subject"},
    )
    fig.update_traces(line=dict(width=2.5), marker=dict(size=8))
    fig.update_layout(
        **PLOTLY_LAYOUT_BASE,
        title="Quiz Performance Trend Over Time",
        yaxis=dict(range=[0, 105], gridcolor="#E2E8F0"),
        xaxis=dict(gridcolor="#E2E8F0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=360,
    )
    return fig


def topic_weakness_chart(topic_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of assessed topics ordered from weakest to strongest."""
    assessed = topic_df.dropna(subset=["avg_score"]).sort_values("avg_score", ascending=True).head(12)
    if assessed.empty:
        fig = go.Figure()
        fig.update_layout(**PLOTLY_LAYOUT_BASE, title="Topic Mastery Breakdown")
        return fig

    colors = ["#EF4444" if s < 65 else ("#F59E0B" if s < 80 else "#10B981") for s in assessed["avg_score"]]
    labels = [f"{r['topic']} ({r['subject'][:4]})" for _, r in assessed.iterrows()]

    fig = go.Figure(
        data=[
            go.Bar(
                x=assessed["avg_score"],
                y=labels,
                orientation="h",
                marker_color=colors,
                text=[f"{v:.0f}%" for v in assessed["avg_score"]],
                textposition="outside",
            )
        ]
    )
    fig.add_vline(x=70, line_dash="dot", line_color="#475569", annotation_text="Revision Cutoff 70%")
    fig.update_layout(
        **PLOTLY_LAYOUT_BASE,
        title="Topics Requiring Attention vs. Mastered",
        xaxis=dict(range=[0, 108], title="Topic Average (%)", gridcolor="#E2E8F0"),
        yaxis=dict(title=""),
        height=max(320, 32 * len(assessed) + 80),
    )
    return fig


def study_hours_chart(sessions_df: pd.DataFrame, days: int = 14) -> go.Figure:
    """Stacked bar chart of completed study hours per day across subjects."""
    cutoff = date.today() - timedelta(days=days - 1)
    if sessions_df.empty:
        fig = go.Figure()
        fig.update_layout(**PLOTLY_LAYOUT_BASE, title="Daily Study Hours (No sessions logged yet)")
        return fig

    done = sessions_df[sessions_df["completed"]].copy()
    done = done[done["date_dt"].dt.date >= cutoff]
    if done.empty:
        fig = go.Figure()
        fig.update_layout(**PLOTLY_LAYOUT_BASE, title=f"Study Hours (Last {days} Days)")
        return fig

    done["hours"] = done["duration_minutes"] / 60.0
    grouped = done.groupby(["date", "subject"], as_index=False)["hours"].sum()

    fig = px.bar(
        grouped,
        x="date",
        y="hours",
        color="subject",
        color_discrete_map=SUBJECT_COLORS,
        labels={"date": "Study Date", "hours": "Hours", "subject": "Subject"},
    )
    fig.update_layout(
        **PLOTLY_LAYOUT_BASE,
        barmode="stack",
        title=f"Completed Study Hours (Last {days} Days)",
        yaxis=dict(gridcolor="#E2E8F0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=340,
    )
    return fig


def previous_vs_recent_chart(quiz_df: pd.DataFrame) -> go.Figure:
    """Compare each subject's earlier quiz scores against its most recent scores."""
    if quiz_df.empty:
        fig = go.Figure()
        fig.update_layout(**PLOTLY_LAYOUT_BASE, title="Previous vs. Recent Scores")
        return fig

    rows = []
    for subj, grp in quiz_df.sort_values("date_dt").groupby("subject"):
        pcts = grp["percentage"].tolist()
        if len(pcts) == 1:
            prev_avg, rec_avg = pcts[0], pcts[0]
        else:
            split = len(pcts) // 2
            prev_avg = sum(pcts[:split]) / len(pcts[:split])
            rec_avg = sum(pcts[split:]) / len(pcts[split:])
        rows.append({"subject": subj, "Period": "Earlier Quizzes", "Score": round(prev_avg, 1)})
        rows.append({"subject": subj, "Period": "Recent Quizzes", "Score": round(rec_avg, 1)})

    comp_df = pd.DataFrame(rows)
    fig = px.bar(
        comp_df,
        x="subject",
        y="Score",
        color="Period",
        barmode="group",
        color_discrete_map={"Earlier Quizzes": "#93C5FD", "Recent Quizzes": "#7C3AED"},
        text="Score",
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(
        **PLOTLY_LAYOUT_BASE,
        title="Previous vs. Recent Quiz Performance by Subject",
        yaxis=dict(range=[0, 110], title="Average Score (%)", gridcolor="#E2E8F0"),
        xaxis=dict(title=""),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=350,
    )
    return fig
