"""Custom CSS design system and styling helpers for MedWaste Miner dashboard.

Enforces dark-mode theme, Inter typography, glassmorphism card surfaces,
and consistent waste-bin colour tokens.
"""

from __future__ import annotations

import streamlit as st
import plotly.graph_objects as go


# Standard Waste Bin Colour Tokens (BMWM 2016 Prescribed Categories)
BIN_COLORS = {
    "Yellow": "#FACC15",
    "Red": "#EF4444",
    "White": "#E5E7EB",
    "Blue": "#3B82F6",
    "General": "#10B981",
}

# Accent Palette
ACCENTS = {
    "teal": "#2DD4BF",
    "violet": "#8B5CF6",
    "amber": "#F59E0B",
    "rose": "#F43F5E",
    "cyan": "#06B6D4",
    "muted": "#9CA3AF",
    "card_bg": "rgba(17, 24, 39, 0.7)",
    "card_border": "rgba(255, 255, 255, 0.08)",
}


def inject_css() -> None:
    """Injects custom CSS for dark theme, typography, cards, and component restyling."""
    css = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global Typography & Font Setup */
    html, body, [class*="css"], [class*="st-"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
        font-feature-settings: "tnum" 1, "cv02" 1, "cv03" 1, "cv04" 1 !important;
        color: #E5E7EB !important;
    }

    /* Background Gradient on App Container */
    .stApp {
        background: radial-gradient(circle at 15% 15%, #0F172A 0%, #0B0F1A 100%) !important;
    }

    [data-testid="stAppViewContainer"] {
        background: linear-gradient(145deg, #0B0F1A 0%, #0F172A 100%) !important;
    }

    /* Hide Streamlit Chrome Elements */
    #MainMenu,
    header,
    footer,
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="stHeader"],
    .viewerBadge_container__1QSob,
    .styles_viewerBadge__1yB5_,
    #manage-app-button {
        display: none !important;
        visibility: hidden !important;
        height: 0px !important;
        width: 0px !important;
        margin: 0px !important;
        padding: 0px !important;
    }

    /* Main Container Spacing */
    [data-testid="stMainBlockContainer"] {
        max-width: 1400px !important;
        padding: 1.75rem 2.5rem 3rem 2.5rem !important;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background: #080C15 !important;
        border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.5rem !important;
        padding-left: 1.25rem !important;
        padding-right: 1.25rem !important;
    }

    /* Hide Navigation and Select View Labels */
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"],
    [data-testid="stSidebar"] [data-testid="stRadio"] > [data-testid="stWidgetLabel"],
    [data-testid="stSidebar"] [data-testid="stRadio"] > label[data-testid="stWidgetLabel"],
    [data-testid="stSidebar"] h1 {
        display: none !important;
        height: 0px !important;
        margin: 0px !important;
        padding: 0px !important;
    }

    /* Sidebar Radio Navigation List Restyling */
    [data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 6px !important;
        display: flex !important;
        flex-direction: column !important;
    }

    [data-testid="stSidebar"] div[role="radiogroup"] > label[data-baseweb="radio"] {
        display: flex !important;
        align-items: center !important;
        padding: 0.65rem 0.95rem !important;
        border-radius: 8px !important;
        background: transparent !important;
        border-left: 3px solid transparent !important;
        cursor: pointer !important;
        margin: 0 !important;
        transition: all 0.18s cubic-bezier(0.16, 1, 0.3, 1) !important;
    }

    /* Hide standard circular radio input icon */
    [data-testid="stSidebar"] div[role="radiogroup"] > label[data-baseweb="radio"] > div:first-child {
        display: none !important;
    }

    /* Force Radio text container to be visible */
    [data-testid="stSidebar"] div[role="radiogroup"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] div[role="radiogroup"] label[data-baseweb="radio"] div {
        display: block !important;
        visibility: visible !important;
    }

    /* Radio text styling */
    [data-testid="stSidebar"] div[role="radiogroup"] label[data-baseweb="radio"] p {
        display: block !important;
        visibility: visible !important;
        color: #9CA3AF !important;
        font-size: 0.88rem !important;
        font-weight: 500 !important;
        margin: 0 !important;
        line-height: 1.2 !important;
        transition: color 0.18s ease !important;
    }

    /* Hover state */
    [data-testid="stSidebar"] div[role="radiogroup"] > label[data-baseweb="radio"]:hover {
        background: rgba(255, 255, 255, 0.04) !important;
        transform: translateX(2px) !important;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] > label[data-baseweb="radio"]:hover p {
        color: #F3F4F6 !important;
    }

    /* Active Nav Item */
    [data-testid="stSidebar"] div[role="radiogroup"] > label[data-baseweb="radio"]:has(input:checked) {
        background: rgba(45, 212, 191, 0.09) !important;
        border-left: 3px solid #2DD4BF !important;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] > label[data-baseweb="radio"]:has(input:checked) p {
        color: #2DD4BF !important;
        font-weight: 600 !important;
    }

    /* Page Header Typography */
    .page-title {
        background: linear-gradient(135deg, #2DD4BF 0%, #A78BFA 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        margin-bottom: 0.25rem;
        line-height: 1.2;
    }

    .page-subtitle {
        color: #9CA3AF;
        font-size: 0.95rem;
        font-weight: 400;
        margin-bottom: 1.5rem;
    }

    /* Subtle Section Dividers */
    .subtle-divider {
        border: none;
        border-top: 1px solid rgba(255, 255, 255, 0.07);
        margin: 1.5rem 0;
    }

    /* Card Surfaces */
    .dashboard-card {
        background: rgba(17, 24, 39, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1.25rem 1.5rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
        backdrop-filter: blur(12px);
        transition: transform 0.2s cubic-bezier(0.16, 1, 0.3, 1), border-color 0.2s ease, box-shadow 0.2s ease;
        position: relative;
        overflow: hidden;
    }

    .dashboard-card:hover {
        transform: translateY(-2px);
        border-color: rgba(45, 212, 191, 0.35);
        box-shadow: 0 8px 30px rgba(45, 212, 191, 0.09);
    }

    /* KPI Cards with Top Accent Line */
    .kpi-card {
        background: rgba(17, 24, 39, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1.25rem 1.35rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
        backdrop-filter: blur(12px);
        position: relative;
        overflow: hidden;
        transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1);
        height: 100%;
    }

    .kpi-card:hover {
        transform: translateY(-2px);
        border-color: rgba(45, 212, 191, 0.35);
        box-shadow: 0 8px 30px rgba(45, 212, 191, 0.09);
    }

    .kpi-accent-bar {
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
    }

    .accent-teal { background: #2DD4BF; }
    .accent-violet { background: #8B5CF6; }
    .accent-amber { background: #F59E0B; }
    .accent-rose { background: #F43F5E; }

    .kpi-label {
        font-size: 0.72rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #9CA3AF;
        font-weight: 600;
        margin-bottom: 0.4rem;
    }

    .kpi-value {
        font-size: 2.1rem;
        font-weight: 700;
        color: #F9FAFB;
        line-height: 1.1;
        margin-bottom: 0.4rem;
        letter-spacing: -0.02em;
        font-feature-settings: "tnum" 1;
    }

    .kpi-caption {
        font-size: 0.8rem;
        color: #9CA3AF;
        line-height: 1.3;
        font-weight: 400;
    }

    /* Simulation Notice Card on Overview */
    .overview-notice {
        background: rgba(15, 23, 42, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-left: 3px solid #2DD4BF;
        border-radius: 10px;
        padding: 0.9rem 1.2rem;
        margin-top: 2rem;
        font-size: 0.82rem;
        color: #9CA3AF;
        line-height: 1.5;
    }

    /* Bin Chips */
    .bin-chip {
        display: inline-flex;
        align-items: center;
        padding: 3px 9px;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 600;
        margin: 2px 3px 2px 0px;
        color: #0B0F1A;
        letter-spacing: 0.02em;
    }

    .bin-chip-omitted {
        display: inline-flex;
        align-items: center;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 500;
        margin: 2px 3px 2px 0px;
        background: rgba(255, 255, 255, 0.05);
        color: #6B7280;
        border: 1px dashed rgba(255, 255, 255, 0.15);
        text-decoration: line-through;
    }

    /* Inputs, Buttons and Interactive Controls */
    .stButton > button {
        background: #111827 !important;
        border: 1px solid rgba(45, 212, 191, 0.3) !important;
        color: #E5E7EB !important;
        border-radius: 8px !important;
        font-weight: 500 !important;
        padding: 0.5rem 1.25rem !important;
        transition: all 0.18s ease !important;
    }

    .stButton > button:hover {
        background: rgba(45, 212, 191, 0.12) !important;
        border-color: #2DD4BF !important;
        color: #2DD4BF !important;
        transform: translateY(-1px) !important;
    }

    .stDownloadButton > button {
        background: #2DD4BF !important;
        color: #0B0F1A !important;
        font-weight: 600 !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.5rem 1.25rem !important;
        transition: all 0.18s ease !important;
    }

    .stDownloadButton > button:hover {
        background: #14B8A6 !important;
        color: #042F2E !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 4px 15px rgba(45, 212, 191, 0.3) !important;
    }

    /* Selectbox & Inputs */
    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div {
        background: #111827 !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 8px !important;
        color: #E5E7EB !important;
    }

    /* Sliders */
    [data-testid="stSlider"] > div > div > div > div {
        background-color: #2DD4BF !important;
    }

    /* Smooth Fade-in on load */
    [data-testid="stVerticalBlock"] {
        animation: fadeIn 0.2s cubic-bezier(0.16, 1, 0.3, 1);
    }

    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(4px); }
        to { opacity: 1; transform: translateY(0); }
    }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def style_fig(fig: go.Figure, height: int | None = None) -> go.Figure:
    """Applies unified dark-mode styling, transparent background, and Inter font to Plotly figures."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Inter, -apple-system, BlinkMacSystemFont, sans-serif",
            color="#E5E7EB",
            size=11,
        ),
        margin=dict(l=15, r=15, t=35, b=25),
        hoverlabel=dict(
            bgcolor="#111827",
            bordercolor="rgba(45, 212, 191, 0.5)",
            font=dict(family="Inter, sans-serif", color="#F3F4F6", size=12),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#9CA3AF", size=10),
        ),
    )

    if height:
        fig.update_layout(height=height)

    # Clean axes gridlines
    fig.update_xaxes(
        gridcolor="rgba(255, 255, 255, 0.06)",
        zerolinecolor="rgba(255, 255, 255, 0.08)",
        tickfont=dict(color="#9CA3AF"),
        title_font=dict(color="#D1D5DB"),
    )
    fig.update_yaxes(
        gridcolor="rgba(255, 255, 255, 0.06)",
        zerolinecolor="rgba(255, 255, 255, 0.08)",
        tickfont=dict(color="#9CA3AF"),
        title_font=dict(color="#D1D5DB"),
    )

    return fig
