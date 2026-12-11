import html
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# RAG and LLM modules are imported only when the user requests an analysis.
# This keeps the dashboard startup lighter and avoids initializing AI dependencies
# during a normal page load.


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="WebGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

DATA_PATH = PROJECT_ROOT / "data" / "parsed_logs.csv"
ML_PATH = PROJECT_ROOT / "ML" / "outputs" / "final_ml_predictions.csv"
INCIDENTS_PATH = PROJECT_ROOT / "data" / "sample_incidents.json"


# --------------------------------------------------
# LOAD DATA (PRESERVED)
# --------------------------------------------------

@st.cache_data
def load_logs():
    if not DATA_PATH.exists():
        return pd.DataFrame()

    data = pd.read_csv(DATA_PATH)
    data.columns = [str(c).strip().lower() for c in data.columns]

    if "timestamp" in data.columns:
        data["timestamp"] = pd.to_datetime(
            data["timestamp"],
            errors="coerce"
        )

    for col in ["status", "response_time"]:
        if col in data.columns:
            data[col] = pd.to_numeric(
                data[col],
                errors="coerce"
            )

    return data


@st.cache_data
def load_predictions():
    if not ML_PATH.exists():
        return pd.DataFrame()

    data = pd.read_csv(ML_PATH)
    data.columns = [str(c).strip().lower() for c in data.columns]

    if "timestamp" in data.columns:
        data["timestamp"] = pd.to_datetime(
            data["timestamp"],
            errors="coerce"
        )

    for col in ["predicted_anomaly", "is_anomaly", "anomaly_score"]:
        if col in data.columns:
            data[col] = pd.to_numeric(
                data[col],
                errors="coerce"
            )

    return data


@st.cache_data
def load_incidents():
    if not INCIDENTS_PATH.exists():
        return []

    with INCIDENTS_PATH.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        return data.get("incidents", [])

    return data if isinstance(data, list) else []


df = load_logs()
ml_df = load_predictions()


# --------------------------------------------------
# PREPARE LOG EVIDENCE BY MINUTE (PRESERVED)
# --------------------------------------------------

def unique_values(series, limit=10):
    if series is None:
        return []

    return (
        series.dropna()
        .astype(str)
        .drop_duplicates()
        .head(limit)
        .tolist()
    )


def build_minute_summary(logs):

    if logs.empty or "timestamp" not in logs.columns:
        return pd.DataFrame()

    required = {"status", "response_time"}

    if not required.issubset(logs.columns):
        return pd.DataFrame()

    working = logs.copy()

    working["_minute"] = (
        working["timestamp"].dt.floor("min")
    )

    working = working.dropna(subset=["_minute"])

    summaries = []

    for minute, group in working.groupby("_minute"):

        statuses = pd.to_numeric(
            group["status"],
            errors="coerce"
        )

        response_times = pd.to_numeric(
            group["response_time"],
            errors="coerce"
        )

        status_distribution = (
            statuses.dropna()
            .astype(int)
            .value_counts()
            .sort_index()
            .to_dict()
        )

        status_distribution = {
            str(key): int(value)
            for key, value in status_distribution.items()
        }

        summary = {
            "_minute": minute,

            "request_count": int(len(group)),

            "server_error_count": int(
                (statuses >= 500).sum()
            ),

            "avg_response_time": (
                float(response_times.mean())
                if response_times.notna().any()
                else None
            ),

            "max_response_time": (
                float(response_times.max())
                if response_times.notna().any()
                else None
            ),

            "status_distribution": status_distribution,

            "endpoints": unique_values(
                group["endpoint"]
                if "endpoint" in group.columns
                else None
            ),

            "methods": unique_values(
                group["method"]
                if "method" in group.columns
                else None
            ),

            "source_ips": unique_values(
                group["ip"]
                if "ip" in group.columns
                else None
            )
        }

        summaries.append(summary)

    return pd.DataFrame(summaries)


# --------------------------------------------------
# CONNECT ML PREDICTIONS WITH WEBSITE LOGS (PRESERVED)
# --------------------------------------------------

def build_combined_data(logs, predictions):

    if logs.empty or predictions.empty:
        return pd.DataFrame()

    required_columns = {
        "timestamp",
        "predicted_anomaly",
        "anomaly_type",
        "anomaly_score"
    }

    if not required_columns.issubset(predictions.columns):
        return pd.DataFrame()

    if "timestamp" not in logs.columns:
        return pd.DataFrame()

    log_summary = build_minute_summary(logs)

    if log_summary.empty:
        return pd.DataFrame()

    ml_data = predictions.copy()

    ml_data["_minute"] = (
        ml_data["timestamp"].dt.floor("min")
    )

    ml_data = ml_data.dropna(subset=["_minute"])

    combined = ml_data.merge(
        log_summary,
        on="_minute",
        how="left",
        indicator=True
    )

    combined["logs_matched"] = (
        combined["_merge"] == "both"
    )

    combined.drop(columns=["_merge"], inplace=True)

    return combined


combined_df = build_combined_data(df, ml_df)


# --------------------------------------------------
# UI ICON & COMPONENT HELPERS
# --------------------------------------------------

_SVG_PATHS = {
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
    "server": '<rect x="2" y="2" width="20" height="8" rx="2" ry="2"/><rect x="2" y="14" width="20" height="8" rx="2" ry="2"/><line x1="6" y1="6" x2="6.01" y2="6"/><line x1="6" y1="18" x2="6.01" y2="18"/>',
    "activity": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "alert-circle": '<circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
    "alert-triangle": '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
    "bug": '<path d="M8 2l1.88 1.88"/><path d="M14.12 3.88L16 2"/><path d="M9 7.13v-1a3.003 3.003 0 1 1 6 0v1"/><path d="M12 20c-3.3 0-6-2.7-6-6v-3a4 4 0 0 1 4-4h4a4 4 0 0 1 4 4v3c0 3.3-2.7 6-6 6"/><path d="M12 20v-9"/><path d="M6.53 9C4.6 8.8 3 7.1 3 5"/><path d="M6 13H2"/><path d="M3 21c0-2.1 1.7-3.9 3.8-4"/><path d="M20.97 5c0 2.1-1.6 3.8-3.5 4"/><path d="M22 13h-4"/><path d="M17.2 17c2.1.1 3.8 1.9 3.8 4"/>',
    "check-circle": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
    "file-text": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/>',
    "layers": '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "book-open": '<path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/>',
    "search": '<circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/>',
    "wrench": '<path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/>',
    "bar-chart": '<line x1="12" y1="20" x2="12" y2="10"/><line x1="18" y1="20" x2="18" y2="4"/><line x1="6" y1="20" x2="6" y2="16"/>',
    "info": '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/>'
}


def svg_icon(name, color="#C6A6FF", size=18):
    paths = _SVG_PATHS.get(name, _SVG_PATHS["shield"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" '
        f'stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        f'{paths}</svg>'
    )


def render_page_header(title, subtitle=None, icon_name="shield", icon_color="#A66BFF", badge_html=None):
    subtitle_html = (
        f'<p class="wg-page-subtitle">{html.escape(str(subtitle))}</p>'
        if subtitle
        else ""
    )
    right_html = f'<div class="wg-header-right">{badge_html}</div>' if badge_html else ""
    st.markdown(
        f'<div class="wg-page-header">'
        f'  <div class="wg-header-left">'
        f'    <div class="wg-header-icon" style="border-color: {icon_color}40; background: {icon_color}18;">'
        f'      {svg_icon(icon_name, color=icon_color, size=20)}'
        f'    </div>'
        f'    <div>'
        f'      <h1 class="wg-page-title">{html.escape(str(title))}</h1>'
        f'      {subtitle_html}'
        f'    </div>'
        f'  </div>'
        f'  {right_html}'
        f'</div>',
        unsafe_allow_html=True
    )


def render_kpi_card(label, value, icon_name="activity", accent_color="#A66BFF", value_color="#F5F1FF", show_wave=True):
    wave_svg = (
        f'<svg class="wg-card-wave" viewBox="0 0 120 36" preserveAspectRatio="none">'
        f'  <path d="M0 36 L0 26 Q 28 10, 58 22 T 120 8 L 120 36 Z" fill="{accent_color}" fill-opacity="0.14"/>'
        f'  <path d="M0 26 Q 28 10, 58 22 T 120 8" fill="none" stroke="{accent_color}" stroke-opacity="0.45" stroke-width="1.5"/>'
        f'</svg>'
        if show_wave
        else ""
    )
    st.markdown(
        f'<div class="wg-kpi-card">'
        f'  <div class="wg-kpi-inner">'
        f'    <div class="wg-kpi-icon-wrap" style="background: {accent_color}1A; border-color: {accent_color}44;">'
        f'      {svg_icon(icon_name, color=accent_color, size=18)}'
        f'    </div>'
        f'    <div class="wg-kpi-text">'
        f'      <div class="wg-kpi-label">{html.escape(str(label))}</div>'
        f'      <div class="wg-kpi-value" style="color:{value_color};">{html.escape(str(value))}</div>'
        f'    </div>'
        f'  </div>'
        f'  {wave_svg}'
        f'</div>',
        unsafe_allow_html=True
    )


def render_stat_card_compact(label, value, accent_color="#A66BFF", value_color="#F5F1FF"):
    wave_svg = (
        f'<svg class="wg-card-wave-wide" viewBox="0 0 180 42" preserveAspectRatio="none">'
        f'  <path d="M0 42 L0 30 Q 45 12, 95 26 T 180 10 L 180 42 Z" fill="{accent_color}" fill-opacity="0.18"/>'
        f'  <path d="M0 30 Q 45 12, 95 26 T 180 10" fill="none" stroke="{accent_color}" stroke-opacity="0.5" stroke-width="1.5"/>'
        f'</svg>'
    )
    st.markdown(
        f'<div class="wg-stat-compact">'
        f'  <div class="wg-kpi-label">{html.escape(str(label))}</div>'
        f'  <div class="wg-stat-compact-val" style="color:{value_color};">{html.escape(str(value))}</div>'
        f'  {wave_svg}'
        f'</div>',
        unsafe_allow_html=True
    )


def render_section_heading(title, subtitle=None, icon_name=None, icon_color="#C6A6FF"):
    icon_html = (
        f'<span class="wg-sec-icon">{svg_icon(icon_name, color=icon_color, size=16)}</span>'
        if icon_name
        else ""
    )
    sub_html = (
        f'<span class="wg-section-sub">{html.escape(str(subtitle))}</span>'
        if subtitle
        else ""
    )
    st.markdown(
        f'<div class="wg-section-head">'
        f'  <div class="wg-section-left">{icon_html}<h3 class="wg-section-title">{html.escape(str(title))}</h3></div>'
        f'  {sub_html}'
        f'</div>',
        unsafe_allow_html=True
    )


def style_status_dataframe(frame):
    """Apply restrained status color coding to log DataFrames."""
    if frame.empty or "status" not in frame.columns:
        return frame

    def _status_color(val):
        try:
            code = int(val)
        except (TypeError, ValueError):
            return ""
        if code >= 500:
            return "color: #E65AAE; font-weight: 600;"
        if code >= 400:
            return "color: #D9A05B; font-weight: 600;"
        if 200 <= code < 300:
            return "color: #4CAF82; font-weight: 600;"
        return "color: #A49BB8;"

    return frame.style.map(_status_color, subset=["status"])


# --------------------------------------------------
# DASHBOARD STYLING
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg-main: #090812;
    --bg-sidebar: #100D1B;
    --bg-card: #171326;
    --bg-surface: #201A30;
    --accent-primary: #A66BFF;
    --accent-secondary: #C6A6FF;
    --accent-pink: #E65AAE;
    --text-main: #F5F1FF;
    --text-secondary: #A49BB8;
    --border-subtle: #302642;
    --status-normal: #4CAF82;
    --status-warn: #D9A05B;
    --status-crit: #E65AAE;
}

/* Base App with subtle ambient purple glow */
html, body, .stApp {
    background-color: var(--bg-main);
    background-image:
        radial-gradient(circle at 85% 12%, rgba(166, 107, 255, 0.09) 0%, transparent 40%),
        radial-gradient(circle at 18% 88%, rgba(230, 90, 174, 0.05) 0%, transparent 42%);
    color: var(--text-main);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

[data-testid="stHeader"] {
    background-color: transparent !important;
    border-bottom: none !important;
    height: 2.5rem !important;
}

.block-container {
    padding-top: 3.5rem !important;
    padding-bottom: 3rem;
    max-width: 1380px;
}

h1, h2, h3, h4 {
    color: var(--text-main);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    letter-spacing: -0.015em;
}

hr {
    border-color: var(--border-subtle);
    margin: 1.35rem 0;
}

/* Hide Left Sidebar */
[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"] {
    display: none !important;
}

.wg-brand {
    display: flex;
    align-items: center;
    gap: 13px;
    padding: 6px 0;
}

.wg-brand-mark {
    width: 48px;
    height: 48px;
    border-radius: 12px;
    background: linear-gradient(135deg, rgba(166, 107, 255, 0.35), rgba(109, 52, 216, 0.25));
    border: 1px solid rgba(198, 166, 255, 0.45);
    box-shadow: 0 0 14px rgba(166, 107, 255, 0.25);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.wg-brand-name {
    font-size: 44px !important;
    font-weight: 700;
    color: var(--text-main);
    line-height: 1.08;
    letter-spacing: -0.025em;
    white-space: nowrap;
}

.wg-brand-tagline {
    font-size: 11.5px;
    color: var(--text-secondary);
    line-height: 1.3;
    margin-top: 2px;
    white-space: nowrap;
}

/* Horizontal Top Navigation Bar & Flex Alignment */
[data-testid="stHorizontalBlock"]:has(.wg-brand) {
    display: flex !important;
    align-items: center !important;
    justify-content: space-between !important;
    flex-wrap: wrap !important;
    gap: 16px !important;
    padding: 4px 0 !important;
}

[data-testid="stHorizontalBlock"]:has(.wg-brand) > [data-testid="stColumn"]:first-child {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: max-content !important;
}

[data-testid="stHorizontalBlock"]:has(.wg-brand) > [data-testid="stColumn"]:last-child {
    flex: 1 1 auto !important;
    width: auto !important;
    min-width: 0 !important;
}

[data-testid="stHorizontalBlock"]:has(.st-key-nav_btn_overview) {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: wrap !important;
    justify-content: flex-end !important;
    align-items: center !important;
    gap: 10px !important;
}

[data-testid="stHorizontalBlock"]:has(.st-key-nav_btn_overview) > [data-testid="stColumn"] {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: max-content !important;
}

.st-key-nav_btn_overview button,
.st-key-nav_btn_live_logs button,
.st-key-nav_btn_anomaly button,
.st-key-nav_btn_ai_rca button,
.st-key-nav_btn_incident_history button {
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 8px !important;
    height: 38px !important;
    padding: 8px 14px !important;
    border-radius: 10px !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    white-space: nowrap !important;
    width: auto !important;
    min-width: max-content !important;
    margin: 0 !important;
    transition: all 0.16s ease !important;
}

@media (max-width: 960px) {
    [data-testid="stHorizontalBlock"]:has(.st-key-nav_btn_overview) {
        justify-content: flex-start !important;
        gap: 8px !important;
    }
}

.st-key-nav_btn_overview button[kind="secondary"],
.st-key-nav_btn_live_logs button[kind="secondary"],
.st-key-nav_btn_anomaly button[kind="secondary"],
.st-key-nav_btn_ai_rca button[kind="secondary"],
.st-key-nav_btn_incident_history button[kind="secondary"] {
    background-color: transparent !important;
    border: 1px solid transparent !important;
    color: var(--text-secondary) !important;
    box-shadow: none !important;
}

.st-key-nav_btn_overview button[kind="secondary"]:hover,
.st-key-nav_btn_live_logs button[kind="secondary"]:hover,
.st-key-nav_btn_anomaly button[kind="secondary"]:hover,
.st-key-nav_btn_ai_rca button[kind="secondary"]:hover,
.st-key-nav_btn_incident_history button[kind="secondary"]:hover {
    background-color: rgba(32, 26, 48, 0.85) !important;
    border-color: var(--border-subtle) !important;
    color: var(--text-main) !important;
}

.st-key-nav_btn_overview button[kind="primary"],
.st-key-nav_btn_live_logs button[kind="primary"],
.st-key-nav_btn_anomaly button[kind="primary"],
.st-key-nav_btn_ai_rca button[kind="primary"],
.st-key-nav_btn_incident_history button[kind="primary"] {
    background: linear-gradient(90deg, rgba(166, 107, 255, 0.34) 0%, rgba(109, 52, 216, 0.22) 100%) !important;
    border: 1px solid rgba(166, 107, 255, 0.52) !important;
    box-shadow: 0 0 16px rgba(166, 107, 255, 0.22) !important;
    color: var(--text-main) !important;
    font-weight: 600 !important;
}

.st-key-nav_btn_overview button p,
.st-key-nav_btn_live_logs button p,
.st-key-nav_btn_anomaly button p,
.st-key-nav_btn_ai_rca button p,
.st-key-nav_btn_incident_history button p {
    margin: 0 !important;
    font-size: 13px !important;
    line-height: 1.3 !important;
    white-space: nowrap !important;
}

/* Top Nav Lucide Icons via CSS mask */
.st-key-nav_btn_overview button::before,
.st-key-nav_btn_live_logs button::before,
.st-key-nav_btn_anomaly button::before,
.st-key-nav_btn_ai_rca button::before,
.st-key-nav_btn_incident_history button::before {
    content: "";
    width: 15px;
    height: 15px;
    flex-shrink: 0;
    display: inline-block;
    background-color: var(--text-secondary);
    -webkit-mask-size: contain;
    mask-size: contain;
    -webkit-mask-repeat: no-repeat;
    mask-repeat: no-repeat;
    -webkit-mask-position: center;
    mask-position: center;
    transition: background-color 0.16s ease;
}

.st-key-nav_btn_overview button:hover::before,
.st-key-nav_btn_live_logs button:hover::before,
.st-key-nav_btn_anomaly button:hover::before,
.st-key-nav_btn_ai_rca button:hover::before,
.st-key-nav_btn_incident_history button:hover::before {
    background-color: var(--text-main);
}

.st-key-nav_btn_overview button[kind="primary"]::before,
.st-key-nav_btn_live_logs button[kind="primary"]::before,
.st-key-nav_btn_anomaly button[kind="primary"]::before,
.st-key-nav_btn_ai_rca button[kind="primary"]::before,
.st-key-nav_btn_incident_history button[kind="primary"]::before {
    background-color: var(--accent-secondary);
}

/* 1. Overview: layout-dashboard */
.st-key-nav_btn_overview button::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.85' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect width='7' height='9' x='3' y='3' rx='1'/%3E%3Crect width='7' height='5' x='14' y='3' rx='1'/%3E%3Crect width='7' height='9' x='14' y='12' rx='1'/%3E%3Crect width='7' height='5' x='3' y='16' rx='1'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.85' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect width='7' height='9' x='3' y='3' rx='1'/%3E%3Crect width='7' height='5' x='14' y='3' rx='1'/%3E%3Crect width='7' height='9' x='14' y='12' rx='1'/%3E%3Crect width='7' height='5' x='3' y='16' rx='1'/%3E%3C/svg%3E");
}

/* 2. Live Logs: file-text */
.st-key-nav_btn_live_logs button::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.85' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z'/%3E%3Cpath d='M14 2v4a2 2 0 0 0 2 2h4'/%3E%3Cpath d='M10 9H8'/%3E%3Cpath d='M16 13H8'/%3E%3Cpath d='M16 17H8'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.85' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z'/%3E%3Cpath d='M14 2v4a2 2 0 0 0 2 2h4'/%3E%3Cpath d='M10 9H8'/%3E%3Cpath d='M16 13H8'/%3E%3Cpath d='M16 17H8'/%3E%3C/svg%3E");
}

/* 3. Anomaly Detection: activity */
.st-key-nav_btn_anomaly button::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.85' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M22 12h-2.48a2 2 0 0 0-1.93 1.46l-2.35 8.36a.25.25 0 0 1-.48 0L9.24 2.18a.25.25 0 0 0-.48 0l-2.35 8.36A2 2 0 0 1 4.49 12H2'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.85' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M22 12h-2.48a2 2 0 0 0-1.93 1.46l-2.35 8.36a.25.25 0 0 1-.48 0L9.24 2.18a.25.25 0 0 0-.48 0l-2.35 8.36A2 2 0 0 1 4.49 12H2'/%3E%3C/svg%3E");
}

/* 4. AI Root Cause Analysis: brain-circuit */
.st-key-nav_btn_ai_rca button::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.85' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 5a3 3 0 1 0-5.997.125 4 4 0 0 0-2.526 5.77 4 4 0 0 0 .556 6.588A4 4 0 1 0 12 18Z'/%3E%3Cpath d='M9 13a4.5 4.5 0 0 0 3-4'/%3E%3Cpath d='M6.003 5.125A3 3 0 0 0 6.401 6.5'/%3E%3Cpath d='M3.477 10.896a4 4 0 0 1 .585-.396'/%3E%3Cpath d='M6 18a4 4 0 0 1-1.967-.516'/%3E%3Cpath d='M12 13h4'/%3E%3Cpath d='M12 18h6a2 2 0 0 1 2 2v1'/%3E%3Cpath d='M12 8h8'/%3E%3Cpath d='M16 8V5a2 2 0 0 1 2-2'/%3E%3Ccircle cx='16' cy='13' r='.5'/%3E%3Ccircle cx='18' cy='3' r='.5'/%3E%3Ccircle cx='20' cy='21' r='.5'/%3E%3Ccircle cx='20' cy='8' r='.5'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.85' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 5a3 3 0 1 0-5.997.125 4 4 0 0 0-2.526 5.77 4 4 0 0 0 .556 6.588A4 4 0 1 0 12 18Z'/%3E%3Cpath d='M9 13a4.5 4.5 0 0 0 3-4'/%3E%3Cpath d='M6.003 5.125A3 3 0 0 0 6.401 6.5'/%3E%3Cpath d='M3.477 10.896a4 4 0 0 1 .585-.396'/%3E%3Cpath d='M6 18a4 4 0 0 1-1.967-.516'/%3E%3Cpath d='M12 13h4'/%3E%3Cpath d='M12 18h6a2 2 0 0 1 2 2v1'/%3E%3Cpath d='M12 8h8'/%3E%3Cpath d='M16 8V5a2 2 0 0 1 2-2'/%3E%3Ccircle cx='16' cy='13' r='.5'/%3E%3Ccircle cx='18' cy='3' r='.5'/%3E%3Ccircle cx='20' cy='21' r='.5'/%3E%3Ccircle cx='20' cy='8' r='.5'/%3E%3C/svg%3E");
}

/* 5. Incident History: history */
.st-key-nav_btn_incident_history button::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.85' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8'/%3E%3Cpath d='M3 3v5h5'/%3E%3Cpath d='M12 7v5l4 2'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.85' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8'/%3E%3Cpath d='M3 3v5h5'/%3E%3Cpath d='M12 7v5l4 2'/%3E%3C/svg%3E");
}

.wg-top-status-row {
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 8px;
    flex-wrap: wrap;
}

.wg-top-status-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background-color: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 5px 10px;
    font-size: 11.5px;
    color: var(--text-secondary);
    white-space: nowrap;
}

/* Sidebar Status Box */
.wg-sidebar-status-box {
    background-color: rgba(23, 19, 38, 0.85);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 11px 13px;
    margin-top: 6px;
    position: relative;
    z-index: 1;
}

.wg-status-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12px;
    color: var(--text-secondary);
    padding: 4px 0;
}

.wg-status-left {
    display: flex;
    align-items: center;
    gap: 8px;
}

.wg-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    flex-shrink: 0;
}

.wg-dot-ok { background-color: var(--status-normal); box-shadow: 0 0 6px rgba(76, 175, 130, 0.6); }
.wg-dot-warn { background-color: var(--status-warn); }
.wg-dot-plum { background-color: var(--accent-secondary); }

.wg-status-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: var(--text-main);
}

/* Page Header */
.wg-page-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding-bottom: 16px;
    border-bottom: 1px solid var(--border-subtle);
    margin-bottom: 20px;
    flex-wrap: wrap;
}

.wg-header-left {
    display: flex;
    align-items: center;
    gap: 14px;
}

.wg-header-icon {
    width: 40px;
    height: 40px;
    border-radius: 10px;
    border: 1px solid rgba(166, 107, 255, 0.35);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    box-shadow: 0 0 16px rgba(166, 107, 255, 0.16);
}

[data-testid="stMarkdownContainer"] h1.wg-page-title,
.wg-page-title {
    font-size: 32px !important;
    font-weight: 700;
    color: var(--text-main);
    margin: 0;
    line-height: 1.2;
}

.wg-page-subtitle {
    font-size: 13px;
    color: var(--text-secondary);
    margin: 4px 0 0 0;
}

.wg-header-right {
    display: flex;
    align-items: center;
    gap: 8px;
}

/* Pills & Badges */
.wg-pill-purple {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    font-weight: 500;
    color: var(--accent-secondary);
    background-color: rgba(166, 107, 255, 0.14);
    border: 1px solid rgba(166, 107, 255, 0.38);
    border-radius: 8px;
    padding: 5px 12px;
}

.wg-pill-live {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 12px;
    font-weight: 600;
    color: var(--status-normal);
    background-color: rgba(76, 175, 130, 0.12);
    border: 1px solid rgba(76, 175, 130, 0.32);
    border-radius: 20px;
    padding: 5px 13px;
}

.wg-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11.5px;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 7px;
    flex-shrink: 0;
}

.wg-pill-ok {
    color: var(--status-normal);
    background-color: rgba(76, 175, 130, 0.12);
    border: 1px solid rgba(76, 175, 130, 0.30);
}

.wg-pill-warn {
    color: var(--status-warn);
    background-color: rgba(217, 160, 91, 0.12);
    border: 1px solid rgba(217, 160, 91, 0.30);
}

.wg-pill-crit {
    color: var(--status-crit);
    background-color: rgba(230, 90, 174, 0.13);
    border: 1px solid rgba(230, 90, 174, 0.34);
}

/* Section Heading */
.wg-section-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 14px 0 10px 0;
    flex-wrap: wrap;
    gap: 8px;
}

.wg-section-left {
    display: flex;
    align-items: center;
    gap: 8px;
}

.wg-sec-icon {
    display: inline-flex;
    align-items: center;
}

.wg-section-title {
    font-size: 15.5px;
    font-weight: 600;
    color: var(--text-main);
    margin: 0;
}

.wg-section-sub {
    font-size: 12px;
    color: var(--text-secondary);
}

/* KPI Cards (Overview) */
.wg-kpi-card {
    position: relative;
    overflow: hidden;
    background: linear-gradient(160deg, #1B162B 0%, #141020 100%);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 16px 18px;
    min-height: 102px;
    box-shadow: 0 6px 20px rgba(5, 3, 12, 0.45);
}

.wg-kpi-inner {
    display: flex;
    align-items: center;
    gap: 14px;
    position: relative;
    z-index: 2;
}

.wg-kpi-icon-wrap {
    width: 40px;
    height: 40px;
    border-radius: 10px;
    border: 1px solid;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.wg-kpi-label {
    font-size: 12px;
    font-weight: 500;
    color: var(--text-secondary);
}

.wg-kpi-value {
    font-size: 25px;
    font-weight: 700;
    line-height: 1.2;
    margin-top: 3px;
    font-variant-numeric: tabular-nums;
}

.wg-card-wave {
    position: absolute;
    bottom: 0;
    right: 0;
    width: 115px;
    height: 36px;
    pointer-events: none;
    z-index: 1;
}

/* Compact Stat Cards (Anomaly Detection & AI RCA) */
.wg-stat-compact {
    position: relative;
    overflow: hidden;
    background: linear-gradient(160deg, #1A152A 0%, #130F1F 100%);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 16px 18px 20px 18px;
    min-height: 108px;
    box-shadow: 0 6px 18px rgba(5, 3, 12, 0.4);
}

.wg-stat-compact-val {
    font-size: 28px;
    font-weight: 700;
    margin-top: 8px;
    font-variant-numeric: tabular-nums;
    position: relative;
    z-index: 2;
}

.wg-card-wave-wide {
    position: absolute;
    bottom: 0;
    right: 0;
    width: 100%;
    height: 42px;
    pointer-events: none;
    z-index: 1;
}

/* Recent Activity List */
.wg-activity-panel {
    background-color: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 6px 14px;
    box-shadow: 0 6px 18px rgba(5, 3, 12, 0.35);
}

.wg-activity-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 10px 4px;
    border-bottom: 1px solid rgba(48, 38, 66, 0.65);
    gap: 10px;
}

.wg-activity-row:last-child {
    border-bottom: none;
}

.wg-activity-left {
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
}

.wg-activity-endpoint {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12.5px;
    color: var(--text-main);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

.wg-activity-time {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: var(--text-secondary);
    margin-top: 2px;
}

/* Welcome / Info Banner */
.wg-info-banner {
    background: linear-gradient(90deg, rgba(166, 107, 255, 0.14) 0%, rgba(23, 19, 38, 0.95) 60%);
    border: 1px solid rgba(166, 107, 255, 0.35);
    border-left: 3px solid var(--accent-primary);
    border-radius: 12px;
    padding: 16px 20px;
    margin-top: 18px;
}

.wg-info-banner-title {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 14.5px;
    font-weight: 600;
    color: var(--text-main);
    margin-bottom: 5px;
}

.wg-info-banner-body {
    font-size: 13px;
    color: var(--text-secondary);
    line-height: 1.55;
    margin: 0;
}

/* Metadata & Tag Grid (AI RCA) */
.wg-meta-panel {
    background-color: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 16px 20px;
    margin-top: 12px;
    margin-bottom: 18px;
}

.wg-meta-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px 24px;
}

.wg-meta-item-full {
    grid-column: 1 / -1;
}

.wg-meta-key {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-secondary);
    margin-bottom: 6px;
}

.wg-mono {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12.5px;
    color: var(--text-main);
}

.wg-tag-row {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
}

.wg-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    color: var(--text-main);
    background-color: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 6px;
    padding: 3px 9px;
}

.wg-tag-plum {
    color: var(--accent-secondary);
    border-color: rgba(166, 107, 255, 0.35);
    background-color: rgba(166, 107, 255, 0.12);
}

/* AI Investigation Results Panel (inside AI RCA) */
.wg-investigation-shell {
    background: linear-gradient(145deg, #171326 0%, #110E1B 100%);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 20px 24px;
    margin-top: 12px;
    box-shadow: 0 8px 28px rgba(5, 3, 12, 0.45);
}

.wg-completed-banner {
    display: flex;
    align-items: center;
    gap: 10px;
    background-color: rgba(76, 175, 130, 0.12);
    border: 1px solid rgba(76, 175, 130, 0.35);
    border-radius: 9px;
    padding: 10px 14px;
    color: var(--status-normal);
    font-size: 13.5px;
    font-weight: 600;
    margin-bottom: 18px;
}

.wg-inv-layout {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 28px;
}

.wg-inv-content {
    flex: 1;
    min-width: 0;
}

.wg-inv-section {
    margin-bottom: 18px;
    padding-bottom: 16px;
    border-bottom: 1px solid rgba(48, 38, 66, 0.6);
}

.wg-inv-section:last-child {
    margin-bottom: 0;
    padding-bottom: 0;
    border-bottom: none;
}

.wg-inv-head {
    display: flex;
    align-items: center;
    gap: 9px;
    font-size: 15px;
    font-weight: 600;
    color: var(--text-main);
    margin-bottom: 7px;
}

.wg-inv-body {
    font-size: 13.5px;
    color: var(--text-secondary);
    line-height: 1.65;
    padding-left: 27px;
}

.wg-inv-body-highlight {
    color: var(--text-main);
    font-weight: 500;
}

.wg-inv-list {
    margin: 0;
    padding-left: 44px;
    color: var(--text-secondary);
    font-size: 13.5px;
    line-height: 1.65;
}

.wg-inv-list li {
    margin-bottom: 5px;
}

.wg-inv-illustration {
    width: 170px;
    flex-shrink: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    padding-top: 12px;
}

/* Incident History Detail Block */
.wg-incident-detail {
    padding: 4px 2px;
}

.wg-incident-field {
    margin-bottom: 12px;
}

.wg-incident-field:last-child {
    margin-bottom: 0;
}

.wg-incident-label {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--accent-secondary);
    margin-bottom: 4px;
}

.wg-incident-text {
    font-size: 13.5px;
    color: var(--text-main);
    line-height: 1.55;
}

/* Streamlit Widget Overrides */
[data-baseweb="select"] > div {
    background-color: var(--bg-card) !important;
    border-color: var(--border-subtle) !important;
    border-radius: 9px !important;
    color: var(--text-main) !important;
}

[data-baseweb="select"] > div:focus-within {
    border-color: var(--accent-primary) !important;
    box-shadow: 0 0 0 1px var(--accent-primary) !important;
}

[data-testid="stSelectbox"] label p {
    font-size: 12.5px !important;
    font-weight: 500 !important;
    color: var(--text-secondary) !important;
}

/* Primary Button */
button[kind="primary"] {
    background: linear-gradient(90deg, #8B4FFF 0%, #6D34D8 100%) !important;
    border: 1px solid rgba(198, 166, 255, 0.45) !important;
    color: var(--text-main) !important;
    font-weight: 600 !important;
    border-radius: 9px !important;
    padding: 0.55rem 1.35rem !important;
    box-shadow: 0 4px 16px rgba(166, 107, 255, 0.28) !important;
    transition: all 0.16s ease !important;
}

button[kind="primary"]:hover {
    background: linear-gradient(90deg, #9B64FF 0%, #7C44E5 100%) !important;
    box-shadow: 0 6px 22px rgba(166, 107, 255, 0.42) !important;
}

/* Secondary Buttons & Compact Controls */
button[kind="secondary"] {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-subtle) !important;
    color: var(--accent-secondary) !important;
    font-size: 12.5px !important;
    font-weight: 500 !important;
    border-radius: 8px !important;
    padding: 0.38rem 0.85rem !important;
    transition: all 0.15s ease !important;
}

button[kind="secondary"]:hover {
    background-color: var(--bg-surface) !important;
    border-color: var(--accent-primary) !important;
    color: var(--text-main) !important;
}

[data-testid="stTextInput"] input {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 8px !important;
    color: var(--text-main) !important;
    font-size: 13px !important;
}

[data-testid="stTextInput"] input:focus {
    border-color: var(--accent-primary) !important;
    box-shadow: 0 0 0 1px var(--accent-primary) !important;
}

.wg-empty-state {
    background-color: var(--bg-card);
    border: 1px dashed var(--border-subtle);
    border-radius: 10px;
    padding: 24px 20px;
    text-align: center;
    color: var(--text-secondary);
    font-size: 13.5px;
    margin: 8px 0 14px 0;
}

/* Compact Lucide Icon Button (Centered Search) */
.st-key-btn_toggle_log_evidence_search {
    display: flex !important;
    justify-content: flex-end !important;
    width: 100% !important;
}

.st-key-btn_toggle_log_evidence_search button {
    width: 36px !important;
    min-width: 36px !important;
    max-width: 36px !important;
    height: 36px !important;
    padding: 0 !important;
    margin: 0 !important;
    gap: 0 !important;
    box-sizing: border-box !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 9px !important;
    transition: all 0.16s ease !important;
}

.st-key-btn_toggle_log_evidence_search button:hover {
    background-color: var(--bg-surface) !important;
    border-color: rgba(166, 107, 255, 0.55) !important;
    box-shadow: 0 0 12px rgba(166, 107, 255, 0.2) !important;
}

.st-key-btn_toggle_log_evidence_search button > * {
    display: none !important;
}

.st-key-btn_toggle_log_evidence_search button::before {
    content: "";
    width: 16px;
    height: 16px;
    margin: 0 !important;
    display: block;
    flex-shrink: 0;
    background-color: var(--text-secondary);
    -webkit-mask-size: contain;
    mask-size: contain;
    -webkit-mask-repeat: no-repeat;
    mask-repeat: no-repeat;
    -webkit-mask-position: center;
    mask-position: center;
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.85' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='11' cy='11' r='8'/%3E%3Cpath d='m21 21-4.3-4.3'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.85' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='11' cy='11' r='8'/%3E%3Cpath d='m21 21-4.3-4.3'/%3E%3C/svg%3E");
    transition: background-color 0.16s ease;
}

.st-key-btn_toggle_log_evidence_search button:hover::before {
    background-color: var(--accent-secondary);
}

/* Expanded Traffic Modal Styling */
[data-testid="stDialog"] [role="dialog"] {
    background-color: #110E1B !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 14px !important;
    width: 92vw !important;
    max-width: 1320px !important;
}

[data-testid="stDialog"] [data-testid="stVegaLiteChart"] {
    overflow-x: auto !important;
    width: 100% !important;
}

/* Expanders */
[data-testid="stExpander"] {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 11px !important;
    margin-bottom: 10px;
}

[data-testid="stExpander"] summary {
    color: var(--text-main) !important;
    font-weight: 500 !important;
    font-size: 14px !important;
    padding-top: 4px;
    padding-bottom: 4px;
}

[data-testid="stExpander"] summary:hover {
    color: var(--accent-secondary) !important;
}

/* DataFrames */
[data-testid="stDataFrame"] {
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 6px 18px rgba(5, 3, 12, 0.35);
}

/* Responsive adjustments */
@media (max-width: 900px) {
    .wg-inv-illustration {
        display: none;
    }
}

@media (max-width: 768px) {
    .block-container {
        padding-top: 1.2rem;
        padding-left: 1rem;
        padding-right: 1rem;
    }
    .wg-page-title {
        font-size: 20px;
    }
    .wg-kpi-value, .wg-stat-compact-val {
        font-size: 22px;
    }
    .wg-meta-grid {
        grid-template-columns: 1fr;
    }
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# TOP NAVIGATION BAR
# --------------------------------------------------

if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Overview"


def _set_active_page(page_name):
    st.session_state["active_page"] = page_name


nav_brand_col, nav_links_col = st.columns([1.75, 4.85], vertical_alignment="center")

with nav_brand_col:
    st.markdown(
        f'<div class="wg-brand">'
        f'  <div class="wg-brand-mark">{svg_icon("shield", color="#C6A6FF", size=22)}</div>'
        f'  <div>'
        f'    <div class="wg-brand-name">WebGuard AI</div>'
        f'    <div class="wg-brand-tagline">Website Failure Detection &amp; RCA</div>'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True
    )

with nav_links_col:
    nav_items = [
        ("Overview", "nav_btn_overview", 1.15),
        ("Live Logs", "nav_btn_live_logs", 1.15),
        ("Anomaly Detection", "nav_btn_anomaly", 1.65),
        ("AI Root Cause Analysis", "nav_btn_ai_rca", 1.95),
        ("Incident History", "nav_btn_incident_history", 1.45),
    ]
    nav_cols = st.columns([item[2] for item in nav_items], vertical_alignment="center")
    for col, (label, btn_key, _) in zip(nav_cols, nav_items):
        with col:
            is_active = st.session_state["active_page"] == label
            st.button(
                label,
                key=btn_key,
                type="primary" if is_active else "secondary",
                on_click=_set_active_page,
                args=(label,)
            )

section = st.session_state["active_page"]

st.markdown(
    '<hr style="margin: 14px 0 24px 0; border-color: #302642;">',
    unsafe_allow_html=True
)


# --------------------------------------------------
# SHARED ANOMALY DATA (PRESERVED)
# --------------------------------------------------

if not combined_df.empty:

    anomaly_df = combined_df[
        combined_df["predicted_anomaly"] == 1
    ].copy()

    anomaly_df = anomaly_df.sort_values(
        "anomaly_score",
        ascending=False
    )

else:
    anomaly_df = pd.DataFrame()


def get_display_columns(data):

    columns = [
        "timestamp",
        "anomaly_type",
        "anomaly_score",
        "predicted_anomaly",
        "request_count",
        "server_error_count",
        "avg_response_time",
        "max_response_time",
        "endpoints"
    ]

    return [col for col in columns if col in data.columns]


def select_anomaly(data):

    if data.empty:
        return None

    options = list(range(len(data)))

    selected = st.selectbox(
        "Select an ML-detected anomaly",
        options,
        format_func=lambda i: (
            f"{data.iloc[i]['timestamp']} | "
            f"{data.iloc[i]['anomaly_type']} | "
            f"Score: {data.iloc[i]['anomaly_score']:.5f}"
        )
    )

    return data.iloc[selected]


def prepare_anomaly_context(selected):

    return {
        "timestamp": str(selected["timestamp"]),

        "predicted_anomaly": int(
            selected["predicted_anomaly"]
        ),

        "anomaly_type": str(
            selected["anomaly_type"]
        ),

        "anomaly_score": float(
            selected["anomaly_score"]
        ),

        "request_count": int(
            selected["request_count"]
        ) if pd.notna(selected["request_count"]) else 0,

        "server_error_count": int(
            selected["server_error_count"]
        ) if pd.notna(selected["server_error_count"]) else 0,

        "average_response_time": selected["avg_response_time"],

        "maximum_response_time": selected["max_response_time"],

        "status_distribution": selected["status_distribution"],

        "affected_endpoints": selected["endpoints"],

        "http_methods": selected["methods"],

        "source_ips": selected["source_ips"]
    }


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if section == "Overview":

    render_page_header(
        "Overview",
        "AI-Based Website Failure Detection and Root Cause Analysis",
        icon_name="activity",
        icon_color="#A66BFF"
    )

    if df.empty:

        st.error("Could not load data/parsed_logs.csv.")

    else:

        total_requests = len(df)

        server_errors = (
            int((df["status"] >= 500).sum())
            if "status" in df.columns
            else 0
        )

        avg_response = (
            df["response_time"].mean()
            if "response_time" in df.columns
            else None
        )

        total_anomalies = len(anomaly_df)

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            render_kpi_card(
                "Total Requests",
                f"{total_requests:,}",
                icon_name="server",
                accent_color="#A66BFF"
            )

        with c2:
            render_kpi_card(
                "HTTP 5xx Errors",
                f"{server_errors:,}",
                icon_name="alert-triangle",
                accent_color="#E65AAE",
                value_color="#E65AAE" if server_errors > 0 else "#F5F1FF"
            )

        with c3:
            response_text = (
                f"{avg_response:.3f} sec"
                if pd.notna(avg_response)
                else "N/A"
            )
            render_kpi_card(
                "Avg Response Time",
                response_text,
                icon_name="clock",
                accent_color="#C6A6FF"
            )

        with c4:
            render_kpi_card(
                "ML Anomalies",
                f"{total_anomalies:,}",
                icon_name="bug",
                accent_color="#E65AAE",
                value_color="#E65AAE" if total_anomalies > 0 else "#4CAF82"
            )

        st.markdown('<div style="height: 10px;"></div>', unsafe_allow_html=True)

        chart_col, activity_col = st.columns([1.8, 1])

        with chart_col:

            if "traffic_view" not in st.session_state:
                st.session_state["traffic_view"] = "graph"

            def _show_traffic_data():
                st.session_state["traffic_view"] = "data"

            def _back_to_traffic_graph():
                st.session_state["traffic_view"] = "graph"

            def _build_traffic_bar_chart(data, height=290, tick_count=6, chart_width=None, bar_size=1.5, interactive_zoom=False):
                props = {
                    "height": height,
                    "background": "transparent",
                    "padding": {"left": 8, "right": 14, "top": 12, "bottom": 8}
                }
                if chart_width is not None:
                    props["width"] = chart_width

                chart = (
                    alt.Chart(data)
                    .mark_bar(
                        color="#A66BFF",
                        size=bar_size
                    )
                    .encode(
                        x=alt.X(
                            "timestamp:T",
                            title=None,
                            axis=alt.Axis(
                                tickCount=tick_count,
                                labelOverlap="greedy",
                                labelFlush=True,
                                format="%b %d %H:%M",
                                labelColor="#A49BB8",
                                labelPadding=8,
                                domainColor="#302642",
                                tickColor="#302642",
                                grid=False
                            )
                        ),
                        y=alt.Y(
                            "Requests:Q",
                            title="Requests / min",
                            axis=alt.Axis(
                                tickCount=5,
                                titleColor="#A49BB8",
                                titleFontSize=11,
                                titlePadding=10,
                                labelColor="#A49BB8",
                                labelPadding=8,
                                domainColor="#302642",
                                tickColor="#302642",
                                gridColor="#302642",
                                gridOpacity=0.35
                            )
                        ),
                        tooltip=[
                            alt.Tooltip("timestamp:T", title="Timestamp", format="%Y-%m-%d %H:%M"),
                            alt.Tooltip("Requests:Q", title="Requests", format=",")
                        ]
                    )
                    .properties(**props)
                    .configure_view(stroke="#302642", strokeWidth=1, fill="#171326")
                )
                return chart.interactive(bind_y=False) if interactive_zoom else chart

            hdr_col, toggle_col = st.columns([3.4, 1.2], vertical_alignment="center")

            with hdr_col:
                render_section_heading(
                    "Website Traffic",
                    "Requests per minute",
                    icon_name="bar-chart",
                    icon_color="#A66BFF"
                )

            with toggle_col:
                if st.session_state["traffic_view"] == "graph":
                    st.button(
                        "Show Data",
                        key="btn_show_traffic_data",
                        on_click=_show_traffic_data,
                        width="stretch"
                    )
                else:
                    st.button(
                        "← Back to Graph",
                        key="btn_back_to_graph",
                        on_click=_back_to_traffic_graph,
                        width="stretch"
                    )

            if "timestamp" in df.columns:

                traffic = (
                    df.dropna(subset=["timestamp"])
                    .set_index("timestamp")
                )

                if not traffic.empty:

                    traffic_series = (
                        traffic.resample("1min")
                        .size()
                        .rename("Requests")
                        .reset_index()
                    )

                    if st.session_state["traffic_view"] == "data":

                        st.dataframe(
                            traffic_series,
                            width="stretch",
                            hide_index=True,
                            height=290,
                            column_config={
                                "timestamp": st.column_config.DatetimeColumn(
                                    "Timestamp",
                                    format="YYYY-MM-DD HH:mm"
                                ),
                                "Requests": st.column_config.NumberColumn(
                                    "Requests",
                                    format="%d"
                                )
                            }
                        )

                    else:

                        traffic_chart = _build_traffic_bar_chart(
                            traffic_series,
                            height=290,
                            tick_count=6,
                            interactive_zoom=False
                        )
                        st.altair_chart(traffic_chart, width="stretch")

                else:
                    st.info("No valid timestamps found.")

        with activity_col:

            render_section_heading(
                "Recent Activity",
                "Latest 5 events",
                icon_name="activity",
                icon_color="#E65AAE"
            )

            activity_rows = []
            for _, log in df.tail(5).iloc[::-1].iterrows():

                status = log.get("status", "Unknown")
                endpoint = log.get("endpoint", "Website request")
                ts = log.get("timestamp", "")

                if pd.notna(status) and status >= 500:
                    pill_cls = "wg-pill-crit"
                    dot_color = "#E65AAE"
                elif pd.notna(status) and status >= 400:
                    pill_cls = "wg-pill-warn"
                    dot_color = "#D9A05B"
                else:
                    pill_cls = "wg-pill-ok"
                    dot_color = "#4CAF82"

                ts_str = (
                    ts.strftime("%H:%M:%S")
                    if pd.notna(ts) and hasattr(ts, "strftime")
                    else str(ts)
                )

                status_str = (
                    f"HTTP {int(status)}"
                    if pd.notna(status) and isinstance(status, (int, float))
                    else f"HTTP {status}"
                )

                activity_rows.append(
                    f'<div class="wg-activity-row">'
                    f'  <div class="wg-activity-left">'
                    f'    <span class="wg-dot" style="background-color:{dot_color};"></span>'
                    f'    <div style="min-width:0;">'
                    f'      <div class="wg-activity-endpoint">{html.escape(str(endpoint))}</div>'
                    f'      <div class="wg-activity-time">{html.escape(ts_str)}</div>'
                    f'    </div>'
                    f'  </div>'
                    f'  <span class="wg-status-pill {pill_cls}">{html.escape(status_str)}</span>'
                    f'</div>'
                )

            st.markdown(
                f'<div class="wg-activity-panel">{"".join(activity_rows)}</div>',
                unsafe_allow_html=True
            )

        st.markdown(
            f'<div class="wg-info-banner">'
            f'  <div class="wg-info-banner-title">'
            f'    {svg_icon("info", color="#C6A6FF", size=16)}'
            f'    <span>Welcome to WebGuard AI!</span>'
            f'  </div>'
            f'  <p class="wg-info-banner-body">'
            f'    Monitor website behaviour, detect anomalies using machine learning, '
            f'    and investigate failures with RAG-powered AI root cause analysis.'
            f'  </p>'
            f'</div>',
            unsafe_allow_html=True
        )


# --------------------------------------------------
# LIVE LOGS
# --------------------------------------------------

elif section == "Live Logs":

    render_page_header(
        "Live Website Logs",
        f"Total records: {len(df):,}" if not df.empty else "Inspect parsed HTTP access records",
        icon_name="file-text",
        icon_color="#C6A6FF",
        badge_html='<span class="wg-pill-live"><span class="wg-dot wg-dot-ok"></span>Live</span>'
    )

    if df.empty:

        st.error("Log data not found.")

    else:

        display_df = df.copy()

        filter_col, pills_col = st.columns([1.4, 2.2])

        with filter_col:
            if "endpoint" in df.columns:

                endpoints = (
                    ["All"]
                    + sorted(
                        df["endpoint"]
                        .dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )
                )

                chosen = st.selectbox(
                    "Filter by endpoint",
                    endpoints
                )

                if chosen != "All":

                    display_df = display_df[
                        display_df["endpoint"].astype(str) == chosen
                    ]

        if "status" in display_df.columns:
            statuses_num = pd.to_numeric(display_df["status"], errors="coerce")
            normal_cnt = int(((statuses_num >= 200) & (statuses_num < 300)).sum())
            susp_cnt = int(((statuses_num >= 400) & (statuses_num < 500)).sum())
            crit_cnt = int((statuses_num >= 500).sum())

            with pills_col:
                st.markdown(
                    f'<div style="display:flex; justify-content:flex-end; align-items:center; gap:8px; padding-top:26px; flex-wrap:wrap;">'
                    f'  <span class="wg-status-pill wg-pill-ok">Normal (2xx / {normal_cnt:,})</span>'
                    f'  <span class="wg-status-pill wg-pill-warn">Suspicious (4xx / {susp_cnt:,})</span>'
                    f'  <span class="wg-status-pill wg-pill-crit">Critical (5xx / {crit_cnt:,})</span>'
                    f'</div>',
                    unsafe_allow_html=True
                )

        tail_df = display_df.tail(100)

        st.dataframe(
            style_status_dataframe(tail_df),
            width="stretch",
            hide_index=True,
            column_config={
                "timestamp": st.column_config.DatetimeColumn(
                    "timestamp",
                    format="YYYY-MM-DD HH:mm:ss"
                ),
                "ip": st.column_config.TextColumn("ip"),
                "method": st.column_config.TextColumn("method"),
                "endpoint": st.column_config.TextColumn("endpoint"),
                "status": st.column_config.NumberColumn("status", format="%d"),
                "response_time": st.column_config.NumberColumn(
                    "response_time",
                    format="%.3f"
                )
            }
        )


# --------------------------------------------------
# ANOMALY DETECTION - MEMBER 2 ML OUTPUT
# --------------------------------------------------

elif section == "Anomaly Detection":

    render_page_header(
        "Anomaly Detection",
        "Actual Isolation Forest predictions",
        icon_name="alert-triangle",
        icon_color="#E65AAE"
    )

    if combined_df.empty:

        st.error(
            "Could not combine website logs and ML predictions. "
            "Check both CSV files and their columns."
        )

    else:

        total_predictions = len(combined_df)

        total_anomalies = len(anomaly_df)

        normal_records = int(
            (combined_df["predicted_anomaly"] == 0).sum()
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            render_stat_card_compact(
                "Total ML Predictions",
                f"{total_predictions:,}",
                accent_color="#A66BFF"
            )

        with c2:
            render_stat_card_compact(
                "Detected Anomalies",
                f"{total_anomalies:,}",
                accent_color="#E65AAE",
                value_color="#E65AAE" if total_anomalies > 0 else "#4CAF82"
            )

        with c3:
            render_stat_card_compact(
                "Normal Records",
                f"{normal_records:,}",
                accent_color="#A66BFF"
            )

        st.markdown('<div style="height: 8px;"></div>', unsafe_allow_html=True)

        render_section_heading("Anomaly Type Distribution")

        if not anomaly_df.empty:

            type_counts = (
                anomaly_df["anomaly_type"]
                .value_counts()
                .reset_index()
            )
            type_counts.columns = ["Anomaly Type", "Count"]

            dist_chart = (
                alt.Chart(type_counts)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X(
                        "Anomaly Type:N",
                        sort="-y",
                        title=None,
                        axis=alt.Axis(
                            labelColor="#A49BB8",
                            labelAngle=-15,
                            domainColor="#302642",
                            tickColor="#302642"
                        )
                    ),
                    y=alt.Y(
                        "Count:Q",
                        title=None,
                        axis=alt.Axis(
                            labelColor="#A49BB8",
                            domainColor="#302642",
                            tickColor="#302642",
                            gridColor="#302642",
                            gridOpacity=0.45
                        )
                    ),
                    color=alt.Color(
                        "Anomaly Type:N",
                        legend=None,
                        scale=alt.Scale(
                            range=["#A66BFF", "#C6A6FF", "#E65AAE", "#7C4DFF"]
                        )
                    ),
                    tooltip=[
                        alt.Tooltip("Anomaly Type:N", title="Type"),
                        alt.Tooltip("Count:Q", title="Count", format=",")
                    ]
                )
                .properties(height=155, background="transparent")
                .configure_view(stroke="#302642", strokeWidth=1, fill="#171326")
            )

            st.altair_chart(dist_chart, width="stretch")

        st.divider()

        render_section_heading("Detected Anomalies")

        if anomaly_df.empty:

            st.success("No anomalies detected by the ML model.")

        else:

            anomaly_types = (
                ["All"]
                + sorted(
                    anomaly_df["anomaly_type"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )
            )

            selected_type = st.selectbox(
                "Filter by anomaly type",
                anomaly_types
            )

            display_anomalies = anomaly_df.copy()

            if selected_type != "All":

                display_anomalies = display_anomalies[
                    display_anomalies["anomaly_type"].astype(str)
                    == selected_type
                ]

            st.markdown(
                f'<div style="margin: 6px 0 12px 0;">'
                f'  <span class="wg-pill-purple">Showing {len(display_anomalies)} ML-detected anomalies</span>'
                f'</div>',
                unsafe_allow_html=True
            )

            st.dataframe(
                display_anomalies[get_display_columns(display_anomalies)],
                width="stretch",
                hide_index=True,
                column_config={
                    "timestamp": st.column_config.DatetimeColumn(
                        "timestamp",
                        format="YYYY-MM-DD HH:mm:ss"
                    ),
                    "anomaly_score": st.column_config.NumberColumn(
                        "anomaly_score",
                        format="%.4f"
                    ),
                    "avg_response_time": st.column_config.NumberColumn(
                        "avg_response_time",
                        format="%.4f"
                    ),
                    "max_response_time": st.column_config.NumberColumn(
                        "max_response_time",
                        format="%.3f"
                    )
                }
            )


# --------------------------------------------------
# AI ROOT CAUSE ANALYSIS WITH RAG + LLM
# --------------------------------------------------

elif section == "AI Root Cause Analysis":

    render_page_header(
        "AI Root Cause Analysis",
        "Isolation Forest + ChromaDB RAG + Llama 3.2 1B using Ollama",
        icon_name="cpu",
        icon_color="#A66BFF"
    )

    if combined_df.empty:

        st.error(
            "Website logs or ML predictions are unavailable."
        )

    elif anomaly_df.empty:

        st.success(
            "The ML model has not detected any anomalies."
        )

    else:

        st.markdown(
            f'<div style="font-size: 13px; color: #A49BB8; margin-bottom: 8px;">'
            f'Select one of the <span style="color:#C6A6FF; font-weight:600;">{len(anomaly_df)}</span> '
            f'anomalies detected by Member 2\'s ML model.'
            f'</div>',
            unsafe_allow_html=True
        )

        selected = select_anomaly(anomaly_df)

        if selected is not None:

            anomaly = prepare_anomaly_context(selected)

            st.divider()

            render_section_heading("Selected Anomaly Details", icon_name="activity", icon_color="#C6A6FF")

            c1, c2, c3 = st.columns(3)

            with c1:
                render_stat_card_compact(
                    "Anomaly Type",
                    anomaly["anomaly_type"],
                    accent_color="#E65AAE"
                )

            with c2:
                render_stat_card_compact(
                    "Anomaly Score",
                    f"{anomaly['anomaly_score']:.5f}",
                    accent_color="#A66BFF"
                )

            with c3:
                render_stat_card_compact(
                    "Prediction",
                    "Anomaly",
                    accent_color="#E65AAE",
                    value_color="#E65AAE"
                )

            st.markdown('<div style="height: 10px;"></div>', unsafe_allow_html=True)

            c1, c2, c3 = st.columns(3)

            with c1:
                render_stat_card_compact(
                    "Requests in Minute",
                    f"{anomaly['request_count']:,}",
                    accent_color="#A66BFF"
                )

            with c2:
                err_count = anomaly["server_error_count"]
                render_stat_card_compact(
                    "HTTP 5xx Errors",
                    f"{err_count:,}",
                    accent_color="#E65AAE",
                    value_color="#E65AAE" if err_count > 0 else "#F5F1FF"
                )

            with c3:
                avg_time = anomaly["average_response_time"]
                avg_text = (
                    f"{avg_time:.3f} sec"
                    if avg_time is not None and pd.notna(avg_time)
                    else "N/A"
                )
                render_stat_card_compact(
                    "Average Response Time",
                    avg_text,
                    accent_color="#C6A6FF"
                )

            endpoints_list = anomaly["affected_endpoints"] or []
            methods_list = anomaly["http_methods"] or []
            ips_list = anomaly["source_ips"] or []
            status_dist = anomaly["status_distribution"] or {}

            endpoints_html = (
                "".join(
                    f'<span class="wg-tag wg-tag-plum">{html.escape(str(ep))}</span>'
                    for ep in endpoints_list
                )
                if endpoints_list
                else '<span style="color:#A49BB8;">Not available</span>'
            )

            methods_html = (
                "".join(
                    f'<span class="wg-tag">{html.escape(str(m))}</span>'
                    for m in methods_list
                )
                if methods_list
                else '<span style="color:#A49BB8;">Not available</span>'
            )

            ips_html = (
                "".join(
                    f'<span class="wg-tag">{html.escape(str(ip))}</span>'
                    for ip in ips_list
                )
                if ips_list
                else '<span style="color:#A49BB8;">Not available</span>'
            )

            if isinstance(status_dist, dict) and status_dist:
                status_pills = []
                for code_key, count_val in status_dist.items():
                    try:
                        code_num = int(code_key)
                    except (TypeError, ValueError):
                        code_num = 0
                    if code_num >= 500:
                        p_cls = "wg-pill-crit"
                    elif code_num >= 400:
                        p_cls = "wg-pill-warn"
                    else:
                        p_cls = "wg-pill-ok"
                    status_pills.append(
                        f'<span class="wg-status-pill {p_cls}">'
                        f'{html.escape(str(code_key))}: {html.escape(str(count_val))}'
                        f'</span>'
                    )
                status_html = "".join(status_pills)
            else:
                status_html = f'<span class="wg-mono">{html.escape(str(status_dist))}</span>'

            st.markdown(
                f'<div class="wg-meta-panel">'
                f'  <div class="wg-meta-grid">'
                f'    <div>'
                f'      <div class="wg-meta-key">Timestamp</div>'
                f'      <div class="wg-mono">{html.escape(str(anomaly["timestamp"]))}</div>'
                f'    </div>'
                f'    <div>'
                f'      <div class="wg-meta-key">HTTP Methods</div>'
                f'      <div class="wg-tag-row">{methods_html}</div>'
                f'    </div>'
                f'    <div class="wg-meta-item-full">'
                f'      <div class="wg-meta-key">Affected Endpoints</div>'
                f'      <div class="wg-tag-row">{endpoints_html}</div>'
                f'    </div>'
                f'    <div class="wg-meta-item-full">'
                f'      <div class="wg-meta-key">HTTP Status Distribution</div>'
                f'      <div class="wg-tag-row">{status_html}</div>'
                f'    </div>'
                f'    <div class="wg-meta-item-full">'
                f'      <div class="wg-meta-key">Source IPs</div>'
                f'      <div class="wg-tag-row">{ips_html}</div>'
                f'    </div>'
                f'  </div>'
                f'</div>',
                unsafe_allow_html=True
            )

            # Show the actual website logs for this minute.

            if "log_evidence_search_open" not in st.session_state:
                st.session_state["log_evidence_search_open"] = False
            if "log_evidence_search_query" not in st.session_state:
                st.session_state["log_evidence_search_query"] = ""

            def _toggle_log_evidence_search():
                st.session_state["log_evidence_search_open"] = not st.session_state["log_evidence_search_open"]

            def _clear_log_evidence_search():
                st.session_state["log_evidence_search_query"] = ""

            selected_minute = selected["_minute"]

            minute_logs = df[
                df["timestamp"].dt.floor("min") == selected_minute
            ]

            ev_hdr_col, ev_btn_col = st.columns([9, 1], vertical_alignment="center")
            with ev_hdr_col:
                st.markdown(
                    f'<div style="display:flex; align-items:center; gap:12px; flex-wrap:wrap; margin: 14px 0 10px 0;">'
                    f'  <div style="display:flex; align-items:center; gap:8px;">'
                    f'    {svg_icon("file-text", color="#C6A6FF", size=16)}'
                    f'    <h3 class="wg-section-title" style="margin:0;">Website Log Evidence</h3>'
                    f'  </div>'
                    f'  <span class="wg-pill-purple" style="padding:2px 10px; font-size:11.5px;">'
                    f'    {len(minute_logs):,} records in selected minute'
                    f'  </span>'
                    f'</div>',
                    unsafe_allow_html=True
                )
            with ev_btn_col:
                st.button(
                    "",
                    key="btn_toggle_log_evidence_search",
                    help="Search Website Log Evidence",
                    on_click=_toggle_log_evidence_search
                )

            if st.session_state["log_evidence_search_open"]:
                search_col, clear_col = st.columns([5.2, 0.8])
                with search_col:
                    st.text_input(
                        "Search Website Log Evidence",
                        key="log_evidence_search_query",
                        placeholder="Search timestamp, IP, method, endpoint, status, response time...",
                        label_visibility="collapsed"
                    )
                with clear_col:
                    st.button(
                        "Clear",
                        key="btn_clear_log_evidence_search",
                        on_click=_clear_log_evidence_search,
                        use_container_width=True
                    )

            search_query = st.session_state.get("log_evidence_search_query", "").strip().lower()
            filtered_minute_logs = minute_logs

            if search_query and not minute_logs.empty:
                search_fields = [
                    col for col in ["timestamp", "ip", "method", "endpoint", "status", "response_time"]
                    if col in minute_logs.columns
                ]
                if not search_fields:
                    search_fields = list(minute_logs.columns)

                match_mask = pd.Series(False, index=minute_logs.index)
                for col in search_fields:
                    col_series = minute_logs[col].fillna("").astype(str).str.lower()
                    match_mask = match_mask | col_series.str.contains(search_query, regex=False, na=False)

                filtered_minute_logs = minute_logs[match_mask]

                st.markdown(
                    f'<div style="font-size: 12px; color: #A49BB8; margin-bottom: 8px;">'
                    f'Found <span style="color:#C6A6FF; font-weight:600;">{len(filtered_minute_logs):,}</span> '
                    f'of {len(minute_logs):,} matching log records</div>',
                    unsafe_allow_html=True
                )

            if filtered_minute_logs.empty:
                if search_query:
                    st.markdown(
                        f'<div class="wg-empty-state">'
                        f'No matching log records found for '
                        f'<span style="color:#F5F1FF; font-weight:600;">"{html.escape(search_query)}"</span>. '
                        f'Try a different keyword or click <b>Clear</b> to restore all records.'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                else:
                    st.info("No website log records found for this minute.")
            else:
                st.dataframe(
                    style_status_dataframe(filtered_minute_logs),
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "timestamp": st.column_config.DatetimeColumn(
                            "timestamp",
                            format="YYYY-MM-DD HH:mm:ss"
                        ),
                        "response_time": st.column_config.NumberColumn(
                            "response_time",
                            format="%.3f"
                        )
                    }
                )

            st.divider()

            if st.button(
                "🔍 Analyze Selected Anomaly",
                type="primary"
            ):

                # Build RAG search query from observed evidence.

                rag_query = (
                    f"Website anomaly of type {anomaly['anomaly_type']}. "
                    f"Timestamp: {anomaly['timestamp']}. "
                    f"Request count: {anomaly['request_count']}. "
                    f"HTTP 5xx error count: "
                    f"{anomaly['server_error_count']}. "
                    f"Average response time: "
                    f"{anomaly['average_response_time']}. "
                    f"Maximum response time: "
                    f"{anomaly['maximum_response_time']}. "
                    f"Status distribution: "
                    f"{anomaly['status_distribution']}. "
                    f"Affected endpoints: "
                    f"{anomaly['affected_endpoints']}."
                )

                related_incidents = []

                try:

                    # Import the heavier AI components only after the user clicks
                    # the analysis button. The Streamlit dashboard and saved ML
                    # predictions can therefore load independently of RAG/Ollama.
                    from rag.retrieve import retrieve_incidents
                    from llm.root_cause_analysis import analyze_root_cause

                    # STEP 1: RAG RETRIEVAL

                    with st.spinner(
                        "Searching historical incidents using RAG..."
                    ):

                        related_incidents = retrieve_incidents(
                            rag_query,
                            top_k=3
                        )

                    render_section_heading(
                        "Retrieved Historical Incidents",
                        icon_name="layers",
                        icon_color="#C6A6FF"
                    )

                    if related_incidents:

                        st.success(
                            f"Retrieved {len(related_incidents)} "
                            "similar historical incidents."
                        )

                        for incident in related_incidents:

                            incident_id = incident.get(
                                "incident_id",
                                "Unknown incident"
                            )

                            distance = incident.get(
                                "similarity_distance"
                            )

                            dist_label = (
                                f"  |  Distance: {round(distance, 4)}"
                                if distance is not None
                                else ""
                            )

                            with st.expander(
                                f"{incident_id}{dist_label}"
                            ):

                                st.write(
                                    "**Source:**",
                                    incident.get("source", "Unknown")
                                )

                                if distance is not None:

                                    st.write(
                                        "**Similarity Distance:**",
                                        round(distance, 4)
                                    )

                                st.text(
                                    incident.get(
                                        "historical_incident",
                                        "No incident details available."
                                    )
                                )

                    else:

                        st.warning(
                            "No historical incidents retrieved. "
                            "The LLM will analyze the current anomaly "
                            "without historical context."
                        )

                    # STEP 2: LLM ANALYSIS

                    with st.spinner(
                        "Llama 3.2 is analyzing the anomaly "
                        "and historical incidents..."
                    ):

                        result = analyze_root_cause(
                            anomaly,
                            related_incidents
                        )

                    st.divider()

                    root_cause_text = html.escape(
                        str(
                            result.get(
                                "probable_root_cause",
                                "No root cause returned."
                            )
                        )
                    )

                    explanation_text = html.escape(
                        str(
                            result.get(
                                "explanation",
                                "No explanation returned."
                            )
                        )
                    )

                    evidence = result.get(
                        "supporting_evidence",
                        []
                    )

                    if evidence:
                        evidence_items = "".join(
                            f"<li>{html.escape(str(item))}</li>"
                            for item in evidence
                        )
                        evidence_html = f'<ul class="wg-inv-list">{evidence_items}</ul>'
                    else:
                        evidence_html = '<div class="wg-inv-body">No supporting evidence returned.</div>'

                    actions = result.get(
                        "recommended_actions",
                        []
                    )

                    if actions:
                        action_items = "".join(
                            f"<li>{html.escape(str(item))}</li>"
                            for item in actions
                        )
                        actions_html = f'<ul class="wg-inv-list">{action_items}</ul>'
                    else:
                        actions_html = '<div class="wg-inv-body">No recommended actions returned.</div>'

                    shield_illustration = (
                        '<svg width="150" height="150" viewBox="0 0 160 160" fill="none" xmlns="http://www.w3.org/2000/svg">'
                        '  <ellipse cx="80" cy="138" rx="54" ry="8" fill="#A66BFF" fill-opacity="0.18"/>'
                        '  <rect x="28" y="34" width="104" height="74" rx="8" fill="#201A30" stroke="#A66BFF" stroke-opacity="0.45" stroke-width="1.5"/>'
                        '  <rect x="34" y="40" width="92" height="60" rx="5" fill="#100D1B"/>'
                        '  <path d="M18 112 H142 L134 126 H26 L18 112 Z" fill="#251D38" stroke="#302642" stroke-width="1.5"/>'
                        '  <path d="M80 49 L99 57 V71 C99 83 91 92 80 96 C69 92 61 83 61 71 V57 L80 49 Z" fill="#A66BFF" fill-opacity="0.28" stroke="#C6A6FF" stroke-width="1.8"/>'
                        '  <polyline points="73,72 78,77 88,67" stroke="#F5F1FF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>'
                        '</svg>'
                    )

                    st.markdown(
                        f'<div class="wg-investigation-shell">'
                        f'  <div class="wg-completed-banner">'
                        f'    {svg_icon("check-circle", color="#4CAF82", size=17)}'
                        f'    <span>Analysis completed.</span>'
                        f'  </div>'
                        f'  <div class="wg-inv-layout">'
                        f'    <div class="wg-inv-content">'
                        f'      <div class="wg-inv-section">'
                        f'        <div class="wg-inv-head">{svg_icon("target", color="#E65AAE", size=18)}<span>Probable Root Cause</span></div>'
                        f'        <div class="wg-inv-body wg-inv-body-highlight">{root_cause_text}</div>'
                        f'      </div>'
                        f'      <div class="wg-inv-section">'
                        f'        <div class="wg-inv-head">{svg_icon("book-open", color="#C6A6FF", size=18)}<span>Explanation</span></div>'
                        f'        <div class="wg-inv-body">{explanation_text}</div>'
                        f'      </div>'
                        f'      <div class="wg-inv-section">'
                        f'        <div class="wg-inv-head">{svg_icon("search", color="#C6A6FF", size=18)}<span>Supporting Evidence</span></div>'
                        f'        {evidence_html}'
                        f'      </div>'
                        f'      <div class="wg-inv-section">'
                        f'        <div class="wg-inv-head">{svg_icon("wrench", color="#A66BFF", size=18)}<span>Recommended Actions</span></div>'
                        f'        {actions_html}'
                        f'      </div>'
                        f'    </div>'
                        f'    <div class="wg-inv-illustration">{shield_illustration}</div>'
                        f'  </div>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                except Exception as exc:

                    st.error(
                        f"Analysis failed: {exc}"
                    )


# --------------------------------------------------
# INCIDENT HISTORY
# --------------------------------------------------

elif section == "Incident History":

    try:

        incidents = load_incidents()

        badge_str = (
            f'<span class="wg-pill-purple">Loaded {len(incidents)} sample historical incidents</span>'
            if incidents
            else None
        )

        render_page_header(
            "Incident History",
            "Historical website failures and documented resolutions.",
            icon_name="clock",
            icon_color="#C6A6FF",
            badge_html=badge_str
        )

        if not incidents:

            st.info(
                "No sample historical incidents are available."
            )

        else:

            for number, incident in enumerate(
                incidents,
                start=1
            ):

                title = incident.get(
                    "incident",
                    "Historical incident"
                )

                cause = html.escape(
                    str(incident.get("cause", "Not specified"))
                )
                solution = html.escape(
                    str(incident.get("solution", "Not specified"))
                )

                with st.expander(
                    f"{number}. {title}"
                ):

                    st.markdown(
                        f'<div class="wg-incident-detail">'
                        f'  <div class="wg-incident-field">'
                        f'    <div class="wg-incident-label">Cause</div>'
                        f'    <div class="wg-incident-text">{cause}</div>'
                        f'  </div>'
                        f'  <div class="wg-incident-field">'
                        f'    <div class="wg-incident-label">Solution</div>'
                        f'    <div class="wg-incident-text">{solution}</div>'
                        f'  </div>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

    except json.JSONDecodeError as exc:

        render_page_header(
            "Incident History",
            "Historical website failures and documented resolutions.",
            icon_name="clock",
            icon_color="#C6A6FF"
        )

        st.error(
            f"Incident history file is invalid JSON: {exc}"
        )
