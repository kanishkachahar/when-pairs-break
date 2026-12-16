"""When Pairs Break — Research Results Dashboard (Saved Outputs Only).

Displays frozen development-period (2010-2021) and, once unfrozen after tag
``p2-heldout-frozen``, single-shot held-out (2022-2026) research outputs.
Computes zero new backtests, models, or statistical tests inside the UI.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from whenpairs.backtest.signals import compute_pair_spread_and_z

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs"
HELDOUT_DOCS_DIR = DOCS_DIR / "heldout"
PROC_DIR = REPO_ROOT / "data" / "processed"
HELDOUT_PROC_DIR = PROC_DIR / "heldout"

# Consistent colourblind-safe semantic palette across every chart
PALETTE = {
    "base": "#64748B",  # Neutral slate grey
    "bh": "#1D4ED8",  # Accent deep blue
    "veto": "#1D4ED8",  # Accent deep blue
    "naive": "#B91C1C",  # Muted crimson red
    "by": "#6D28D9",  # Muted purple
    "placebo": "#CBD5E1",  # Light slate grey
    "positive": "#0F766E",  # Restrained teal
    "neutral": "#64748B",  # Neutral slate grey
    "negative": "#B91C1C",  # Muted crimson red
    "grid": "#E2E8F0",
    "text": "#0F172A",
    "muted": "#475569",
    "surface": "#FFFFFF",
}

FONT_STACK = "-apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', Roboto, sans-serif"


# ---------------------------------------------------------------------------
# Formatting helpers (strict sign, decimals, thousands separators, no emojis)
# ---------------------------------------------------------------------------


def fmt_sharpe(val: float | None, signed: bool = True) -> str:
    if val is None or not np.isfinite(val):
        return "n/a"
    if signed:
        sign = "+" if val > 0 else ("\u2212" if val < 0 else "")
        return f"{sign}{abs(val):.2f}"
    return f"{val:.2f}"


def fmt_pct(val: float | None, decimals: int = 1, signed: bool = False) -> str:
    """Format a decimal fraction (e.g. 0.051 -> 5.1%) or signed percent."""
    if val is None or not np.isfinite(val):
        return "n/a"
    pct = val * 100.0
    if signed:
        sign = "+" if pct > 0 else ("\u2212" if pct < 0 else "")
        return f"{sign}{abs(pct):.{decimals}f}%"
    if pct < 0:
        return f"\u2212{abs(pct):.{decimals}f}%"
    return f"{pct:.{decimals}f}%"


def fmt_pct_already(val: float | None, decimals: int = 1) -> str:
    """Format a number already in percentage points (e.g. 13.69 -> 13.7%)."""
    if val is None or not np.isfinite(val):
        return "n/a"
    if val < 0:
        return f"\u2212{abs(val):.{decimals}f}%"
    return f"{val:.{decimals}f}%"


def fmt_int(val: int | float | None) -> str:
    if val is None or not np.isfinite(val):
        return "n/a"
    return f"{int(round(val)):,}"


def fmt_num(val: float | None, decimals: int = 3, signed: bool = False) -> str:
    if val is None or not np.isfinite(val):
        return "n/a"
    if signed:
        sign = "+" if val > 0 else ("\u2212" if val < 0 else "")
        return f"{sign}{abs(val):.{decimals}f}"
    if val < 0:
        return f"\u2212{abs(val):.{decimals}f}"
    return f"{val:.{decimals}f}"


def fmt_ci_sharpe(lo: float, hi: float) -> str:
    return f"95% CI [{fmt_sharpe(lo)}, {fmt_sharpe(hi)}]"


def normalize_verdict(raw: str) -> str:
    s = str(raw).strip().lower().replace("_", " ")
    if s == "supported":
        return "Supported"
    if s in {"not supported", "rejected"}:
        return "Not supported"
    return "Inconclusive"


# ---------------------------------------------------------------------------
# Styled HTML components (minimal, restrained, zero emojis/gradients/animations)
# ---------------------------------------------------------------------------


def inject_css() -> None:
    st.markdown(
        f"""
        <style>
        #MainMenu {{visibility: hidden;}}
        footer {{visibility: hidden;}}
        [data-testid="stDeployButton"] {{display: none;}}
        [data-testid="stToolbar"] {{visibility: hidden;}}
        header[data-testid="stHeader"] {{
            display: none;
        }}
        html, body, [class*="css"] {{
            font-family: {FONT_STACK};
            color: #0F172A;
        }}
        .block-container {{
            padding-top: 1.05rem;
            padding-bottom: 2.5rem;
            max-width: 1340px;
        }}
        /* Top masthead */
        .masthead {{
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 1.25rem;
            padding-bottom: 0.75rem;
            margin-bottom: 0.25rem;
        }}
        .masthead-divider {{
            border-bottom: 1px solid #E2E8F0;
            margin: 0 0 0.65rem 0;
        }}
        .masthead-title {{
            font-size: 1.6rem;
            font-weight: 600;
            letter-spacing: -0.02em;
            color: #0F172A;
            margin: 0 0 0.2rem 0;
            line-height: 1.18;
        }}
        .masthead-sub {{
            font-size: 0.9rem;
            color: #475569;
            margin: 0;
            white-space: nowrap;
        }}
        /* Persistent period pill */
        .period-pill {{
            display: inline-flex;
            align-items: center;
            padding: 0.28rem 0.78rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 500;
            letter-spacing: 0.01em;
            white-space: nowrap;
            border: 1px solid #CBD5E1;
            background: #FFFFFF;
            color: #334155;
        }}
        .period-pill-dev {{
            border-color: #CBD5E1;
            background: #F1F5F9;
            color: #334155;
        }}
        .period-pill-ho {{
            border-color: #BFDBFE;
            background: #EFF6FF;
            color: #1E3A8A;
        }}
        /* Tab header row */
        .tab-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            margin: 0.35rem 0 0.9rem 0;
        }}
        .tab-title {{
            font-size: 1.18rem;
            font-weight: 600;
            color: #0F172A;
            margin: 0 0 0.15rem 0;
            letter-spacing: -0.01em;
        }}
        .tab-sub {{
            font-size: 0.86rem;
            color: #475569;
            margin: 0;
        }}
        /* KPI cards */
        .kpi-card {{
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 0.85rem 1.0rem;
            height: 100%;
        }}
        .kpi-label {{
            font-size: 0.72rem;
            font-weight: 500;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.3rem;
        }}
        .kpi-value {{
            font-size: 1.55rem;
            font-weight: 600;
            color: #0F172A;
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
            margin-bottom: 0.28rem;
        }}
        .kpi-caption {{
            font-size: 0.76rem;
            color: #64748B;
            font-variant-numeric: tabular-nums;
            line-height: 1.3;
        }}
        /* Equal-weight, subtle verdict badges (no red/green bias) */
        .verdict-badge {{
            display: inline-block;
            min-width: 104px;
            text-align: center;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 500;
            letter-spacing: 0.01em;
            border: 1px solid transparent;
        }}
        .verdict-supported {{
            background: #EFF6FF;
            border-color: #BFDBFE;
            color: #1E3A8A;
        }}
        .verdict-not-supported {{
            background: #F5F5F4;
            border-color: #D6D3D1;
            color: #44403C;
        }}
        .verdict-inconclusive {{
            background: #F1F5F9;
            border-color: #CBD5E1;
            color: #334155;
        }}
        /* Calm grey honesty / caveat callout box */
        .info-box {{
            background: #F1F5F9;
            border: 1px solid #CBD5E1;
            border-left: 3px solid #64748B;
            border-radius: 6px;
            padding: 0.72rem 0.95rem;
            margin: 0.65rem 0;
            font-size: 0.84rem;
            color: #334155;
            line-height: 1.45;
        }}
        .info-box-title {{
            font-weight: 600;
            color: #0F172A;
            margin-bottom: 0.2rem;
            font-size: 0.84rem;
        }}
        /* Clean research HTML table */
        table.research-tbl {{
            width: 100%;
            border-collapse: collapse;
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            overflow: hidden;
            font-size: 0.81rem;
            margin: 0.35rem 0 0.65rem 0;
        }}
        table.research-tbl thead th {{
            background: #F8FAFC;
            color: #475569;
            font-weight: 600;
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            text-align: left;
            padding: 0.5rem 0.65rem;
            border-bottom: 1px solid #E2E8F0;
        }}
        table.research-tbl tbody td {{
            padding: 0.48rem 0.65rem;
            border-bottom: 1px solid #F1F5F9;
            color: #0F172A;
            vertical-align: middle;
            line-height: 1.32;
            font-variant-numeric: tabular-nums;
        }}
        table.research-tbl tbody tr:last-child td {{
            border-bottom: none;
        }}
        .section-kicker {{
            font-size: 0.79rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #475569;
            margin: 0.95rem 0 0.4rem 0;
        }}
        /* Tabs styling */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 1.5rem;
            border-bottom: 1px solid #E2E8F0;
        }}
        .stTabs [data-baseweb="tab"] {{
            padding: 0.6rem 0.15rem;
            font-weight: 500;
            font-size: 0.9rem;
            color: #475569;
        }}
        .stTabs [aria-selected="true"] {{
            color: #1D4ED8 !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def period_pill_html(mode: str) -> str:
    if mode == "heldout":
        return '<span class="period-pill period-pill-ho">Held-out 2022\u20132026</span>'
    return '<span class="period-pill period-pill-dev">Development 2010\u20132021</span>'


def verdict_badge_html(verdict: str) -> str:
    label = normalize_verdict(verdict)
    cls = {
        "Supported": "verdict-supported",
        "Not supported": "verdict-not-supported",
        "Inconclusive": "verdict-inconclusive",
    }[label]
    return f'<span class="verdict-badge {cls}">{html.escape(label)}</span>'


def render_tab_header(title: str, subtitle: str, _mode: str = "dev") -> None:
    st.markdown(
        f"""
        <div class="tab-header">
            <div>
                <div class="tab-title">{html.escape(title)}</div>
                <div class="tab-sub">{html.escape(subtitle)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(cards: list[tuple[str, str, str]]) -> None:
    cols = st.columns(len(cards), gap="medium")
    for col, (label, value, caption) in zip(cols, cards, strict=True):
        col.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">{html.escape(label)}</div>
                <div class="kpi-value">{html.escape(value)}</div>
                <div class="kpi-caption">{html.escape(caption)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_info_box(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="info-box">
            <div class="info-box-title">{html.escape(title)}</div>
            <div>{html.escape(body)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_research_template(
    fig: go.Figure,
    x_title: str = "",
    y_title: str = "",
    height: int = 380,
    show_legend: bool = True,
    hovermode: str = "x unified",
) -> go.Figure:
    """Apply unified minimal institutional Plotly styling across every figure."""
    fig.update_layout(
        height=height,
        margin={"l": 56, "r": 24, "t": 44, "b": 46},
        paper_bgcolor=PALETTE["surface"],
        plot_bgcolor=PALETTE["surface"],
        font={"family": FONT_STACK, "size": 12, "color": PALETTE["text"]},
        showlegend=show_legend,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": "rgba(255,255,255,0)",
            "font": {"size": 11.5, "color": PALETTE["muted"]},
        },
        hovermode=hovermode,
        hoverlabel={
            "bgcolor": "#FFFFFF",
            "bordercolor": "#CBD5E1",
            "font": {"family": FONT_STACK, "size": 11.5, "color": "#0F172A"},
        },
    )
    fig.update_xaxes(
        title_text=x_title,
        title_font={"size": 11.5, "color": PALETTE["muted"]},
        tickfont={"size": 11, "color": PALETTE["muted"]},
        showgrid=False,
        showline=False,
        zeroline=False,
    )
    fig.update_yaxes(
        title_text=y_title,
        title_font={"size": 11.5, "color": PALETTE["muted"]},
        tickfont={"size": 11, "color": PALETTE["muted"]},
        showgrid=True,
        gridcolor=PALETTE["grid"],
        gridwidth=1,
        showline=False,
        zeroline=False,
    )
    return fig


# ---------------------------------------------------------------------------
# Cached read-only loaders (saved artifacts only, zero computation)
# ---------------------------------------------------------------------------


def heldout_available() -> bool:
    return (HELDOUT_DOCS_DIR / "heldout_summary.json").exists()


@st.cache_data(show_spinner=False)
def load_json(path_str: str) -> dict[str, Any]:
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_csv(path_str: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path_str)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_parquet(path_str: str) -> pd.DataFrame:
    return pd.read_parquet(path_str)


def _load_bundle(mode: str) -> dict[str, Any]:
    """Load saved outputs for either 'dev' or 'heldout' mode."""
    if mode == "dev":
        bt_dir = PROC_DIR / "backtest_dev"
        return {
            "eval_json": load_json(str(DOCS_DIR / "module_4_eval_dev.json")),
            "rq1_df": load_csv(str(DOCS_DIR / "module_4_rq1_dev.csv")),
            "rq2_df": load_csv(str(DOCS_DIR / "module_4_rq2_dev.csv")),
            "rq4_json": load_json(str(DOCS_DIR / "module_6_rq4_dev.json")),
            "placebo_json": load_json(str(DOCS_DIR / "module_6_placebo_dev.json")),
            "placebo_reps": load_csv(str(DOCS_DIR / "module_6_placebo_reps_dev.csv")),
            "placebo_min5_json": load_json(
                str(DOCS_DIR / "module_6_placebo_min5_sensitivity_dev.json")
            ),
            "placebo_min5_reps": load_csv(str(DOCS_DIR / "module_6_placebo_min5_reps_dev.csv")),
            "veto_grid": load_csv(str(DOCS_DIR / "module_6_veto_grid_dev.csv")),
            "es_paths": load_csv(str(DOCS_DIR / "module_6_event_study_paths_dev.csv")),
            "es_stopouts": load_csv(str(DOCS_DIR / "module_6_event_study_stopouts_dev.csv")),
            "cost_sens": load_csv(str(DOCS_DIR / "module_3_cost_sensitivity.csv")),
            "delist_sens": load_csv(str(DOCS_DIR / "module_3_delisting_sensitivity.csv")),
            "win_counts": load_csv(str(DOCS_DIR / "module_2_window_counts.csv")),
            "cov_v11": load_json(str(DOCS_DIR / "p2_2_post_step_a_coverage_baseline.json")),
            "cov_all4": load_json(str(DOCS_DIR / "p2_2_all4_sectors_baseline_archive.json")),
            "cov_win": load_csv(str(DOCS_DIR / "p2_2_post_step_a_windows.csv")),
            "daily_bh": load_parquet(str(bt_dir / "daily_bh.parquet")),
            "daily_by": load_parquet(str(bt_dir / "daily_by.parquet")),
            "daily_naive": load_parquet(str(bt_dir / "daily_naive.parquet")),
            "daily_veto": load_parquet(str(bt_dir / "daily_veto_naive_dev.parquet")),
            "trades_bh": load_parquet(str(bt_dir / "trades_bh.parquet")),
            "trades_by": load_parquet(str(bt_dir / "trades_by.parquet")),
            "trades_naive": load_parquet(str(bt_dir / "trades_naive.parquet")),
            "formation_df": load_parquet(str(PROC_DIR / "pairs_formation_dev.parquet")),
            "close_df": load_parquet(str(PROC_DIR / "close_prices_dev.parquet")),
            "edgar_df": load_parquet(str(PROC_DIR / "edgar_scored_dev.parquet")),
        }

    # Held-out bundle (only loaded after freeze tag + single run)
    ho_summary = load_json(str(HELDOUT_DOCS_DIR / "heldout_summary.json"))
    return {
        "ho_summary": ho_summary,
        "rq1_df": load_csv(str(HELDOUT_DOCS_DIR / "heldout_rq1.csv")),
        "rq2_df": load_csv(str(HELDOUT_DOCS_DIR / "heldout_rq2.csv")),
        "rq4_json": load_json(str(HELDOUT_DOCS_DIR / "heldout_rq4.json")),
        "placebo_json": load_json(str(HELDOUT_DOCS_DIR / "heldout_placebo.json")),
        "placebo_reps": load_csv(str(HELDOUT_DOCS_DIR / "heldout_placebo_reps.csv")),
        "es_paths": load_csv(str(HELDOUT_DOCS_DIR / "heldout_event_study_paths.csv")),
        "es_stopouts": load_csv(str(HELDOUT_DOCS_DIR / "heldout_event_study_stopouts.csv")),
        "cost_sens": load_csv(str(HELDOUT_DOCS_DIR / "heldout_cost_sensitivity.csv")),
        "delist_sens": load_csv(str(HELDOUT_DOCS_DIR / "heldout_delisting_sensitivity.csv")),
        "win_counts": load_csv(str(HELDOUT_DOCS_DIR / "heldout_window_counts.csv")),
        "cov_win": load_csv(str(HELDOUT_DOCS_DIR / "heldout_sector_coverage_windows.csv")),
        "daily_bh": load_parquet(str(HELDOUT_PROC_DIR / "daily_bh_heldout.parquet")),
        "daily_by": load_parquet(str(HELDOUT_PROC_DIR / "daily_by_heldout.parquet")),
        "daily_naive": load_parquet(str(HELDOUT_PROC_DIR / "daily_naive_heldout.parquet")),
        "daily_veto": load_parquet(str(HELDOUT_PROC_DIR / "daily_veto_naive_heldout.parquet")),
        "trades_bh": load_parquet(str(HELDOUT_PROC_DIR / "trades_bh_heldout.parquet")),
        "trades_by": load_parquet(str(HELDOUT_PROC_DIR / "trades_by_heldout.parquet")),
        "trades_naive": load_parquet(str(HELDOUT_PROC_DIR / "trades_naive_heldout.parquet")),
        "formation_df": load_parquet(str(HELDOUT_PROC_DIR / "pairs_formation_heldout.parquet")),
        "close_df": load_parquet(str(HELDOUT_PROC_DIR / "close_prices_heldout.parquet")),
        "edgar_df": load_parquet(str(HELDOUT_PROC_DIR / "edgar_scored_heldout.parquet")),
    }


# ---------------------------------------------------------------------------
# Tab 1: Overview with RQ Verdicts
# ---------------------------------------------------------------------------


def render_tab_overview(
    mode: str, b: dict[str, Any], nlp_sum: dict[str, Any], rq3_df: pd.DataFrame
) -> None:
    render_tab_header(
        "Overview and Research Question Verdicts",
        "Headline risk-adjusted performance and pre-registered verdicts across RQ1\u2013RQ5 from saved outputs.",
        mode,
    )

    rq1_df = b["rq1_df"]
    rq2_df = b["rq2_df"]
    bh_row = rq1_df[rq1_df["rule"] == "bh"].iloc[0]
    nv_row = rq1_df[rq1_df["rule"] == "naive"].iloc[0]
    rq2_bh_nv = rq2_df[rq2_df["pair_diff"] == "BH - naive"].iloc[0]
    rq4_nv = b["rq4_json"]["primary_naive_at_1.5_0.5_3.0"]
    pl = b["placebo_json"]

    verdict_col_rq1 = (
        "dev_verdict_primary_raw_gate" if mode == "dev" else "verdict_primary_raw_gate"
    )
    verdict_col_rq2 = "dev_verdict" if mode == "dev" else "verdict"

    n_raw_trials = int(bh_row["n_trials_raw"])
    n_eff_trials = float(bh_row["n_trials_effective"])

    render_kpi_row(
        [
            (
                "Primary BH Sharpe (Ann.)",
                fmt_sharpe(float(bh_row["point_ann_sharpe"])),
                fmt_ci_sharpe(float(bh_row["ci_low_95"]), float(bh_row["ci_high_95"])),
            ),
            (
                f"Deflated Sharpe (N = {n_raw_trials})",
                f"{float(bh_row['dsr_raw_72']):.4f}",
                f"N_eff = {n_eff_trials:.2f} | DSR(N_eff) = {float(bh_row['dsr_effective']):.4f}",
            ),
            (
                "BH \u2212 Naive Sharpe Diff",
                fmt_sharpe(float(rq2_bh_nv["point_ann_sharpe_diff"])),
                f"{fmt_ci_sharpe(float(rq2_bh_nv['ci_low_95']), float(rq2_bh_nv['ci_high_95']))} | p = {float(rq2_bh_nv['boot_p_two_sided']):.3f}",
            ),
            (
                "Primary BH Max Drawdown",
                fmt_pct(float(bh_row["max_drawdown"]), 1),
                f"CAGR {fmt_pct(float(bh_row['cagr']), 1, signed=True)} | {fmt_int(int(bh_row['n_trades']))} trades",
            ),
            (
                "Naive Book (RQ4 / RQ5)",
                fmt_sharpe(float(nv_row["point_ann_sharpe"])),
                f"{fmt_int(int(nv_row['n_trades']))} trades | {fmt_int(int(nv_row['n_stop_outs']))} stop-outs",
            ),
        ]
    )

    # RQ3 summary from frozen domain 8-K CIs (M2 vs M1)
    m2_m1_f1 = rq3_df[
        (rq3_df["dataset"] == "domain_8k")
        & (rq3_df["weighting"] == "unweighted")
        & (rq3_df["model_a"] == "M2_bert_calibrated")
        & (rq3_df["model_b"] == "M1_loughran_mcdonald")
        & (rq3_df["metric"] == "macro_f1")
    ].iloc[0]
    m2_m1_brier = rq3_df[
        (rq3_df["dataset"] == "domain_8k")
        & (rq3_df["weighting"] == "unweighted")
        & (rq3_df["model_a"] == "M2_bert_calibrated")
        & (rq3_df["model_b"] == "M1_loughran_mcdonald")
        & (rq3_df["metric"] == "brier")
    ].iloc[0]

    if int(pl.get("n_vetoed_episodes", 0)) == 0 or "paired_bootstrap_sharpe_diff" not in pl:
        rq5_detail = "0 vetoed episodes (underpowered diagnostic, not evidence)"
    else:
        rq5_detail = (
            f"Veto \u2212 Base {fmt_sharpe(float(pl['sharpe_diff_veto_minus_base']))}, "
            f"{fmt_ci_sharpe(float(pl['paired_bootstrap_sharpe_diff']['ci_low']), float(pl['paired_bootstrap_sharpe_diff']['ci_high']))} "
            f"({fmt_int(int(pl['n_vetoed_episodes']))} vetoed episodes)"
        )
        if mode == "dev":
            rq5_detail += "; min-5 sensitivity ranks veto at 61.4th pct"
        else:
            rq5_detail += f"; placebo rank {float(pl['veto_sharpe_placebo_percentile']):.1f}th pct"
        if bool(pl.get("underpowered_below_20_gate", False)):
            rq5_detail += " [underpowered diagnostic, not evidence]"

    rows_html = [
        (
            "RQ1",
            "Net profitability after costs & multiple-testing correction (BH primary)",
            f"Ann. Sharpe {fmt_sharpe(float(bh_row['point_ann_sharpe']))}, "
            f"{fmt_ci_sharpe(float(bh_row['ci_low_95']), float(bh_row['ci_high_95']))}; "
            f"DSR(N={n_raw_trials}) = {float(bh_row['dsr_raw_72']):.4f} (gate > 0.95)",
            verdict_badge_html(str(bh_row[verdict_col_rq1])),
        ),
        (
            "RQ2",
            "Multiple-testing correction (BH vs. naive cointegration selection)",
            f"BH \u2212 naive = {fmt_sharpe(float(rq2_bh_nv['point_ann_sharpe_diff']))}, "
            f"{fmt_ci_sharpe(float(rq2_bh_nv['ci_low_95']), float(rq2_bh_nv['ci_high_95']))}, "
            f"p = {float(rq2_bh_nv['boot_p_two_sided']):.3f}",
            verdict_badge_html(str(rq2_bh_nv[verdict_col_rq2])),
        ),
        (
            "RQ3",
            "Calibrated BERT (M2) vs. Loughran\u2013McDonald (M1) on 180 domain 8-K sentences",
            f"\u0394Macro-F1 {fmt_num(float(m2_m1_f1['diff_a_minus_b']), 3, signed=True)} "
            f"[{fmt_num(float(m2_m1_f1['ci_low_95']), 3, signed=True)}, {fmt_num(float(m2_m1_f1['ci_high_95']), 3, signed=True)}]; "
            f"\u0394Brier {fmt_num(float(m2_m1_brier['diff_a_minus_b']), 3, signed=True)} "
            f"[{fmt_num(float(m2_m1_brier['ci_low_95']), 3, signed=True)}, {fmt_num(float(m2_m1_brier['ci_high_95']), 3, signed=True)}] (vs. M0 inconclusive)",
            verdict_badge_html("supported"),
        ),
        (
            "RQ4",
            "Do 8-K sentiment features improve walk-forward OOS stop-out prediction?",
            (
                f"\u0394Log-loss {fmt_num(float(rq4_nv['delta_log_loss_ext_minus_base']), 4, signed=True)} "
                f"[{fmt_num(float(rq4_nv['delta_log_loss_ci_95'][0]), 4, signed=True)}, "
                f"{fmt_num(float(rq4_nv['delta_log_loss_ci_95'][1]), 4, signed=True)}]; "
                f"\u0394AUC {fmt_num(float(rq4_nv['delta_auc_ext_minus_base']), 4, signed=True)} "
                f"({fmt_int(int(rq4_nv['n_oos_filing_linked_stop_outs']))} filing-linked stop-outs)"
                if "delta_log_loss_ext_minus_base" in rq4_nv
                else f"Insufficient OOS data ({rq4_nv.get('reason', 'underpowered')})"
            ),
            verdict_badge_html(str(rq4_nv.get("verdict", "inconclusive"))),
        ),
        (
            "RQ5",
            "Does negative 8-K entry veto (\u03c4 = \u22120.1) beat matched random vetoes?",
            rq5_detail,
            verdict_badge_html(str(pl["verdict"])),
        ),
    ]

    tbl_rows = "".join(
        f"<tr><td><strong>{html.escape(rq)}</strong></td><td>{html.escape(q)}</td>"
        f"<td>{html.escape(stat)}</td><td>{badge}</td></tr>"
        for rq, q, stat, badge in rows_html
    )

    col_rq, col_eq = st.columns([1.45, 1.0], gap="large")
    with col_rq:
        st.markdown(
            '<div class="section-kicker">Pre-Registered Research Question Verdicts</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <table class="research-tbl">
                <thead>
                    <tr>
                        <th style="width: 7%;">RQ</th>
                        <th style="width: 31%;">Question</th>
                        <th style="width: 47%;">Primary Metric and 95% Interval</th>
                        <th style="width: 15%;">Verdict</th>
                    </tr>
                </thead>
                <tbody>{tbl_rows}</tbody>
            </table>
            """,
            unsafe_allow_html=True,
        )

    with col_eq:
        st.markdown(
            '<div class="section-kicker">Cumulative Equity Across Selection Rules</div>',
            unsafe_allow_html=True,
        )
        fig = go.Figure()
        for label, key, color, dash in [
            ("BH (Primary)", "daily_bh", PALETTE["bh"], "solid"),
            ("BY", "daily_by", PALETTE["by"], "solid"),
            ("Naive", "daily_naive", PALETTE["naive"], "solid"),
        ]:
            ddf = b[key]
            fig.add_trace(
                go.Scatter(
                    x=pd.to_datetime(ddf["date"]),
                    y=(ddf["equity"] - 1.0) * 100.0,
                    mode="lines",
                    name=label,
                    line={"color": color, "width": 1.8, "dash": dash},
                    hovertemplate="%{x|%Y-%m-%d}<br>" + label + ": %{y:+.2f}%<extra></extra>",
                )
            )
        fig.add_hline(y=0.0, line_color="#94A3B8", line_width=1, line_dash="dot")
        apply_research_template(
            fig, x_title="Trading Date", y_title="Cumulative Return (%)", height=345
        )
        fig.update_layout(margin={"l": 50, "r": 16, "t": 36, "b": 42})
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.caption(
            "Includes T-bill interest on idle cash; Sharpe ratios are measured on returns in excess of T-bills."
        )

    if mode == "dev":
        render_info_box(
            "Development-Period Diagnostics Only",
            "All figures and verdicts shown above come strictly from the 2010\u20132021 development period "
            "(22 semi-annual walk-forward windows across Utilities, Financials_Banks, and Consumer_Staples). "
            "Held-out data (2022\u20132026) was evaluated once from the frozen tag p2-heldout-frozen; use the period selector to view it.",
        )
    else:
        ho_sum = b["ho_summary"]
        bf = ho_sum.get("bank_failures_2023_status", {})
        missing_bf = [k for k, v in bf.items() if v != "present_in_prices"]
        render_info_box(
            "Held-Out Survivorship Note (2023 Bank Failures)",
            f"Frozen active sectors were held fixed from development ({', '.join(ho_sum['active_sectors_frozen'])}). "
            f"2023 failed banks missing entirely from Yahoo Finance: {', '.join(missing_bf) if missing_bf else 'none'}. "
            "Held-out Financials_Banks results therefore understate tail pair-breakdown losses.",
        )

    with st.expander("Pre-registered protocol, selection rules, and trial accounting"):
        st.markdown(
            "- **Active sectors (frozen from dev):** `Utilities`, `Financials_Banks` (Diversified + Regional Banks), "
            "`Consumer_Staples` (replaced `Energy`, dropped at `36.36%` mean formation-window missing rate under the 30% rule).\n"
            "- **Fixed strategy setting:** `z_in = 1.5`, `z_out = 0.5`, `z_stop = 3.0`, time stop `ceil(2 * half_life)`, "
            "20 fixed slots (`1/20` equity per slot), idle cash at FRED `DTB3`, `10 bp`/side cost, `1.0%` annual short borrow.\n"
            "- **Trade-set split (recorded 2026-12-15 before touching EDGAR):** RQ1/RQ2 use `bh` primary; RQ4/RQ5 use `naive` "
            "at the same `(1.5, 0.5, 3.0)` setting because `bh` has only `10 < 30` dev stop-outs (`bh` reported secondary).\n"
            "- **Selection trials logged in MLflow:** `72` grid trials (`36` pre-reset v1.0 + `36` post-reset v1.1) feeding "
            "the primary DSR gate `DSR(N_raw = 72) > 0.95`, plus `5` naive veto `tau` trials (`N_total = 77`)."
        )


# ---------------------------------------------------------------------------
# Tab 2: Pair Explorer
# ---------------------------------------------------------------------------


def render_tab_pair_explorer(mode: str, b: dict[str, Any]) -> None:
    render_tab_header(
        "Pair Explorer",
        "Inspect saved log spreads, formation-scaled z-scores, executed trades, and causal 8-K filings for any pair-window.",
        mode,
    )

    form_df = b["formation_df"]
    close_df = b["close_df"]
    edgar_df = b["edgar_df"]
    win_counts = b["win_counts"]
    win_meta = {
        str(r["window"]): (
            pd.Timestamp(r["form_start"]),
            pd.Timestamp(r["form_end"]),
            pd.Timestamp(r["trade_start"]),
            pd.Timestamp(r["trade_end"]),
        )
        for _, r in win_counts.iterrows()
    }

    c1, c2, c3, c4 = st.columns([1.0, 1.2, 1.1, 1.7], gap="medium")
    rule = c1.selectbox("Selection rule", ["naive", "bh", "by"], index=0)
    surv_col = f"surviving_{rule}"
    trades_df = b[f"trades_{rule}"]

    sub_rule = form_df[form_df[surv_col].astype(bool)].copy()
    if sub_rule.empty:
        render_info_box(
            "No Surviving Pairs", f"No pairs survived the {rule.upper()} rule in this period."
        )
        return

    sectors = sorted(sub_rule["sector"].unique().tolist())
    sector = c2.selectbox("Sector", sectors, index=0)
    sub_sec = sub_rule[sub_rule["sector"] == sector]

    windows_avail = sorted(sub_sec["window"].unique().tolist())
    # Default to a window that has executed trades with filings if available
    has_trade_cols = not trades_df.empty and {"sector", "window", "pair"}.issubset(
        trades_df.columns
    )
    traded_wins = (
        set(trades_df[trades_df["sector"] == sector]["window"].astype(str).unique())
        if has_trade_cols
        else set()
    )
    default_win_idx = next((i for i, w in enumerate(windows_avail) if w in traded_wins), 0)
    window = c3.selectbox("Walk-forward window", windows_avail, index=default_win_idx)

    sub_win = sub_sec[sub_sec["window"] == window].sort_values(f"rank_{rule}")
    pairs_avail = sub_win["pair"].tolist()
    traded_pairs = (
        set(
            trades_df[(trades_df["window"] == window) & (trades_df["sector"] == sector)]["pair"]
            .astype(str)
            .unique()
        )
        if has_trade_cols
        else set()
    )
    default_pair_idx = next((i for i, p in enumerate(pairs_avail) if p in traded_pairs), 0)
    pair = c4.selectbox("Pair (ranked by EG p-value)", pairs_avail, index=default_pair_idx)

    prow = sub_win[sub_win["pair"] == pair].iloc[0]
    tka, tkb = str(prow["price_ticker_a"]), str(prow["price_ticker_b"])
    beta = float(prow["beta"])
    s_mean, s_std = float(prow["spread_mean"]), float(prow["spread_std"])
    hl_days = float(prow["half_life_days"])
    f_start, f_end, t_start, t_end = win_meta[str(window)]

    pair_trades = trades_df[
        (trades_df["window"] == window) & (trades_df["pair"] == pair)
    ].sort_values("entry_date")

    render_kpi_row(
        [
            (
                "Hedge Ratio (\u03b2)",
                f"{beta:.3f}",
                f"EG p = {float(prow['pvalue']):.4g} | BH q = {float(prow['pvalue_bh']):.4g}",
            ),
            (
                "OU Half-Life",
                f"{hl_days:.1f} d",
                f"Time stop = {int(np.ceil(2.0 * hl_days))} trading days",
            ),
            (
                "Executed Trades",
                fmt_int(len(pair_trades)),
                f"Stop-outs: {fmt_int(int(pair_trades['is_stop_out'].sum())) if not pair_trades.empty else '0'}",
            ),
            (
                "Window Net PnL",
                fmt_pct(float(pair_trades["net_pnl"].sum()), 2, signed=True)
                if not pair_trades.empty
                else "0.00%",
                f"Trading window: {t_start.date()} to {t_end.date()}",
            ),
        ]
    )

    if tka not in close_df.columns or tkb not in close_df.columns:
        render_info_box(
            "Price Series Unavailable", f"Saved price columns missing for {tka} or {tkb}."
        )
        return

    mask = (close_df.index >= f_start) & (close_df.index <= t_end)
    ca = close_df.loc[mask, tka]
    cb = close_df.loc[mask, tkb]
    spread, z_series = compute_pair_spread_and_z(
        ca, cb, beta=beta, spread_mean=s_mean, spread_std=s_std
    )

    # Filter saved causal 8-K filings for either leg inside the trading window (plus 5d lookback)
    leg_tickers = {str(prow["entity_a"]), str(prow["entity_b"]), tka, tkb}
    if not edgar_df.empty and {"usable_open_date", "ticker"}.issubset(edgar_df.columns):
        ed_sub = edgar_df.copy()
        ed_sub["_u_dt"] = pd.to_datetime(ed_sub["usable_open_date"])
        ed_sub = ed_sub[
            (ed_sub["_u_dt"] >= t_start - pd.Timedelta(days=10))
            & (ed_sub["_u_dt"] <= t_end)
            & (ed_sub["ticker"].apply(lambda s: bool(set(str(s).split("/")) & leg_tickers)))
        ].sort_values("_u_dt")
    else:
        ed_sub = pd.DataFrame()

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.46, 0.54],
    )

    # Shaded formation vs trading period
    for row_idx in (1, 2):
        fig.add_vrect(
            x0=f_start,
            x1=f_end,
            fillcolor="#F1F5F9",
            opacity=0.65,
            line_width=0,
            row=row_idx,
            col=1,
        )

    # Row 1: Log Spread
    fig.add_trace(
        go.Scatter(
            x=spread.index,
            y=spread.values,
            mode="lines",
            name="Log Spread",
            line={"color": PALETTE["base"], "width": 1.6},
            hovertemplate="%{x|%Y-%m-%d}<br>Spread: %{y:.4f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    # Row 2: Formation-Scaled Z-Score
    fig.add_trace(
        go.Scatter(
            x=z_series.index,
            y=z_series.values,
            mode="lines",
            name="Spread Z-Score",
            line={"color": PALETTE["bh"], "width": 1.7},
            hovertemplate="%{x|%Y-%m-%d}<br>Z-score: %{y:+.2f}<extra></extra>",
        ),
        row=2,
        col=1,
    )

    # Entry / exit / stop threshold lines
    for lvl, col_l, dash_l in [
        (3.0, PALETTE["naive"], "dot"),
        (-3.0, PALETTE["naive"], "dot"),
        (1.5, "#64748B", "dash"),
        (-1.5, "#64748B", "dash"),
        (0.5, "#94A3B8", "dot"),
        (-0.5, "#94A3B8", "dot"),
    ]:
        fig.add_hline(y=lvl, line_color=col_l, line_width=1.0, line_dash=dash_l, row=2, col=1)

    # Trade entry & exit markers
    if not pair_trades.empty:
        ent_dts = pd.to_datetime(pair_trades["entry_date"])
        ext_dts = pd.to_datetime(pair_trades["exit_date"])
        ent_z = [
            float(z_series.asof(d)) if d >= z_series.index.min() else float(r["entry_z"])
            for d, (_, r) in zip(ent_dts, pair_trades.iterrows(), strict=True)
        ]
        ext_z = [
            float(z_series.asof(d)) if d >= z_series.index.min() else float(r["exit_z"])
            for d, (_, r) in zip(ext_dts, pair_trades.iterrows(), strict=True)
        ]

        fig.add_trace(
            go.Scatter(
                x=ent_dts,
                y=ent_z,
                mode="markers",
                name="Trade Entry",
                marker={
                    "symbol": "triangle-up",
                    "size": 9,
                    "color": PALETTE["positive"],
                    "line": {"color": "#FFFFFF", "width": 1},
                },
                customdata=np.stack(
                    [
                        pair_trades["direction"],
                        pair_trades["entry_z"],
                        pair_trades["net_pnl"] * 100.0,
                    ],
                    axis=-1,
                ),
                hovertemplate="<b>Entry</b> %{x|%Y-%m-%d}<br>Direction: %{customdata[0]}<br>Signal z: %{customdata[1]:+.2f}<br>Trade Net PnL: %{customdata[2]:+.3f}%<extra></extra>",
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=ext_dts,
                y=ext_z,
                mode="markers",
                name="Trade Exit",
                marker={
                    "symbol": "triangle-down",
                    "size": 9,
                    "color": PALETTE["by"],
                    "line": {"color": "#FFFFFF", "width": 1},
                },
                customdata=np.stack(
                    [
                        pair_trades["exit_reason"],
                        pair_trades["holding_days"],
                        pair_trades["net_pnl"] * 100.0,
                    ],
                    axis=-1,
                ),
                hovertemplate="<b>Exit</b> %{x|%Y-%m-%d}<br>Reason: %{customdata[0]}<br>Hold: %{customdata[1]}d<br>Trade Net PnL: %{customdata[2]:+.3f}%<extra></extra>",
            ),
            row=2,
            col=1,
        )

    # Filing markers with required hover: filing date, item, aggregate score, most-negative sentence + score, link
    if not ed_sub.empty:
        f_dates = ed_sub["_u_dt"]
        f_z = [float(z_series.asof(d)) if d >= z_series.index.min() else 0.0 for d in f_dates]
        f_colors = [
            PALETTE["negative"]
            if float(sc) < -0.1
            else (PALETTE["positive"] if float(sc) > 0.1 else PALETTE["neutral"])
            for sc in ed_sub["filing_score"]
        ]
        hover_texts = []
        for _, r in ed_sub.iterrows():
            sent_raw = str(r.get("most_negative_sentence", "") or "").strip()
            if len(sent_raw) > 150:
                sent_raw = sent_raw[:147] + "..."
            hover_texts.append(
                f"<b>{html.escape(str(r['ticker']))} Form 8-K</b><br>"
                f"Filing date: {html.escape(str(r['filing_date']))} (usable open: {html.escape(str(r['usable_open_date']))})<br>"
                f"Items: {html.escape(str(r['eligible_items']))}<br>"
                f"Aggregate filing score: {float(r['filing_score']):+.3f}<br>"
                f"Most negative sentence ({float(r['min_sentence_score']):+.3f}):<br><i>{html.escape(sent_raw)}</i><br>"
                f"Link: {html.escape(str(r.get('edgar_url', '')))}"
            )
        fig.add_trace(
            go.Scatter(
                x=f_dates,
                y=f_z,
                mode="markers",
                name="8-K Filing (Usable Open)",
                marker={
                    "symbol": "diamond",
                    "size": 9,
                    "color": f_colors,
                    "line": {"color": "#FFFFFF", "width": 1},
                },
                text=hover_texts,
                hovertemplate="%{text}<extra></extra>",
            ),
            row=2,
            col=1,
        )

    apply_research_template(fig, x_title="", y_title="", height=415, hovermode="closest")
    fig.update_layout(margin={"l": 56, "r": 24, "t": 34, "b": 40})
    fig.update_yaxes(title_text="Log Spread", row=1, col=1)
    fig.update_yaxes(title_text="Z-Score (\u03c3)", row=2, col=1)
    fig.update_xaxes(title_text="Trading Date (shaded = 12-month formation window)", row=2, col=1)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    c_left, c_right = st.columns([1.0, 1.2], gap="large")
    with c_left:
        st.markdown(
            '<div class="section-kicker">Executed Trades in Window</div>', unsafe_allow_html=True
        )
        if pair_trades.empty:
            st.caption("No executed trades for this pair in the selected trading window.")
        else:
            disp_t = pair_trades[
                [
                    "entry_date",
                    "exit_date",
                    "direction",
                    "exit_reason",
                    "holding_days",
                    "entry_z",
                    "exit_z",
                    "net_pnl",
                ]
            ].copy()
            disp_t["entry_date"] = pd.to_datetime(disp_t["entry_date"]).dt.strftime("%Y-%m-%d")
            disp_t["exit_date"] = pd.to_datetime(disp_t["exit_date"]).dt.strftime("%Y-%m-%d")
            disp_t["net_pnl"] = disp_t["net_pnl"].apply(lambda x: fmt_pct(float(x), 3, signed=True))
            disp_t["entry_z"] = disp_t["entry_z"].map(lambda x: f"{float(x):+.2f}")
            disp_t["exit_z"] = disp_t["exit_z"].map(lambda x: f"{float(x):+.2f}")
            st.dataframe(disp_t, use_container_width=True, hide_index=True)

    with c_right:
        st.markdown(
            '<div class="section-kicker">Causal 8-K Filings (Clickable SEC Links)</div>',
            unsafe_allow_html=True,
        )
        if ed_sub.empty:
            st.caption("No eligible 8-K filings recorded for either leg during this window.")
        else:
            disp_f = ed_sub[
                [
                    "filing_date",
                    "usable_open_date",
                    "ticker",
                    "eligible_items",
                    "filing_score",
                    "min_sentence_score",
                    "most_negative_sentence",
                    "edgar_url",
                ]
            ].copy()
            st.dataframe(
                disp_f,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "edgar_url": st.column_config.LinkColumn(
                        "SEC EDGAR", display_text="Open filing"
                    ),
                    "filing_score": st.column_config.NumberColumn("Score", format="%+.3f"),
                    "min_sentence_score": st.column_config.NumberColumn(
                        "Min Sent.", format="%+.3f"
                    ),
                    "most_negative_sentence": st.column_config.TextColumn(
                        "Most Negative Sentence", width="large"
                    ),
                },
            )


# ---------------------------------------------------------------------------
# Tab 3: Base vs Veto vs Placebo (plus Event Study & RQ4)
# ---------------------------------------------------------------------------


def render_tab_veto_placebo(mode: str, b: dict[str, Any]) -> None:
    render_tab_header(
        "Base vs. Entry Veto vs. Matched Placebo",
        "Causal 8-K entry veto on the naive pairs book compared against 1,000 matched random-skip placebos and event-study diagnostics.",
        mode,
    )

    pl = b["placebo_json"]
    pl_reps = b["placebo_reps"]
    rq4_nv = b["rq4_json"]["primary_naive_at_1.5_0.5_3.0"]

    use_min5 = False
    if mode == "dev":
        view_choice = st.radio(
            "Placebo distribution view (dev)",
            [
                "Recorded dev run (un-widened cells; tiny-cell caveat applies)",
                "Labelled dev sensitivity (pre-registered min_cell_pool_size = 5 rule)",
            ],
            horizontal=True,
        )
        use_min5 = "min_cell_pool_size = 5" in view_choice
        if use_min5:
            pl_show = b["placebo_min5_json"]
            reps_show = b["placebo_min5_reps"]
        else:
            pl_show = pl
            reps_show = pl_reps
    else:
        pl_show = pl
        reps_show = pl_reps

    has_placebo_stats = (
        int(pl_show.get("n_vetoed_episodes", 0)) > 0
        and "paired_bootstrap_sharpe_diff" in pl_show
        and not reps_show.empty
        and "ann_sharpe" in reps_show.columns
    )
    if has_placebo_stats:
        pboot = pl_show["paired_bootstrap_sharpe_diff"]
        render_kpi_row(
            [
                (
                    "Base Naive Sharpe",
                    fmt_sharpe(float(pl_show["base_ann_sharpe"])),
                    f"{fmt_int(int(pl_show['base_n_trades']))} trades | MDD {fmt_pct(float(pl_show['base_max_drawdown']), 1)}",
                ),
                (
                    "Veto Sharpe (\u03c4 = \u22120.1)",
                    fmt_sharpe(float(pl_show["veto_ann_sharpe"])),
                    f"{fmt_int(int(pl_show['n_vetoed_episodes']))} episodes vetoed ({fmt_int(int(pl_show['veto_net_trades_removed_vs_base']))} net trades removed)",
                ),
                (
                    "Veto \u2212 Base \u0394Sharpe",
                    fmt_sharpe(float(pboot["point_estimate"])),
                    f"{fmt_ci_sharpe(float(pboot['ci_low']), float(pboot['ci_high']))} | p = {float(pboot['p_value_two_sided']):.3f}",
                ),
                (
                    "Placebo Median / p95",
                    fmt_sharpe(float(pl_show["placebo_sharpe_p50"])),
                    f"p95 = {fmt_sharpe(float(pl_show['placebo_sharpe_p95']))} | \u0394 vs. base = {fmt_sharpe(float(pl_show['placebo_mean_delta_sharpe_vs_base']))}",
                ),
            ]
        )
    else:
        nv_row = b["rq1_df"][b["rq1_df"]["rule"] == "naive"].iloc[0]
        render_kpi_row(
            [
                (
                    "Base Naive Sharpe",
                    fmt_sharpe(float(nv_row["point_ann_sharpe"])),
                    f"{fmt_int(int(nv_row['n_trades']))} trades | MDD {fmt_pct(float(nv_row['max_drawdown']), 1)}",
                ),
                ("Vetoed Episodes", "0", "Veto book identical to base naive"),
                ("Veto \u2212 Base \u0394Sharpe", "0.00", "No entries vetoed at frozen \u03c4"),
                ("Placebo Distribution", "n/a", "0 episodes to match"),
            ]
        )

    if bool(pl_show.get("underpowered_below_20_gate", False)):
        render_info_box(
            "Underpowered Diagnostic, Not Evidence",
            f"Fewer than 20 distinct episodes were vetoed ({int(pl_show['n_vetoed_episodes'])} < 20). "
            "Per the pre-registered protocol, RQ5 is classified as inconclusive and this placebo distribution is "
            "shown strictly as an underpowered diagnostic, not evidence.",
        )

    if mode == "dev":
        if not use_min5:
            render_info_box(
                "Tiny-Cell Caveat (Recorded Dev Run)",
                "In the un-widened dev run, 15 of 21 matching cells had <= 4 candidates (7 had <= 2), causing "
                "random placebos to repeatedly skip the same non-vetoed winning trades and shifting the placebo "
                "p95 (\u22120.92) below the unvetoed base (\u22120.92). The 98.3th percentile rank is a tiny-cell "
                "artifact and is NOT evidence of veto skill. Under the pre-registered min_cell_pool_size = 5 "
                "amendment (toggle above), base sits at the 58.7th percentile and veto at the 61.4th percentile "
                "(p95 = \u22120.88). Recorded dev RQ5 verdict remains inconclusive.",
            )
        else:
            render_info_box(
                "Labelled Dev Sensitivity Only (Pre-Registered min_cell_pool_size = 5 Rule)",
                "Widening any cell with fewer than 5 slot-eligible candidates centers the placebo distribution "
                "around the base strategy (base at 58.7th pct, veto at 61.4th pct, placebo p95 = \u22120.88, "
                "beats_placebo_p95 = False). Reported strictly as a sensitivity check; recorded dev RQ5 verdict "
                "remains inconclusive, and this min-5 rule governs the single held-out run.",
            )

    # Row 1: Equity curves (Base vs Veto) + Placebo Histogram
    col_eq, col_hist = st.columns([1.05, 1.0], gap="large")
    with col_eq:
        st.markdown(
            '<div class="section-kicker">Base vs. Veto Equity Curve (Naive Book)</div>',
            unsafe_allow_html=True,
        )
        d_base = b["daily_naive"]
        d_veto = b["daily_veto"]
        fig_eq = go.Figure()
        fig_eq.add_trace(
            go.Scatter(
                x=pd.to_datetime(d_base["date"]),
                y=(d_base["equity"] - 1.0) * 100.0,
                mode="lines",
                name="Base Naive (Unvetoed)",
                line={"color": PALETTE["base"], "width": 1.8},
                hovertemplate="%{x|%Y-%m-%d}<br>Base: %{y:+.2f}%<extra></extra>",
            )
        )
        fig_eq.add_trace(
            go.Scatter(
                x=pd.to_datetime(d_veto["date"]),
                y=(d_veto["equity"] - 1.0) * 100.0,
                mode="lines",
                name="Filing Veto (\u03c4 = \u22120.1)",
                line={"color": PALETTE["veto"], "width": 1.8, "dash": "dash"},
                hovertemplate="%{x|%Y-%m-%d}<br>Veto: %{y:+.2f}%<extra></extra>",
            )
        )
        fig_eq.add_hline(y=0.0, line_color="#94A3B8", line_width=1, line_dash="dot")
        apply_research_template(
            fig_eq, x_title="Trading Date", y_title="Cumulative Return (%)", height=360
        )
        st.plotly_chart(fig_eq, use_container_width=True, config={"displayModeBar": False})
        st.caption(
            "Includes T-bill interest on idle cash; Sharpe ratios are measured on returns in excess of T-bills."
        )

    with col_hist:
        st.markdown(
            '<div class="section-kicker">1,000-Repetition Matched Placebo Sharpe Distribution</div>',
            unsafe_allow_html=True,
        )
        if not has_placebo_stats:
            render_info_box(
                "No Placebo Distribution (0 Vetoed Episodes)",
                "Zero candidate entries triggered the frozen negative 8-K veto in this period, "
                "so the matched placebo distribution is empty and RQ5 is inconclusive.",
            )
        else:
            fig_h = go.Figure()
            fig_h.add_trace(
                go.Histogram(
                    x=reps_show["ann_sharpe"],
                    nbinsx=35,
                    name="Matched Placebo (1,000 reps)",
                    marker={
                        "color": PALETTE["placebo"],
                        "line": {"color": "#94A3B8", "width": 0.6},
                    },
                    hovertemplate="Sharpe bin: %{x:.3f}<br>Count: %{y}<extra></extra>",
                )
            )
            base_sr = float(pl_show["base_ann_sharpe"])
            veto_sr = float(pl_show["veto_ann_sharpe"])
            p95_sr = float(pl_show["placebo_sharpe_p95"])

            fig_h.add_vline(
                x=base_sr,
                line_color=PALETTE["base"],
                line_width=2.0,
                line_dash="dash",
            )
            fig_h.add_vline(
                x=veto_sr,
                line_color=PALETTE["veto"],
                line_width=2.2,
            )
            fig_h.add_vline(
                x=p95_sr,
                line_color=PALETTE["naive"],
                line_width=1.5,
                line_dash="dot",
            )
            # Non-overlapping staggered annotations in paper y-coordinates
            p95_xanchor = "right" if p95_sr <= base_sr else "left"
            p95_xshift = -6 if p95_xanchor == "right" else 6
            fig_h.add_annotation(
                x=base_sr,
                y=1.01,
                yref="paper",
                text=f"Base {fmt_sharpe(base_sr)}",
                showarrow=False,
                xanchor="right",
                xshift=-6,
                bgcolor="rgba(255,255,255,0.92)",
                font={"size": 11, "color": PALETTE["base"]},
            )
            fig_h.add_annotation(
                x=veto_sr,
                y=0.90,
                yref="paper",
                text=f"Veto {fmt_sharpe(veto_sr)}",
                showarrow=False,
                xanchor="left",
                xshift=6,
                bgcolor="rgba(255,255,255,0.92)",
                font={"size": 11, "color": PALETTE["veto"]},
            )
            fig_h.add_annotation(
                x=p95_sr,
                y=0.76,
                yref="paper",
                text=f"p95 {fmt_sharpe(p95_sr)}",
                showarrow=False,
                xanchor=p95_xanchor,
                xshift=p95_xshift,
                bgcolor="rgba(255,255,255,0.92)",
                font={"size": 10.5, "color": PALETTE["naive"]},
            )
            apply_research_template(
                fig_h,
                x_title="Annualized Sharpe Ratio",
                y_title="Placebo Count",
                height=360,
                hovermode="closest",
            )
            st.plotly_chart(fig_h, use_container_width=True, config={"displayModeBar": False})

    # Row 2: Event Study [-5, +20] & RQ4 Stop-Out Summary
    st.markdown(
        '<div class="section-kicker">Event Study [\u22125, +20] Around Eligible 8-K Filings</div>',
        unsafe_allow_html=True,
    )
    es_scope = st.radio(
        "Event-study scope",
        ["all_selected", "open_at_filing"],
        format_func=lambda s: (
            "All selected pairs at filing date"
            if s == "all_selected"
            else "Pairs open at filing date (|z| < 3)"
        ),
        horizontal=True,
    )
    es_p = b["es_paths"][b["es_paths"]["scope"] == es_scope]
    es_so = b["es_stopouts"][b["es_stopouts"]["scope"] == es_scope]

    col_es, col_rq4 = st.columns([1.25, 1.0], gap="large")
    with col_es:
        fig_es = go.Figure()
        group_specs = [
            ("negative", "Negative (< \u22120.1)", PALETTE["negative"], "rgba(185, 28, 28, 0.12)"),
            (
                "neutral",
                "Neutral ([\u22120.1, +0.1])",
                PALETTE["neutral"],
                "rgba(100, 116, 139, 0.12)",
            ),
            ("positive", "Positive (> +0.1)", PALETTE["positive"], "rgba(15, 118, 110, 0.12)"),
        ]
        for grp_key, grp_lbl, line_col, fill_col in group_specs:
            g = es_p[es_p["group"] == grp_key].sort_values("rel_day")
            if g.empty:
                continue
            n_f = int(g["n_filings"].iloc[0])
            x_vals = g["rel_day"].tolist()
            fig_es.add_trace(
                go.Scatter(
                    x=x_vals + x_vals[::-1],
                    y=g["ci_high_95"].tolist() + g["ci_low_95"].tolist()[::-1],
                    fill="toself",
                    fillcolor=fill_col,
                    line={"width": 0},
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig_es.add_trace(
                go.Scatter(
                    x=g["rel_day"],
                    y=g["mean_abs_z"],
                    mode="lines",
                    name=f"{grp_lbl} (n={n_f:,})",
                    line={"color": line_col, "width": 1.9},
                    hovertemplate="Day %{x:+d}<br>" + grp_lbl + ": %{y:.2f}\u03c3<extra></extra>",
                )
            )
        fig_es.add_vline(x=0, line_color="#64748B", line_width=1.2, line_dash="dash")
        apply_research_template(
            fig_es,
            x_title="Trading Days Relative to Usable 8-K Open (d = 0)",
            y_title="Mean |z| (\u03c3)",
            height=360,
        )
        st.plotly_chart(fig_es, use_container_width=True, config={"displayModeBar": False})

    with col_rq4:
        st.markdown("**Stop-Out Rates by Filing Group (95% Filing-Cluster CI)**")
        if es_so.empty:
            render_info_box("No Event-Study Observations", "No eligible 8-K events in this scope.")
        else:
            so_disp = es_so[
                ["group", "n_filings", "hit_z_stop_20d_rate", "realized_stop_out_rate"]
            ].copy()
            so_disp["20d |z|>=3 Rate"] = [
                f"{fmt_pct(float(r['hit_z_stop_20d_rate']), 1)} [{fmt_pct(float(r['hit_z_stop_20d_ci_low']), 1)}, {fmt_pct(float(r['hit_z_stop_20d_ci_high']), 1)}]"
                for _, r in es_so.iterrows()
            ]
            so_disp["Realized Stop-Out"] = [
                f"{fmt_pct(float(r['realized_stop_out_rate']), 1)} [{fmt_pct(float(r['realized_stop_out_ci_low']), 1)}, {fmt_pct(float(r['realized_stop_out_ci_high']), 1)}]"
                for _, r in es_so.iterrows()
            ]
            st.dataframe(
                so_disp[["group", "n_filings", "20d |z|>=3 Rate", "Realized Stop-Out"]].rename(
                    columns={"group": "Group", "n_filings": "Unique Filings"}
                ),
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("**RQ4 Walk-Forward Stop-Out Logistic Regression (OOS)**")
        if "oos_log_loss_baseline" not in rq4_nv:
            render_info_box(
                "RQ4 Underpowered",
                f"Walk-forward RQ4 did not produce OOS model metrics ({rq4_nv.get('reason', 'insufficient_data')}).",
            )
        else:
            rq4_tbl = pd.DataFrame(
                [
                    {
                        "Metric": "OOS Log-Loss",
                        "Price Only": fmt_num(float(rq4_nv["oos_log_loss_baseline"]), 4),
                        "Price + 8-K": fmt_num(float(rq4_nv["oos_log_loss_extended"]), 4),
                        "Diff (95% CI)": f"{fmt_num(float(rq4_nv['delta_log_loss_ext_minus_base']), 4, signed=True)} [{fmt_num(float(rq4_nv['delta_log_loss_ci_95'][0]), 4, signed=True)}, {fmt_num(float(rq4_nv['delta_log_loss_ci_95'][1]), 4, signed=True)}]",
                    },
                    {
                        "Metric": "OOS ROC-AUC",
                        "Price Only": fmt_num(float(rq4_nv["oos_auc_baseline"]), 4),
                        "Price + 8-K": fmt_num(float(rq4_nv["oos_auc_extended"]), 4),
                        "Diff (95% CI)": f"{fmt_num(float(rq4_nv['delta_auc_ext_minus_base']), 4, signed=True)} [{fmt_num(float(rq4_nv['delta_auc_ci_95'][0]), 4, signed=True)}, {fmt_num(float(rq4_nv['delta_auc_ci_95'][1]), 4, signed=True)}]",
                    },
                ]
            )
            st.dataframe(rq4_tbl, use_container_width=True, hide_index=True)

    if mode == "dev" and "veto_grid" in b:
        with st.expander(
            "Development veto threshold grid (\u03c4 in {\u22120.1 .. \u22120.5}, Option A episode disarm)"
        ):
            vg = b["veto_grid"]
            vg_nv = vg[vg["rule"] == "naive"].copy()
            vg_nv["ann_sharpe"] = vg_nv["ann_sharpe"].map(lambda x: fmt_sharpe(float(x)))
            vg_nv["max_drawdown"] = vg_nv["max_drawdown"].map(lambda x: fmt_pct(float(x), 1))
            st.dataframe(
                vg_nv[
                    [
                        "tau",
                        "n_trades",
                        "n_stop_outs",
                        "n_vetoed_episodes",
                        "n_vetoed_signal_days",
                        "meets_min_20_episodes",
                        "ann_sharpe",
                        "max_drawdown",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )


# ---------------------------------------------------------------------------
# Tab 4: NLP (Confusion Matrices, Reliability Plots, Domain Audit)
# ---------------------------------------------------------------------------


def render_tab_nlp(
    mode: str,
    nlp_sum: dict[str, Any],
    pb_df: pd.DataFrame,
    dom_df: pd.DataFrame,
    rq3_df: pd.DataFrame,
    dom_pred: pd.DataFrame,
) -> None:
    render_tab_header(
        "NLP Model Comparison and Calibration",
        "Financial PhraseBank benchmark and 180-sentence domain 8-K evaluation across M0 (TF-IDF+LR), M1 (Loughran\u2013McDonald), and M2 (calibrated BERT).",
        mode,
    )

    m2_meta = nlp_sum["models_meta"]["M2_bert_pytorch"]
    pb_m2 = pb_df[
        (pb_df["dataset"] == "phrasebank_test") & (pb_df["model"] == "M2_bert_calibrated")
    ].iloc[0]
    dom_m2_u = dom_df[
        (dom_df["weighting"] == "unweighted") & (dom_df["model"] == "M2_bert_calibrated")
    ].iloc[0]
    dom_m2_w = dom_df[
        (dom_df["weighting"] == "ipw_weighted") & (dom_df["model"] == "M2_bert_calibrated")
    ].iloc[0]

    render_kpi_row(
        [
            (
                "Selected Model (Pre-Reg.)",
                "M2 BERT",
                f"Val Macro-F1 = {float(m2_meta['val_macro_f1']):.3f} | T* = {float(m2_meta['temperature_T']):.3f}",
            ),
            (
                "PhraseBank Test (n = 518)",
                f"{float(pb_m2['macro_f1']):.3f} F1",
                f"Brier {float(pb_m2['brier']):.3f} | ECE {float(pb_m2['ece']):.3f}",
            ),
            (
                "Domain 8-K Unweighted",
                f"{float(dom_m2_u['macro_f1']):.3f} F1",
                f"Brier {float(dom_m2_u['brier']):.3f} | ECE {float(dom_m2_u['ece']):.3f}",
            ),
            (
                "Domain 8-K IPW-Weighted",
                f"{float(dom_m2_w['macro_f1']):.3f} F1",
                f"Brier {float(dom_m2_w['brier']):.3f} | ECE {float(dom_m2_w['ece']):.3f}",
            ),
            (
                "Leakage Audit (LSH >= 0.80)",
                "0",
                "0 exact & 0 near overlaps across all 4 split pairs",
            ),
        ]
    )

    render_info_box(
        "Domain Evaluation Set Provenance (180 SEC Form 8-K Sentences)",
        "All 180 sentences in the domain evaluation set were independently hand-labelled by the author "
        "(blind to ticker, sector, item code, date, and all model predictions) following the Financial "
        "PhraseBank annotation question. Because it is a single-annotator sample of 180 sentences, "
        "inter-annotator agreement cannot be measured.",
    )

    # Interactive controls for confusion matrices & reliability plots
    c_ds, c_mdl = st.columns([1.0, 1.0], gap="medium")
    split_choice = c_ds.selectbox(
        "Evaluation split",
        ["phrasebank_test", "domain_8k_unweighted", "domain_8k_ipw"],
        format_func=lambda k: {
            "phrasebank_test": "Financial PhraseBank Test (n = 518)",
            "domain_8k_unweighted": "Domain 8-K Hand-Labelled (n = 180, Unweighted)",
            "domain_8k_ipw": "Domain 8-K Hand-Labelled (n = 180, IPW-Weighted)",
        }[k],
    )
    model_choice = c_mdl.selectbox(
        "Model for confusion matrix",
        ["M2_bert_calibrated", "M0_tfidf_lr", "M1_loughran_mcdonald"],
        format_func=lambda m: {
            "M2_bert_calibrated": "M2: Fine-Tuned BERT (Temp-Scaled)",
            "M0_tfidf_lr": "M0: TF-IDF + Logistic Regression",
            "M1_loughran_mcdonald": "M1: Loughran\u2013McDonald Dictionary",
        }[m],
    )

    eval_block = nlp_sum["evaluation"][split_choice]
    col_cm, col_rel = st.columns([1.0, 1.15], gap="large")

    with col_cm:
        st.markdown(
            '<div class="section-kicker">Confusion Matrix (True vs. Predicted)</div>',
            unsafe_allow_html=True,
        )
        cm_dict = eval_block[model_choice]["confusion_matrix"]
        labels = ["negative", "neutral", "positive"]
        z_mat = [[float(cm_dict[t][p]) for p in labels] for t in labels]
        txt_mat = [
            [f"{v:.1f}" if split_choice == "domain_8k_ipw" else f"{int(round(v))}" for v in row]
            for row in z_mat
        ]

        fig_cm = go.Figure(
            data=go.Heatmap(
                z=z_mat,
                x=["Pred: Neg", "Pred: Neu", "Pred: Pos"],
                y=["True: Neg", "True: Neu", "True: Pos"],
                text=txt_mat,
                texttemplate="%{text}",
                textfont={"size": 13, "color": "#0F172A"},
                colorscale=[[0.0, "#F8FAFC"], [0.5, "#DBEAFE"], [1.0, "#60A5FA"]],
                showscale=False,
                hovertemplate="True %{y} / %{x}: %{text}<extra></extra>",
            )
        )
        apply_research_template(
            fig_cm,
            x_title="Predicted Label",
            y_title="True Label",
            height=350,
            show_legend=False,
            hovermode="closest",
        )
        fig_cm.update_yaxes(autorange="reversed", showgrid=False)
        st.plotly_chart(fig_cm, use_container_width=True, config={"displayModeBar": False})

    with col_rel:
        st.markdown(
            '<div class="section-kicker">Reliability Diagram (Before vs. After Temperature Scaling)</div>',
            unsafe_allow_html=True,
        )
        fig_rel = go.Figure()
        fig_rel.add_trace(
            go.Scatter(
                x=[0.0, 1.0],
                y=[0.0, 1.0],
                mode="lines",
                name="Perfect Calibration",
                line={"color": "#94A3B8", "width": 1.3, "dash": "dot"},
                hoverinfo="skip",
            )
        )
        rel_series = [
            ("M2_bert_uncalibrated", "M2 Uncalibrated (T = 1.00)", PALETTE["base"], "dash"),
            (
                "M2_bert_calibrated",
                f"M2 Calibrated (T* = {float(m2_meta['temperature_T']):.2f})",
                PALETTE["bh"],
                "solid",
            ),
            ("M0_tfidf_lr", "M0 TF-IDF+LR", PALETTE["by"], "dot"),
        ]
        for m_key, m_lbl, col_l, dash_l in rel_series:
            if m_key not in eval_block:
                continue
            bins = eval_block[m_key].get("ece_bins", [])
            if not bins:
                continue
            ece_val = float(eval_block[m_key]["ece"])
            fig_rel.add_trace(
                go.Scatter(
                    x=[float(bn["mean_confidence"]) for bn in bins],
                    y=[float(bn["empirical_accuracy"]) for bn in bins],
                    mode="lines+markers",
                    name=f"{m_lbl} (ECE {ece_val:.3f})",
                    line={"color": col_l, "width": 1.8, "dash": dash_l},
                    marker={"size": 6},
                    hovertemplate=m_lbl
                    + "<br>Mean conf: %{x:.3f}<br>Emp. acc: %{y:.3f}<extra></extra>",
                )
            )
        apply_research_template(
            fig_rel,
            x_title="Mean Predicted Confidence",
            y_title="Empirical Accuracy",
            height=350,
            hovermode="closest",
        )
        fig_rel.update_xaxes(range=[0.3, 1.02])
        fig_rel.update_yaxes(range=[0.3, 1.02])
        st.plotly_chart(fig_rel, use_container_width=True, config={"displayModeBar": False})

    # Summary tables: Domain metrics & RQ3 bootstrap CIs
    st.markdown(
        '<div class="section-kicker">RQ3 Paired Bootstrap Differences (B = 10,000, Domain 8-K)</div>',
        unsafe_allow_html=True,
    )
    rq3_dom = rq3_df[rq3_df["dataset"] == "domain_8k"].copy()
    rq3_disp = pd.DataFrame(
        {
            "Weighting": rq3_dom["weighting"],
            "Comparison": rq3_dom["model_a"] + " vs. " + rq3_dom["model_b"],
            "Metric": rq3_dom["metric"],
            "Diff (A \u2212 B)": rq3_dom["diff_a_minus_b"].map(
                lambda x: fmt_num(float(x), 4, signed=True)
            ),
            "95% Bootstrap CI": [
                f"[{fmt_num(float(r['ci_low_95']), 4, signed=True)}, {fmt_num(float(r['ci_high_95']), 4, signed=True)}]"
                for _, r in rq3_dom.iterrows()
            ],
            "Excludes 0": rq3_dom["excludes_zero"],
            "Verdict": rq3_dom["verdict"],
        }
    )
    st.dataframe(rq3_disp, use_container_width=True, hide_index=True)

    with st.expander(
        "Full PhraseBank test & Domain 8-K metric tables + sentence-level predictions"
    ):
        st.markdown("**Financial PhraseBank Test (`n = 518`)**")
        st.dataframe(
            pb_df[pb_df["dataset"] == "phrasebank_test"], use_container_width=True, hide_index=True
        )
        st.markdown("**Domain 8-K Hand-Labelled (`n = 180`, unweighted & IPW)**")
        st.dataframe(dom_df, use_container_width=True, hide_index=True)
        st.markdown("**Domain 8-K Disagreements (`M2_bert_calibrated` != Author Label)**")
        dis = dom_pred[dom_pred["M2_bert_calibrated_pred"] != dom_pred["label"]][
            [
                "sentence_id",
                "stratum",
                "label",
                "M2_bert_calibrated_pred",
                "M2_bert_calibrated_score",
                "sentence",
            ]
        ]
        st.dataframe(dis, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Tab 5: Robustness (Costs, Delisting, BH/BY/Naive, Energy Case Study)
# ---------------------------------------------------------------------------


def render_tab_robustness(mode: str, b: dict[str, Any]) -> None:
    render_tab_header(
        "Robustness, Sensitivity, and Survivorship Audit",
        "Transaction-cost and delisting sensitivity, selection-rule comparison across windows, and sector survivorship case study.",
        mode,
    )

    cost_df = b["cost_sens"]
    del_df = b["delist_sens"]
    wc_df = b["win_counts"]

    col_c, col_d = st.columns([1.05, 1.0], gap="large")
    with col_c:
        st.markdown(
            '<div class="section-kicker">Transaction-Cost Sensitivity (Primary BH)</div>',
            unsafe_allow_html=True,
        )
        c_sub = cost_df[cost_df["rule"] == "bh"] if "rule" in cost_df.columns else cost_df
        fig_c = go.Figure()
        fig_c.add_trace(
            go.Bar(
                x=[f"{int(x)} bp" for x in c_sub["cost_bps_per_side"]],
                y=c_sub["ann_sharpe"],
                marker_color=[
                    PALETTE["bh"] if float(x) == 10.0 else PALETTE["placebo"]
                    for x in c_sub["cost_bps_per_side"]
                ],
                text=[fmt_sharpe(float(v)) for v in c_sub["ann_sharpe"]],
                textposition="outside",
                hovertemplate="Cost %{x} per side<br>Ann. Sharpe: %{y:+.2f}<extra></extra>",
            )
        )
        fig_c.add_hline(y=0.0, line_color="#94A3B8", line_width=1)
        apply_research_template(
            fig_c,
            x_title="One-Way Slippage + Commission (bps)",
            y_title="Annualized Sharpe Ratio",
            height=320,
            show_legend=False,
            hovermode="closest",
        )
        st.plotly_chart(fig_c, use_container_width=True, config={"displayModeBar": False})

        c_disp = c_sub[
            ["cost_bps_per_side", "n_trades", "ann_sharpe", "cagr", "max_drawdown", "ann_turnover"]
        ].copy()
        c_disp["ann_sharpe"] = c_disp["ann_sharpe"].map(lambda x: fmt_sharpe(float(x)))
        c_disp["cagr"] = c_disp["cagr"].map(lambda x: fmt_pct(float(x), 2, signed=True))
        c_disp["max_drawdown"] = c_disp["max_drawdown"].map(lambda x: fmt_pct(float(x), 2))
        c_disp["ann_turnover"] = c_disp["ann_turnover"].map(lambda x: f"{float(x):.2f}x")
        c_disp = c_disp.rename(
            columns={
                "cost_bps_per_side": "Cost / Side (bps)",
                "n_trades": "Trades",
                "ann_sharpe": "Ann. Sharpe",
                "cagr": "CAGR",
                "max_drawdown": "Max Drawdown",
                "ann_turnover": "Ann. Turnover",
            }
        )
        st.dataframe(c_disp, use_container_width=True, hide_index=True)

    with col_d:
        st.markdown(
            '<div class="section-kicker">Delisting Stress Scenarios (Adverse Leg Haircuts)</div>',
            unsafe_allow_html=True,
        )
        d_sub = del_df[del_df["rule"] == "bh"] if "rule" in del_df.columns else del_df
        d_disp = d_sub[
            ["delisting_scenario", "n_trades", "n_delistings", "ann_sharpe", "cagr", "max_drawdown"]
        ].copy()
        d_disp["ann_sharpe"] = d_disp["ann_sharpe"].map(lambda x: fmt_sharpe(float(x)))
        d_disp["cagr"] = d_disp["cagr"].map(lambda x: fmt_pct(float(x), 2, signed=True))
        d_disp["max_drawdown"] = d_disp["max_drawdown"].map(lambda x: fmt_pct(float(x), 2))
        d_disp = d_disp.rename(
            columns={
                "delisting_scenario": "Scenario",
                "n_trades": "Trades",
                "n_delistings": "Delistings",
                "ann_sharpe": "Ann. Sharpe",
                "cagr": "CAGR",
                "max_drawdown": "Max Drawdown",
            }
        )
        st.dataframe(d_disp, use_container_width=True, hide_index=True)

        total_del = int(d_sub["n_delistings"].sum())
        if total_del == 0:
            render_info_box(
                "Zero Empirical Truncated Exits — Survivorship Caveat",
                "Zero open positions encountered a truncated price exit in this period, so last_price, \u221230%, "
                "and \u2212100% produce identical numbers. Yahoo Finance omits failed/acquired tickers entirely rather "
                "than truncating them; therefore these scenarios do NOT bound survivorship bias from missing-entirely "
                "stocks. Survivorship exposure is reported explicitly via the sector coverage tables below.",
            )

    # Window-by-window selection counts (Naive vs BH vs BY)
    st.markdown(
        '<div class="section-kicker">Surviving Pairs per Walk-Forward Window (Naive vs. BH vs. BY)</div>',
        unsafe_allow_html=True,
    )
    fig_w = go.Figure()
    for lbl, col_name, color in [
        ("Naive (p < 0.05)", "naive_after_filters", PALETTE["naive"]),
        ("BH (q = 0.05)", "bh_after_filters", PALETTE["bh"]),
        ("BY (q = 0.05)", "by_after_filters", PALETTE["by"]),
    ]:
        fig_w.add_trace(
            go.Bar(
                x=wc_df["window"],
                y=wc_df[col_name],
                name=lbl,
                marker_color=color,
                hovertemplate="%{x}<br>" + lbl + ": %{y} pairs<extra></extra>",
            )
        )
    fig_w.update_layout(barmode="group")
    apply_research_template(
        fig_w, x_title="Walk-Forward Window", y_title="Surviving Pairs (Post-Filter)", height=340
    )
    st.plotly_chart(fig_w, use_container_width=True, config={"displayModeBar": False})

    # Sector Survivorship & Energy Case Study
    st.markdown(
        '<div class="section-kicker">Sector Survivorship Audit and Energy Case Study (30% Rule)</div>',
        unsafe_allow_html=True,
    )
    if mode == "dev" and "cov_v11" in b and "cov_all4" in b:
        v11_by_sec = {r["sector"]: r for r in b["cov_v11"]["sector_summary"]}
        en_row = next(r for r in b["cov_all4"]["sector_summary"] if r["sector"] == "Energy")
        sec_sum = pd.DataFrame(
            [
                v11_by_sec["Utilities"],
                en_row,
                v11_by_sec["Financials_Banks"],
                v11_by_sec["Consumer_Staples"],
            ]
        )
        fig_s = go.Figure()
        fig_s.add_trace(
            go.Bar(
                x=sec_sum["sector"],
                y=sec_sum["mean_formation_window_ticker_missing_pct"],
                name="Mean Window Ticker Missing (%)",
                marker_color=[
                    PALETTE["naive"] if bool(x) else PALETTE["bh"]
                    for x in sec_sum["exceeds_30pct_drop_rule"]
                ],
                text=[
                    fmt_pct_already(float(v), 2)
                    for v in sec_sum["mean_formation_window_ticker_missing_pct"]
                ],
                textposition="outside",
            )
        )
        fig_s.add_trace(
            go.Bar(
                x=sec_sum["sector"],
                y=sec_sum["mean_formation_window_pair_missing_pct"],
                name="Mean Window Pair Missing (%)",
                marker_color=PALETTE["placebo"],
                text=[
                    fmt_pct_already(float(v), 2)
                    for v in sec_sum["mean_formation_window_pair_missing_pct"]
                ],
                textposition="outside",
            )
        )
        fig_s.add_hline(
            y=30.0,
            line_color=PALETTE["naive"],
            line_width=1.4,
            line_dash="dash",
            annotation_text="30% pre-registered drop threshold",
            annotation_position="top left",
            annotation_font={"size": 11, "color": PALETTE["naive"]},
        )
        fig_s.update_layout(barmode="group")
        apply_research_template(fig_s, x_title="Sector", y_title="Missing Rate (%)", height=340)
        st.plotly_chart(fig_s, use_container_width=True, config={"displayModeBar": False})

        render_info_box(
            "Energy Dropped at 36.36% Ticker Missing Rate (Replaced by Consumer Staples)",
            "Under the pre-registered 30% survivorship rule (frozen before computing any returns), Energy "
            "(36.36% ticker missing, 59.37% pair missing; 29 of 57 unique 2010\u20132021 entities missing entirely "
            "after Step A, including 4 retroactive post-2021 exits CTRA, HES, MRO, PXD and 25 in-period M&A or "
            "demotion exits) was dropped from primary trading and replaced by Consumer_Staples (v1.1: 17.30% "
            "ticker missing, 30.98% pair missing; Financials_Banks v1.1: 14.57% / 27.77%; Utilities: 13.69% / "
            "25.22%). Dropping high-attrition sectors likely makes results more favourable than for the broader "
            "market; conclusions apply only to the three studied sectors.",
        )
    else:
        ho_cov = pd.DataFrame(b["ho_summary"]["heldout_coverage_summary"]).rename(
            columns={
                "sector": "Sector",
                "windows": "Windows",
                "mean_formation_window_ticker_missing_pct": "Mean Ticker Missing (%)",
                "mean_formation_window_pair_missing_pct": "Mean Pair Missing (%)",
                "total_ipo_ineligible_ticker_windows": "IPO-Ineligible Ticker-Windows",
                "exceeds_30pct_drop_rule": "Exceeds 30% Rule",
            }
        )
        st.dataframe(ho_cov, use_container_width=True, hide_index=True)

    with st.expander("Rule comparison table (BH vs. BY vs. Naive)"):
        rq1_disp = b["rq1_df"][
            [
                "rule",
                "n_trades",
                "n_stop_outs",
                "point_ann_sharpe",
                "cagr",
                "ann_vol",
                "max_drawdown",
                "ann_turnover",
                "dsr_raw_72",
            ]
        ].copy()
        rq1_disp["point_ann_sharpe"] = rq1_disp["point_ann_sharpe"].map(
            lambda x: fmt_sharpe(float(x))
        )
        rq1_disp["cagr"] = rq1_disp["cagr"].map(lambda x: fmt_pct(float(x), 2, signed=True))
        rq1_disp["ann_vol"] = rq1_disp["ann_vol"].map(lambda x: fmt_pct(float(x), 2))
        rq1_disp["max_drawdown"] = rq1_disp["max_drawdown"].map(lambda x: fmt_pct(float(x), 2))
        rq1_disp["ann_turnover"] = rq1_disp["ann_turnover"].map(lambda x: f"{float(x):.2f}x")
        rq1_disp["dsr_raw_72"] = rq1_disp["dsr_raw_72"].map(lambda x: f"{float(x):.4f}")
        rq1_disp = rq1_disp.rename(
            columns={
                "rule": "Rule",
                "n_trades": "Trades",
                "n_stop_outs": "Stop-Outs",
                "point_ann_sharpe": "Ann. Sharpe",
                "cagr": "CAGR",
                "ann_vol": "Ann. Vol",
                "max_drawdown": "Max Drawdown",
                "ann_turnover": "Ann. Turnover",
                "dsr_raw_72": "DSR (N=72)",
            }
        )
        st.dataframe(rq1_disp, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Main Application Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="When Pairs Break | Quantitative Research Dashboard",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_css()

    ho_ready = heldout_available()
    col_head, col_sel = st.columns([3.8, 1.2], gap="large")
    with col_sel:
        mode_opts = ["dev", "heldout"] if ho_ready else ["dev"]
        mode = st.selectbox(
            "Evaluation Period",
            mode_opts,
            format_func=lambda m: (
                "Development (2010\u20132021)" if m == "dev" else "Held-out (2022\u20132026)"
            ),
            label_visibility="collapsed",
        )
        if not ho_ready:
            st.caption("Held-out locked until tag p2-heldout-frozen")

    with col_head:
        st.markdown(
            """
            <div class="masthead">
                <div>
                    <div class="masthead-title">When Pairs Break</div>
                    <div class="masthead-sub">
                        Walk-forward statistical arbitrage, multiple-testing correction, and SEC Form 8-K filing sentiment (saved outputs only).
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown('<div class="masthead-divider"></div>', unsafe_allow_html=True)

    bundle = _load_bundle(mode)
    nlp_sum = load_json(str(DOCS_DIR / "module_5b_nlp_summary.json"))
    pb_df = load_csv(str(DOCS_DIR / "module_5b_phrasebank_results.csv"))
    dom_df = load_csv(str(DOCS_DIR / "module_5b_domain_results.csv"))
    rq3_df = load_csv(str(DOCS_DIR / "module_5b_rq3_bootstrap_cis.csv"))
    dom_pred = load_csv(str(DOCS_DIR / "module_5b_domain_predictions.csv"))

    tabs = st.tabs(
        [
            "Overview",
            "Pair Explorer",
            "Base vs. Veto vs. Placebo",
            "NLP",
            "Robustness",
        ]
    )
    with tabs[0]:
        render_tab_overview(mode, bundle, nlp_sum, rq3_df)
    with tabs[1]:
        render_tab_pair_explorer(mode, bundle)
    with tabs[2]:
        render_tab_veto_placebo(mode, bundle)
    with tabs[3]:
        render_tab_nlp(mode, nlp_sum, pb_df, dom_df, rq3_df, dom_pred)
    with tabs[4]:
        render_tab_robustness(mode, bundle)


if __name__ == "__main__":
    main()
