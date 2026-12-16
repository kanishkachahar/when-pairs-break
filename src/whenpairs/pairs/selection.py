"""Pooled multiple-testing selection (naive/BH/BY), post-selection filters, and 1..K ranking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from whenpairs.config import CONFIGS_DIR, load_yaml
from whenpairs.data.calendar import WalkForwardWindow
from whenpairs.data.universe import EntityRecord, load_active_sectors
from whenpairs.pairs.candidates import (
    generate_within_sector_pairs,
    get_eligible_formation_entities,
    get_real_formation_close,
)
from whenpairs.pairs.coint import test_candidate_pairs
from whenpairs.pairs.hedge import fit_static_ols_hedge
from whenpairs.pairs.ou import fit_ou_half_life


def apply_selection_rules(
    pairs_df: pd.DataFrame,
    alpha: float = 0.05,
    q: float = 0.05,
) -> pd.DataFrame:
    """Apply naive, pooled BH, and pooled BY selection across all ``m`` tested pairs in a window.

    ``m`` counts every valid Engle-Granger test across all active sectors combined, BEFORE
    applying any post-selection beta or half-life filters. Cleanly handles zero selected pairs
    and empty DataFrames.
    """
    out = pairs_df.copy()
    n = len(out)
    if n == 0:
        out["pvalue_bh"] = pd.Series(dtype=float)
        out["pvalue_by"] = pd.Series(dtype=float)
        out["selected_naive"] = pd.Series(dtype=bool)
        out["selected_bh"] = pd.Series(dtype=bool)
        out["selected_by"] = pd.Series(dtype=bool)
        return out

    pvals = out["pvalue"].to_numpy(dtype=float)
    finite_mask = np.isfinite(pvals)

    pvalue_bh = np.full(n, float("nan"), dtype=float)
    pvalue_by = np.full(n, float("nan"), dtype=float)
    sel_naive = np.zeros(n, dtype=bool)
    sel_bh = np.zeros(n, dtype=bool)
    sel_by = np.zeros(n, dtype=bool)

    if int(np.sum(finite_mask)) > 0:
        valid_p = pvals[finite_mask]
        sel_naive[finite_mask] = valid_p < alpha

        rej_bh, padj_bh, _, _ = multipletests(valid_p, alpha=q, method="fdr_bh")
        rej_by, padj_by, _, _ = multipletests(valid_p, alpha=q, method="fdr_by")

        pvalue_bh[finite_mask] = padj_bh
        pvalue_by[finite_mask] = padj_by
        sel_bh[finite_mask] = rej_bh
        sel_by[finite_mask] = rej_by

    out["pvalue_bh"] = pvalue_bh
    out["pvalue_by"] = pvalue_by
    out["selected_naive"] = sel_naive
    out["selected_bh"] = sel_bh
    out["selected_by"] = sel_by
    return out


def rank_surviving_pairs(
    pairs_df: pd.DataFrame,
    selected_col: str,
    filter_col: str = "passed_all_filters",
) -> pd.Series:
    """Rank ALL surviving pairs ``1..K`` with pre-registered deterministic tie-breaking.

    Ordering (no watchlist truncation at 20; the 20-pair cap applies strictly to concurrent
    open positions at trading time in Module 3):
        1. Lowest Engle-Granger ``pvalue`` (ascending)
        2. Shorter ``half_life_days`` (ascending)
        3. Alphabetical ``(entity_a, entity_b)`` (ascending)

    Non-surviving pairs receive ``pd.NA`` (nullable ``Int64`` Series).
    """
    ranks = pd.Series(pd.NA, index=pairs_df.index, dtype="Int64")
    if pairs_df.empty:
        return ranks

    mask = pairs_df[selected_col].astype(bool) & pairs_df[filter_col].astype(bool)
    surviving = pairs_df.loc[mask]
    if surviving.empty:
        return ranks

    ordered = surviving.sort_values(
        by=["pvalue", "half_life_days", "entity_a", "entity_b"],
        ascending=[True, True, True, True],
        kind="mergesort",
    )
    ranks.loc[ordered.index] = np.arange(1, len(ordered) + 1, dtype=np.int64)
    return ranks


def run_window_pair_selection(
    window: WalkForwardWindow,
    snapshots: pd.DataFrame,
    entity_table: dict[str, EntityRecord],
    close_df: pd.DataFrame,
    is_ffilled_df: pd.DataFrame,
    spy_calendar: pd.DatetimeIndex,
    active_sectors: list[str] | None = None,
    configs_dir: Path = CONFIGS_DIR,
) -> pd.DataFrame:
    """Run full Module 2 formation pipeline for one walk-forward window (strictly look-ahead-free).

    Steps:
    1. Identify PIT eligible entities on ``window.form_end`` (<= 5 missing real formation days).
    2. Generate all within-sector pairs ``(A, B)`` in alphabetical order (``A < B``).
    3. Run Engle-Granger (A on B) on all ``m`` pairs using real formation log-prices only.
    4. Apply pooled BH, pooled BY, and naive selection across all ``m`` pairs (all active sectors).
    5. Fit static OLS hedge ratio (A on B) and AR(1)/OU half-life (consecutive real days only),
       evaluating post-selection filters (``beta in [0.2, 5.0]``, ``0 < b < 1``, ``hl in [1, 63]``).
    6. Rank all surviving pairs ``1..K`` per rule (``rank_naive``, ``rank_bh``, ``rank_by``).
    """
    u_cfg = load_yaml("universe.yaml", configs_dir=configs_dir)
    s_cfg = load_yaml("strategy.yaml", configs_dir=configs_dir)

    sectors = active_sectors if active_sectors is not None else load_active_sectors(configs_dir)
    max_missing = int(u_cfg["p2_2_coverage"]["eligibility"]["max_missing_days_in_formation"])
    alpha = float(s_cfg["cointegration"]["alpha"])
    q = float(s_cfg["cointegration"]["q"])
    beta_min = float(s_cfg["hedge_ratio"]["beta_min"])
    beta_max = float(s_cfg["hedge_ratio"]["beta_max"])
    hl_min = float(s_cfg["half_life"]["min_days"])
    hl_max = float(s_cfg["half_life"]["max_days"])

    # Strictly slice price inputs to <= form_end so trading window is never visible downstream
    w_cal = spy_calendar[(spy_calendar >= window.form_start) & (spy_calendar <= window.form_end)]
    form_close = close_df.reindex(w_cal)
    form_ffill = is_ffilled_df.reindex(w_cal)

    eligible_by_sector = get_eligible_formation_entities(
        window=window,
        snapshots=snapshots,
        entity_table=entity_table,
        close_df=form_close,
        is_ffilled_df=form_ffill,
        spy_calendar=w_cal,
        active_sectors=sectors,
        max_missing_days=max_missing,
        configs_dir=configs_dir,
    )
    candidates = generate_within_sector_pairs(eligible_by_sector)

    eg_df = test_candidate_pairs(
        candidates=candidates,
        window=window,
        close_df=form_close,
        is_ffilled_df=form_ffill,
        spy_calendar=w_cal,
    )
    sel_df = apply_selection_rules(eg_df, alpha=alpha, q=q)

    # Precompute formation real log-prices and real masks once per ticker for hedge + OU fits
    log_cache: dict[str, pd.Series] = {}
    real_cache: dict[str, pd.Series] = {}
    for pair in candidates:
        for tk in (pair.price_ticker_a, pair.price_ticker_b):
            if tk not in log_cache:
                close_s, is_real = get_real_formation_close(
                    tk,
                    window_calendar=w_cal,
                    close_df=form_close,
                    is_ffilled_df=form_ffill,
                )
                real_close = close_s.where(is_real)
                log_cache[tk] = pd.Series(
                    np.log(real_close.to_numpy(dtype=float)),
                    index=w_cal,
                    dtype=float,
                )
                real_cache[tk] = is_real

    diag_rows: list[dict[str, Any]] = []
    for row in sel_df.itertuples(index=False):
        tk_a = str(row.price_ticker_a)
        tk_b = str(row.price_ticker_b)
        log_a = log_cache[tk_a]
        log_b = log_cache[tk_b]
        both_real = real_cache[tk_a] & real_cache[tk_b]

        hedge = fit_static_ols_hedge(log_a, log_b, beta_min=beta_min, beta_max=beta_max)
        if np.isfinite(hedge.beta):
            spread_cal = log_a - hedge.beta * log_b
            ou = fit_ou_half_life(
                spread_on_calendar=spread_cal,
                is_real_obs=both_real,
                min_days=hl_min,
                max_days=hl_max,
            )
        else:
            ou = fit_ou_half_life(
                spread_on_calendar=pd.Series(float("nan"), index=w_cal, dtype=float),
                is_real_obs=pd.Series(False, index=w_cal, dtype=bool),
                min_days=hl_min,
                max_days=hl_max,
            )

        passed_all = bool(hedge.passed_beta_filter and ou.passed_b_guard and ou.passed_hl_filter)
        diag_rows.append(
            {
                "alpha": hedge.alpha,
                "beta": hedge.beta,
                "spread_mean": hedge.spread_mean,
                "spread_std": hedge.spread_std,
                "weight_a": hedge.weight_a,
                "weight_b": hedge.weight_b,
                "passed_beta_filter": hedge.passed_beta_filter,
                "ar1_a": ou.a,
                "ar1_b": ou.b,
                "theta": ou.theta,
                "half_life_days": ou.half_life_days,
                "ou_consecutive_pairs": ou.n_consecutive_pairs,
                "passed_b_guard": ou.passed_b_guard,
                "passed_hl_filter": ou.passed_hl_filter,
                "passed_all_filters": passed_all,
            }
        )

    diag_cols = [
        "alpha",
        "beta",
        "spread_mean",
        "spread_std",
        "weight_a",
        "weight_b",
        "passed_beta_filter",
        "ar1_a",
        "ar1_b",
        "theta",
        "half_life_days",
        "ou_consecutive_pairs",
        "passed_b_guard",
        "passed_hl_filter",
        "passed_all_filters",
    ]
    diag_df = pd.DataFrame(diag_rows, columns=diag_cols, index=sel_df.index)
    full = pd.concat([sel_df, diag_df], axis=1)

    full["surviving_naive"] = full["selected_naive"].astype(bool) & full[
        "passed_all_filters"
    ].astype(bool)
    full["surviving_bh"] = full["selected_bh"].astype(bool) & full["passed_all_filters"].astype(
        bool
    )
    full["surviving_by"] = full["selected_by"].astype(bool) & full["passed_all_filters"].astype(
        bool
    )

    full["rank_naive"] = rank_surviving_pairs(full, "selected_naive", "passed_all_filters")
    full["rank_bh"] = rank_surviving_pairs(full, "selected_bh", "passed_all_filters")
    full["rank_by"] = rank_surviving_pairs(full, "selected_by", "passed_all_filters")
    return full


def summarize_window_counts(
    all_windows_df: pd.DataFrame,
    windows: list[WalkForwardWindow],
    active_sectors: list[str],
) -> pd.DataFrame:
    """Build compact per-window summary table with pooled and per-sector counts."""
    summary_rows: list[dict[str, Any]] = []
    for w in windows:
        wdf = (
            all_windows_df[all_windows_df["window"] == w.label]
            if not all_windows_df.empty
            else all_windows_df
        )
        row: dict[str, Any] = {
            "window": w.label,
            "form_start": w.form_start.date().isoformat(),
            "form_end": w.form_end.date().isoformat(),
            "trade_start": w.trade_start.date().isoformat(),
            "trade_end": w.trade_end.date().isoformat(),
            "m_total": int(len(wdf)),
            "naive_selected": int(wdf["selected_naive"].sum()) if not wdf.empty else 0,
            "bh_selected": int(wdf["selected_bh"].sum()) if not wdf.empty else 0,
            "by_selected": int(wdf["selected_by"].sum()) if not wdf.empty else 0,
            "naive_after_filters": int(wdf["surviving_naive"].sum()) if not wdf.empty else 0,
            "bh_after_filters": int(wdf["surviving_bh"].sum()) if not wdf.empty else 0,
            "by_after_filters": int(wdf["surviving_by"].sum()) if not wdf.empty else 0,
        }
        for sec in active_sectors:
            sdf = wdf[wdf["sector"] == sec] if not wdf.empty else wdf
            row[f"m_{sec}"] = int(len(sdf))
            row[f"naive_sel_{sec}"] = int(sdf["selected_naive"].sum()) if not sdf.empty else 0
            row[f"bh_sel_{sec}"] = int(sdf["selected_bh"].sum()) if not sdf.empty else 0
            row[f"by_sel_{sec}"] = int(sdf["selected_by"].sum()) if not sdf.empty else 0
            row[f"naive_filt_{sec}"] = int(sdf["surviving_naive"].sum()) if not sdf.empty else 0
            row[f"bh_filt_{sec}"] = int(sdf["surviving_bh"].sum()) if not sdf.empty else 0
            row[f"by_filt_{sec}"] = int(sdf["surviving_by"].sum()) if not sdf.empty else 0
        summary_rows.append(row)
    return pd.DataFrame(summary_rows)
