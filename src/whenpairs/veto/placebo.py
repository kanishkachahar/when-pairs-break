"""RQ5: Matched placebo test (1,000 repetitions) on slot-eligible entry-attempt episodes.

Samples matched non-vetoed skips from the exact same slot-eligible entry-attempt population
that ``entry_veto_fn`` acts on in ``engine.py`` (strictly when a capital slot is projected to
be available), applies identical Option A episode disarm, and supports deterministic parallel
execution via ``np.random.SeedSequence`` + ``ProcessPoolExecutor`` (bit-for-bit identical to
serial execution).
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from whenpairs.backtest.engine import (  # noqa: E402
    BacktestConfig,
    BacktestResult,
    compute_last_real_obs_dates,
    run_window_backtest,
)
from whenpairs.backtest.signals import PairSpec, pair_specs_from_formation_df  # noqa: E402
from whenpairs.data.calendar import WalkForwardWindow  # noqa: E402
from whenpairs.eval.bootstrap import paired_block_bootstrap_sharpe_diff  # noqa: E402
from whenpairs.veto.veto import compute_stop_out_loss_total  # noqa: E402

RQ5_SPEC_DECISION_RULE_VERBATIM = (
    "Supported if the veto beats the placebo 95th percentile and the bootstrap CI excludes 0"
)
UNDERPOWERED_DIAGNOSTIC_LABEL = "underpowered diagnostic, not evidence"

# Per-worker immutable state initialized once per process for fast ProcessPoolExecutor runs
_WORKER_CTX: dict[str, Any] = {}


def _init_placebo_worker(ctx: dict[str, Any]) -> None:
    _WORKER_CTX.clear()
    _WORKER_CTX.update(ctx)


def assign_spread_vol_terciles(
    formation_df: pd.DataFrame,
    rule: str,
) -> pd.DataFrame:
    """Assign pre-trade spread-volatility tercile (0, 1, 2) per (window, sector) surviving pair."""
    surv_col = f"surviving_{rule}"
    sub = formation_df[formation_df[surv_col]].copy()
    terciles = np.zeros(len(sub), dtype=int)
    for (_w, _sec), grp in sub.groupby(["window", "sector"], sort=False):
        idx = grp.index.to_numpy()
        n = len(idx)
        if n <= 1:
            continue
        ranks = grp["spread_std"].rank(method="first").to_numpy() - 1.0
        t_vals = np.minimum(2, np.floor(3.0 * ranks / n).astype(int))
        sub.loc[idx, "_tercile"] = t_vals
    if "_tercile" not in sub.columns:
        sub["_tercile"] = terciles
    sub["spread_vol_tercile"] = sub["_tercile"].fillna(0).astype(int)
    return sub[["window", "sector", "pair", "spread_std", "spread_vol_tercile"]].drop_duplicates(
        subset=["window", "pair"], keep="first"
    )


def collect_slot_eligible_entry_candidates(
    formation_df: pd.DataFrame,
    windows: list[WalkForwardWindow],
    rule: str,
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    is_ffilled_df: pd.DataFrame,
    tbill_daily: pd.Series,
    spy_calendar: pd.DatetimeIndex,
    config: BacktestConfig,
) -> pd.DataFrame:
    """Collect the exact population of slot-eligible entry attempts evaluated by ``entry_veto_fn``.

    Uses a read-only spy ``entry_veto_fn`` that always returns ``False`` so the engine executes
    the exact unvetoed base trajectory while recording every ``(window, pair, signal_date)``
    where ``len(pending_entries) < projected_avail_slots`` holds (identical eligibility to the
    filing veto).
    """
    last_real_map = compute_last_real_obs_dates(close_df, is_ffilled_df)
    records: list[dict[str, Any]] = []
    eq = 1.0
    for w in windows:
        pairs = pair_specs_from_formation_df(formation_df, window_label=w.label, rule=rule)

        def _spy_fn(pair: PairSpec, dt: pd.Timestamp, _wl: str = w.label) -> bool:
            records.append(
                {
                    "window": _wl,
                    "sector": pair.sector,
                    "pair": pair.pair,
                    "entity_a": pair.entity_a,
                    "entity_b": pair.entity_b,
                    "signal_date": pd.Timestamp(dt),
                    "entry_month": pd.Timestamp(dt).strftime("%Y-%m"),
                    "spread_std": float(pair.spread_std),
                }
            )
            return False

        res = run_window_backtest(
            pairs=pairs,
            window=w,
            open_df=open_df,
            close_df=close_df,
            is_ffilled_df=is_ffilled_df,
            tbill_daily=tbill_daily,
            spy_calendar=spy_calendar,
            config=config,
            start_equity=eq,
            last_real_obs_dates=last_real_map,
            entry_veto_fn=_spy_fn,
        )
        eq = float(res.summary["end_equity"])

    if not records:
        return pd.DataFrame(
            columns=[
                "window",
                "sector",
                "pair",
                "entity_a",
                "entity_b",
                "signal_date",
                "entry_month",
                "spread_std",
            ]
        )
    return pd.DataFrame(records)


def _sample_matched_placebo_skips(
    vetoed_df: pd.DataFrame,
    pool_df: pd.DataFrame,
    rng: np.random.Generator,
    min_cell_pool_size: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Match each vetoed episode 1-to-1 to a non-vetoed slot-eligible candidate without replacement.

    Match hierarchy (strictly pre-trade attributes), requiring at least ``min_cell_pool_size``
    available candidates at a level before accepting it (falling back to the global remaining
    pool if fewer than ``min_cell_pool_size`` remain):
      1. Exact cell: ``(sector, entry_month, spread_vol_tercile)``
      2. Fallback 1: ``(sector, entry_month)``
      3. Fallback 2: ``(sector, window, spread_vol_tercile)``
      4. Fallback 3: ``(sector, window)``
      5. Fallback 4: any remaining non-vetoed candidate
    """
    used_indices: set[int] = set()
    chosen_rows: list[dict[str, Any]] = []
    match_stats = {
        "exact_sector_month_tercile": 0,
        "fallback_sector_month": 0,
        "fallback_sector_window_tercile": 0,
        "fallback_sector_window": 0,
        "fallback_global": 0,
    }

    pool_idx = pool_df.index.to_numpy()
    sec_arr = pool_df["sector"].to_numpy()
    mon_arr = pool_df["entry_month"].to_numpy()
    win_arr = pool_df["window"].to_numpy()
    ter_arr = pool_df["spread_vol_tercile"].to_numpy()
    min_n = max(1, int(min_cell_pool_size))

    for vrow in vetoed_df.itertuples(index=False):
        sec = str(vrow.sector)
        mon = str(vrow.entry_month)
        win = str(vrow.window)
        ter = int(vrow.spread_vol_tercile)

        avail_mask = np.array([int(i) not in used_indices for i in pool_idx], dtype=bool)
        levels = [
            ("exact_sector_month_tercile", (sec_arr == sec) & (mon_arr == mon) & (ter_arr == ter)),
            ("fallback_sector_month", (sec_arr == sec) & (mon_arr == mon)),
            (
                "fallback_sector_window_tercile",
                (sec_arr == sec) & (win_arr == win) & (ter_arr == ter),
            ),
            ("fallback_sector_window", (sec_arr == sec) & (win_arr == win)),
            ("fallback_global", np.ones(len(pool_idx), dtype=bool)),
        ]
        picked_idx: int | None = None
        for lvl_name, cond in levels:
            cands = pool_idx[avail_mask & cond]
            req = 1 if lvl_name == "fallback_global" else min_n
            if len(cands) >= req:
                picked_idx = int(rng.choice(cands))
                match_stats[lvl_name] += 1
                break
        if picked_idx is not None:
            used_indices.add(picked_idx)
            rec = pool_df.loc[picked_idx]
            chosen_rows.append(
                {
                    "window": str(rec["window"]),
                    "pair": str(rec["pair"]),
                    "signal_date": pd.Timestamp(rec["signal_date"]),
                }
            )

    return chosen_rows, match_stats


def _execute_single_skip_set(
    skips_by_win: dict[str, set[tuple[str, pd.Timestamp]]],
    ctx: dict[str, Any],
) -> dict[str, Any]:
    """Execute one placebo (or exact veto replay) skip set with window-cached Option A disarm."""
    windows: list[WalkForwardWindow] = ctx["windows"]
    pairs_by_win: dict[str, list[PairSpec]] = ctx["pairs_by_win"]
    open_df: pd.DataFrame = ctx["open_df"]
    close_df: pd.DataFrame = ctx["close_df"]
    is_ffilled_df: pd.DataFrame = ctx["is_ffilled_df"]
    tbill_daily: pd.Series = ctx["tbill_daily"]
    spy_calendar: pd.DatetimeIndex = ctx["spy_calendar"]
    cfg_opt_a: BacktestConfig = ctx["cfg_opt_a"]
    last_real_map: dict[str, pd.Timestamp] = ctx["last_real_map"]
    base_daily_by_win: dict[str, tuple[np.ndarray, np.ndarray]] = ctx["base_daily_by_win"]
    base_so_loss_unit_by_win: dict[str, float] = ctx["base_so_loss_unit_by_win"]
    base_so_cnt_by_win: dict[str, int] = ctx["base_so_cnt_by_win"]
    base_trade_cnt_by_win: dict[str, int] = ctx["base_trade_cnt_by_win"]
    base_n_trades: int = ctx["base_n_trades"]
    base_ann_sharpe: float = ctx["base_ann_sharpe"]

    eq = 1.0
    ret_parts: list[np.ndarray] = []
    exc_parts: list[np.ndarray] = []
    total_so_pnl = 0.0
    total_so_cnt = 0
    total_trades = 0
    realized_skips = 0

    for w in windows:
        wl = w.label
        if wl in skips_by_win:
            skip_set = skips_by_win[wl]

            def _placebo_veto(
                pair: PairSpec,
                dt: pd.Timestamp,
                _ss: set[tuple[str, pd.Timestamp]] = skip_set,
            ) -> bool:
                return (pair.pair, dt) in _ss

            w_res = run_window_backtest(
                pairs=pairs_by_win[wl],
                window=w,
                open_df=open_df,
                close_df=close_df,
                is_ffilled_df=is_ffilled_df,
                tbill_daily=tbill_daily,
                spy_calendar=spy_calendar,
                config=cfg_opt_a,
                start_equity=eq,
                last_real_obs_dates=last_real_map,
                entry_veto_fn=_placebo_veto,
            )
            r_vec = w_res.daily_df["daily_return"].to_numpy(dtype=float)
            e_vec = w_res.daily_df["excess_return"].to_numpy(dtype=float)
            total_so_pnl += compute_stop_out_loss_total(w_res.trades_df)
            total_so_cnt += int(w_res.summary["n_stop_outs"])
            total_trades += int(w_res.summary["n_trades"])
            realized_skips += int(w_res.summary["n_vetoed"])
            eq = float(w_res.summary["end_equity"])
        else:
            r_vec, e_vec = base_daily_by_win[wl]
            total_so_pnl += base_so_loss_unit_by_win[wl] * eq
            total_so_cnt += base_so_cnt_by_win[wl]
            total_trades += base_trade_cnt_by_win[wl]
            eq = float(eq * np.prod(1.0 + r_vec))

        ret_parts.append(r_vec)
        exc_parts.append(e_vec)

    all_ret = np.concatenate(ret_parts)
    all_exc = np.concatenate(exc_parts)
    eq_curve = np.cumprod(1.0 + all_ret)
    peak = np.maximum.accumulate(eq_curve)
    max_dd = float(np.min(eq_curve / peak - 1.0))
    ex_std = float(np.std(all_exc, ddof=1))
    ann_sr = float((np.mean(all_exc) / ex_std) * math.sqrt(252.0)) if ex_std > 0.0 else 0.0

    return {
        "realized_skips": realized_skips,
        "n_trades": total_trades,
        "net_trades_removed_vs_base": base_n_trades - total_trades,
        "ann_sharpe": ann_sr,
        "delta_sharpe_vs_base": ann_sr - base_ann_sharpe,
        "max_drawdown": max_dd,
        "stop_out_net_pnl": total_so_pnl,
        "n_stop_outs": total_so_cnt,
        "end_equity": eq,
    }


def _run_placebo_rep_task(
    task: tuple[int, list[dict[str, Any]], dict[str, int]],
) -> tuple[dict[str, Any], dict[str, int]]:
    """Worker entrypoint for one pre-sampled placebo repetition (uses process-local ctx)."""
    rep, skips, m_stats = task
    skips_by_win: dict[str, set[tuple[str, pd.Timestamp]]] = {}
    for sk in skips:
        skips_by_win.setdefault(sk["window"], set()).add((sk["pair"], sk["signal_date"]))
    metrics = _execute_single_skip_set(skips_by_win, _WORKER_CTX)
    row = {"rep": rep, "target_skips": len(skips), **metrics}
    return row, m_stats


def _compute_cell_pool_diagnostics(
    vetoed_m: pd.DataFrame,
    pool_df: pd.DataFrame,
    min_cell_pool_size: int = 1,
) -> dict[str, Any]:
    """Summarize effective candidate pool sizes per vetoed episode under ``min_cell_pool_size``."""
    sizes: list[int] = []
    min_n = max(1, int(min_cell_pool_size))
    for vrow in vetoed_m.itertuples(index=False):
        sec = str(vrow.sector)
        mon = str(vrow.entry_month)
        win = str(vrow.window)
        ter = int(vrow.spread_vol_tercile)
        levels = [
            pool_df[
                (pool_df["sector"] == sec)
                & (pool_df["entry_month"] == mon)
                & (pool_df["spread_vol_tercile"] == ter)
            ],
            pool_df[(pool_df["sector"] == sec) & (pool_df["entry_month"] == mon)],
            pool_df[
                (pool_df["sector"] == sec)
                & (pool_df["window"] == win)
                & (pool_df["spread_vol_tercile"] == ter)
            ],
            pool_df[(pool_df["sector"] == sec) & (pool_df["window"] == win)],
            pool_df,
        ]
        eff_n = len(pool_df)
        for idx_l, sub_l in enumerate(levels):
            req = 1 if idx_l == len(levels) - 1 else min_n
            if len(sub_l) >= req:
                eff_n = int(len(sub_l))
                break
        sizes.append(eff_n)
    arr = np.array(sizes, dtype=float) if sizes else np.array([0.0])
    return {
        "min_cell_pool_size_rule": min_n,
        "n_cells": len(sizes),
        "min_pool_n": int(arr.min()),
        "p25_pool_n": float(np.quantile(arr, 0.25)),
        "median_pool_n": float(np.median(arr)),
        "max_pool_n": int(arr.max()),
        "n_cells_pool_le_2": int(np.sum(arr <= 2)),
        "n_cells_pool_le_4": int(np.sum(arr <= 4)),
    }


PLACEBO_REP_COLUMNS: tuple[str, ...] = (
    "rep",
    "target_skips",
    "realized_skips",
    "n_trades",
    "net_trades_removed_vs_base",
    "ann_sharpe",
    "delta_sharpe_vs_base",
    "max_drawdown",
    "stop_out_net_pnl",
    "n_stop_outs",
    "end_equity",
)


def run_matched_placebo(
    base_result: BacktestResult,
    veto_result: BacktestResult,
    formation_df: pd.DataFrame,
    windows: list[WalkForwardWindow],
    rule: str,
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    is_ffilled_df: pd.DataFrame,
    tbill_daily: pd.Series,
    spy_calendar: pd.DatetimeIndex,
    config: BacktestConfig,
    n_reps: int = 1000,
    bootstrap_resamples: int = 10000,
    bootstrap_block_len: int = 20,
    seed: int = 42,
    underpowered_below_20_gate: bool = False,
    n_workers: int = 1,
    min_cell_pool_size: int = 1,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run matched placebos on slot-eligible entry-attempt episodes with Option A disarm.

    Uses independent child seeds from ``np.random.SeedSequence(seed).spawn(n_reps)`` so
    ``n_workers > 1`` (ProcessPoolExecutor) produces bit-for-bit identical results to
    ``n_workers == 1`` (serial).
    """
    vetoed_df = veto_result.vetoed_signals_df.copy()
    if vetoed_df.empty:
        return {
            "n_vetoed_episodes": 0,
            "n_reps": 0,
            "underpowered_below_20_gate": True,
            "diagnostic_label": UNDERPOWERED_DIAGNOSTIC_LABEL,
            "verdict": "inconclusive",
            "reason": "zero_vetoed_episodes",
            "spec_decision_rule_verbatim": RQ5_SPEC_DECISION_RULE_VERBATIM,
        }, pd.DataFrame(columns=list(PLACEBO_REP_COLUMNS))

    cfg_opt_a = BacktestConfig(
        z_in=config.z_in,
        z_out=config.z_out,
        z_stop=config.z_stop,
        time_stop_mult=config.time_stop_mult,
        max_open_pairs=config.max_open_pairs,
        slot_weight=config.slot_weight,
        cost_bps_per_side=config.cost_bps_per_side,
        borrow_annual_rate=config.borrow_annual_rate,
        delisting_scenario=config.delisting_scenario,
        enable_time_stop_reset=True,
        enable_veto_episode_disarm=True,
    )

    # Extract exact slot-eligible candidate entry-attempt population (same eligibility as veto)
    cand_df = collect_slot_eligible_entry_candidates(
        formation_df=formation_df,
        windows=windows,
        rule=rule,
        open_df=open_df,
        close_df=close_df,
        is_ffilled_df=is_ffilled_df,
        tbill_daily=tbill_daily,
        spy_calendar=spy_calendar,
        config=cfg_opt_a,
    )

    tercile_df = assign_spread_vol_terciles(formation_df, rule=rule)
    vetoed_m = vetoed_df.merge(
        tercile_df[["window", "pair", "spread_vol_tercile"]],
        on=["window", "pair"],
        how="left",
    )
    vetoed_m["spread_vol_tercile"] = vetoed_m["spread_vol_tercile"].fillna(0).astype(int)
    vetoed_m["entry_month"] = pd.to_datetime(vetoed_m["signal_date"]).dt.strftime("%Y-%m")

    veto_keys = {
        (str(r.window), str(r.pair), pd.Timestamp(r.signal_date))
        for r in vetoed_m.itertuples(index=False)
    }

    cand_m = cand_df.merge(
        tercile_df[["window", "pair", "spread_vol_tercile"]],
        on=["window", "pair"],
        how="left",
    )
    cand_m["spread_vol_tercile"] = cand_m["spread_vol_tercile"].fillna(0).astype(int)

    is_not_vetoed = [
        (str(r.window), str(r.pair), pd.Timestamp(r.signal_date)) not in veto_keys
        for r in cand_m.itertuples(index=False)
    ]
    pool_df = cand_m[is_not_vetoed].reset_index(drop=True)
    cell_pool_diag = _compute_cell_pool_diagnostics(
        vetoed_m, pool_df, min_cell_pool_size=min_cell_pool_size
    )

    # Pre-cache base per-window daily returns, trade counts, stop-out PnLs, and pair lists
    last_real_map = compute_last_real_obs_dates(close_df, is_ffilled_df)
    pairs_by_win: dict[str, list[PairSpec]] = {
        w.label: pair_specs_from_formation_df(formation_df, window_label=w.label, rule=rule)
        for w in windows
    }
    base_daily_by_win: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    base_so_loss_unit_by_win: dict[str, float] = {}
    base_so_cnt_by_win: dict[str, int] = {}
    base_trade_cnt_by_win: dict[str, int] = {}
    base_start_eq_by_win: dict[str, float] = {}

    for ws in base_result.summary["window_summaries"]:
        wl = str(ws["window"])
        base_start_eq_by_win[wl] = float(ws["start_equity"])

    for wl, grp in base_result.daily_df.groupby("window", sort=False):
        base_daily_by_win[str(wl)] = (
            grp["daily_return"].to_numpy(dtype=float),
            grp["excess_return"].to_numpy(dtype=float),
        )

    base_trades = base_result.trades_df
    base_n_trades = int(base_result.summary["n_trades"])
    base_sr = float(base_result.summary["ann_sharpe"])

    for w in windows:
        wl = w.label
        w_tr = base_trades[base_trades["window"] == wl] if not base_trades.empty else base_trades
        st_eq = base_start_eq_by_win.get(wl, 1.0)
        so_pnl = compute_stop_out_loss_total(w_tr)
        base_so_loss_unit_by_win[wl] = so_pnl / st_eq if st_eq > 0.0 else 0.0
        base_so_cnt_by_win[wl] = int(w_tr["is_stop_out"].sum()) if not w_tr.empty else 0
        base_trade_cnt_by_win[wl] = int(len(w_tr))

    # Trim DataFrames to only tickers actually used across pairs (smaller IPC for workers)
    used_tks = sorted(
        {p.price_ticker_a for ps in pairs_by_win.values() for p in ps}
        | {p.price_ticker_b for ps in pairs_by_win.values() for p in ps}
    )
    open_sub = open_df[[c for c in used_tks if c in open_df.columns]]
    close_sub = close_df[[c for c in used_tks if c in close_df.columns]]
    ff_sub = is_ffilled_df[[c for c in used_tks if c in is_ffilled_df.columns]]

    ctx: dict[str, Any] = {
        "windows": windows,
        "pairs_by_win": pairs_by_win,
        "open_df": open_sub,
        "close_df": close_sub,
        "is_ffilled_df": ff_sub,
        "tbill_daily": tbill_daily,
        "spy_calendar": spy_calendar,
        "cfg_opt_a": cfg_opt_a,
        "last_real_map": last_real_map,
        "base_daily_by_win": base_daily_by_win,
        "base_so_loss_unit_by_win": base_so_loss_unit_by_win,
        "base_so_cnt_by_win": base_so_cnt_by_win,
        "base_trade_cnt_by_win": base_trade_cnt_by_win,
        "base_n_trades": base_n_trades,
        "base_ann_sharpe": base_sr,
    }

    # Pre-sample all n_reps skip sets with deterministic child seeds (serial & parallel identical!)
    child_seeds = np.random.SeedSequence(seed).spawn(n_reps)
    tasks: list[tuple[int, list[dict[str, Any]], dict[str, int]]] = []
    for rep in range(n_reps):
        rng_rep = np.random.default_rng(child_seeds[rep])
        skips, m_stats = _sample_matched_placebo_skips(
            vetoed_m, pool_df, rng_rep, min_cell_pool_size=min_cell_pool_size
        )
        tasks.append((rep, skips, m_stats))

    agg_match_stats = {
        "exact_sector_month_tercile": 0,
        "fallback_sector_month": 0,
        "fallback_sector_window_tercile": 0,
        "fallback_sector_window": 0,
        "fallback_global": 0,
    }

    eff_workers = max(1, int(n_workers))
    if eff_workers == 1 or n_reps <= 1:
        _init_placebo_worker(ctx)
        results = [_run_placebo_rep_task(t) for t in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=eff_workers,
            initializer=_init_placebo_worker,
            initargs=(ctx,),
        ) as pool:
            results = list(
                pool.map(
                    _run_placebo_rep_task, tasks, chunksize=max(1, n_reps // (eff_workers * 4))
                )
            )

    rep_rows: list[dict[str, Any]] = []
    for row, m_stats in results:
        rep_rows.append(row)
        for k, v in m_stats.items():
            agg_match_stats[k] += v

    placebo_df = pd.DataFrame(rep_rows).sort_values("rep").reset_index(drop=True)

    veto_sr = float(veto_result.summary["ann_sharpe"])
    veto_mdd = float(veto_result.summary["max_drawdown"])
    base_mdd = float(base_result.summary["max_drawdown"])
    veto_so_pnl = compute_stop_out_loss_total(veto_result.trades_df)
    base_so_pnl = compute_stop_out_loss_total(base_result.trades_df)
    veto_n_trades = int(veto_result.summary["n_trades"])

    p_sr = placebo_df["ann_sharpe"].to_numpy(dtype=float)
    p_mdd = placebo_df["max_drawdown"].to_numpy(dtype=float)
    p_so = placebo_df["stop_out_net_pnl"].to_numpy(dtype=float)

    sr_p95 = float(np.quantile(p_sr, 0.95))
    sr_rank_pct = float(100.0 * np.mean(p_sr < veto_sr))
    base_rank_pct = float(100.0 * np.mean(p_sr < base_sr))
    mdd_rank_pct = float(100.0 * np.mean(p_mdd < veto_mdd))
    so_rank_pct = float(100.0 * np.mean(p_so < veto_so_pnl))
    beats_p95 = bool(veto_sr > sr_p95)

    paired_boot_res = paired_block_bootstrap_sharpe_diff(
        excess_a=veto_result.daily_df["excess_return"].to_numpy(dtype=float),
        excess_b=base_result.daily_df["excess_return"].to_numpy(dtype=float),
        block_len=float(bootstrap_block_len),
        n_resamples=bootstrap_resamples,
        seed=seed,
    )
    paired_boot = asdict(paired_boot_res)
    ci_lo = float(paired_boot_res.ci_low)
    ci_hi = float(paired_boot_res.ci_high)
    ci_excludes_zero_pos = bool(ci_lo > 0.0)
    ci_excludes_zero_neg = bool(ci_hi < 0.0)

    if underpowered_below_20_gate:
        verdict = "inconclusive"
        reason = "fewer_than_20_distinct_vetoed_episodes_in_dynamic_backtest"
    elif beats_p95 and ci_excludes_zero_pos:
        verdict = "supported"
        reason = "veto_beats_placebo_95th_percentile_and_bootstrap_ci_excludes_zero"
    elif ci_excludes_zero_neg:
        verdict = "not_supported"
        reason = "bootstrap_ci_strictly_below_zero"
    else:
        verdict = "inconclusive"
        reason = "does_not_meet_both_placebo_p95_and_ci_gt_zero_criteria"

    total_matches = max(1, sum(agg_match_stats.values()))
    summary = {
        "rule": rule,
        "candidate_population_size": int(len(cand_df)),
        "base_n_trades": base_n_trades,
        "veto_n_trades": veto_n_trades,
        "veto_net_trades_removed_vs_base": base_n_trades - veto_n_trades,
        "n_vetoed_episodes": int(len(vetoed_m)),
        "n_vetoed_signal_days": int(veto_result.summary.get("n_vetoed_signal_days", len(vetoed_m))),
        "n_reps": int(n_reps),
        "n_workers": eff_workers,
        "mean_realized_placebo_skips": float(placebo_df["realized_skips"].mean()),
        "placebo_mean_n_trades": float(placebo_df["n_trades"].mean()),
        "placebo_mean_net_trades_removed_vs_base": float(
            placebo_df["net_trades_removed_vs_base"].mean()
        ),
        "placebo_median_net_trades_removed_vs_base": float(
            placebo_df["net_trades_removed_vs_base"].median()
        ),
        "underpowered_below_20_gate": bool(underpowered_below_20_gate),
        "diagnostic_label": (
            UNDERPOWERED_DIAGNOSTIC_LABEL if underpowered_below_20_gate else "primary_powered_test"
        ),
        "base_ann_sharpe": base_sr,
        "veto_ann_sharpe": veto_sr,
        "sharpe_diff_veto_minus_base": veto_sr - base_sr,
        "placebo_mean_delta_sharpe_vs_base": float(np.mean(p_sr) - base_sr),
        "paired_bootstrap_sharpe_diff": paired_boot,
        "placebo_sharpe_mean": float(np.mean(p_sr)),
        "placebo_sharpe_p05": float(np.quantile(p_sr, 0.05)),
        "placebo_sharpe_p50": float(np.quantile(p_sr, 0.50)),
        "placebo_sharpe_p95": sr_p95,
        "base_sharpe_placebo_percentile": base_rank_pct,
        "veto_sharpe_placebo_percentile": sr_rank_pct,
        "min_cell_pool_size": int(min_cell_pool_size),
        "beats_placebo_p95": beats_p95,
        "base_max_drawdown": base_mdd,
        "veto_max_drawdown": veto_mdd,
        "placebo_mdd_p50": float(np.quantile(p_mdd, 0.50)),
        "placebo_mdd_p95": float(np.quantile(p_mdd, 0.95)),
        "veto_mdd_placebo_percentile": mdd_rank_pct,
        "base_stop_out_net_pnl": base_so_pnl,
        "veto_stop_out_net_pnl": veto_so_pnl,
        "placebo_stop_out_pnl_p50": float(np.quantile(p_so, 0.50)),
        "placebo_stop_out_pnl_p95": float(np.quantile(p_so, 0.95)),
        "veto_stop_out_pnl_placebo_percentile": so_rank_pct,
        "cell_match_rates": {k: round(v / total_matches, 4) for k, v in agg_match_stats.items()},
        "cell_pool_size_diagnostics": cell_pool_diag,
        "verdict": verdict,
        "reason": reason,
        "spec_decision_rule_verbatim": RQ5_SPEC_DECISION_RULE_VERBATIM,
    }
    return summary, placebo_df


def replay_exact_veto_skips_through_placebo_engine(
    base_result: BacktestResult,
    veto_result: BacktestResult,
    formation_df: pd.DataFrame,
    windows: list[WalkForwardWindow],
    rule: str,
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    is_ffilled_df: pd.DataFrame,
    tbill_daily: pd.Series,
    spy_calendar: pd.DatetimeIndex,
    config: BacktestConfig,
) -> dict[str, Any]:
    """Replay the veto's exact ``(window, pair, signal_date)`` skips through the placebo engine.

    Used by unit tests to prove the placebo's window-cached Option A engine reproduces the
    filing veto backtest bit-for-bit when given the exact same signal episodes.
    """
    cfg_opt_a = BacktestConfig(
        z_in=config.z_in,
        z_out=config.z_out,
        z_stop=config.z_stop,
        time_stop_mult=config.time_stop_mult,
        max_open_pairs=config.max_open_pairs,
        slot_weight=config.slot_weight,
        cost_bps_per_side=config.cost_bps_per_side,
        borrow_annual_rate=config.borrow_annual_rate,
        delisting_scenario=config.delisting_scenario,
        enable_time_stop_reset=True,
        enable_veto_episode_disarm=True,
    )
    last_real_map = compute_last_real_obs_dates(close_df, is_ffilled_df)
    pairs_by_win = {
        w.label: pair_specs_from_formation_df(formation_df, window_label=w.label, rule=rule)
        for w in windows
    }
    base_daily_by_win = {
        str(wl): (
            grp["daily_return"].to_numpy(dtype=float),
            grp["excess_return"].to_numpy(dtype=float),
        )
        for wl, grp in base_result.daily_df.groupby("window", sort=False)
    }
    base_start_eq = {
        str(ws["window"]): float(ws["start_equity"])
        for ws in base_result.summary["window_summaries"]
    }
    base_trades = base_result.trades_df
    base_so_unit = {}
    base_so_cnt = {}
    base_tr_cnt = {}
    for w in windows:
        wl = w.label
        w_tr = base_trades[base_trades["window"] == wl] if not base_trades.empty else base_trades
        st_eq = base_start_eq.get(wl, 1.0)
        base_so_unit[wl] = compute_stop_out_loss_total(w_tr) / st_eq if st_eq > 0.0 else 0.0
        base_so_cnt[wl] = int(w_tr["is_stop_out"].sum()) if not w_tr.empty else 0
        base_tr_cnt[wl] = int(len(w_tr))

    ctx: dict[str, Any] = {
        "windows": windows,
        "pairs_by_win": pairs_by_win,
        "open_df": open_df,
        "close_df": close_df,
        "is_ffilled_df": is_ffilled_df,
        "tbill_daily": tbill_daily,
        "spy_calendar": spy_calendar,
        "cfg_opt_a": cfg_opt_a,
        "last_real_map": last_real_map,
        "base_daily_by_win": base_daily_by_win,
        "base_so_loss_unit_by_win": base_so_unit,
        "base_so_cnt_by_win": base_so_cnt,
        "base_trade_cnt_by_win": base_tr_cnt,
        "base_n_trades": int(base_result.summary["n_trades"]),
        "base_ann_sharpe": float(base_result.summary["ann_sharpe"]),
    }

    skips_by_win: dict[str, set[tuple[str, pd.Timestamp]]] = {}
    for r in veto_result.vetoed_signals_df.itertuples(index=False):
        skips_by_win.setdefault(str(r.window), set()).add(
            (str(r.pair), pd.Timestamp(r.signal_date))
        )
    return _execute_single_skip_set(skips_by_win, ctx)


def default_placebo_workers() -> int:
    """Return sensible bounded worker count for ProcessPoolExecutor on local CPU."""
    return max(1, min(8, (os.cpu_count() or 2) - 1))


def save_placebo_distribution_plot(
    placebo_df: pd.DataFrame,
    summary: dict[str, Any],
    out_path: Path,
    title: str | None = None,
) -> Path:
    """Save histogram of 1,000 matched placebo Sharpes with base, veto, and p95 markers."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    p_sr = placebo_df["ann_sharpe"].to_numpy(dtype=float)

    ax.hist(
        p_sr,
        bins=35,
        color="#94a3b8",
        edgecolor="#475569",
        alpha=0.80,
        label="Matched placebos (1,000)",
    )
    ax.axvline(
        float(summary["base_ann_sharpe"]),
        color="#334155",
        linestyle=":",
        linewidth=2.0,
        label=f"Base naive ({summary['base_ann_sharpe']:.3f})",
    )
    ax.axvline(
        float(summary["placebo_sharpe_p95"]),
        color="#d97706",
        linestyle="--",
        linewidth=2.0,
        label=f"Placebo 95th pct ({summary['placebo_sharpe_p95']:.3f})",
    )
    ax.axvline(
        float(summary["veto_ann_sharpe"]),
        color="#2563eb",
        linewidth=2.4,
        label=(
            f"Filing veto ({summary['veto_ann_sharpe']:.3f}, "
            f"rank {summary['veto_sharpe_placebo_percentile']:.1f}%)"
        ),
    )

    plot_title = title or "RQ5 Matched Placebo Distribution (1,000 Repetitions, Dev)"
    if summary.get("underpowered_below_20_gate"):
        plot_title += f"\n[{UNDERPOWERED_DIAGNOSTIC_LABEL.upper()}]"
    ax.set_title(plot_title, fontsize=11)
    ax.set_xlabel("Annualised Sharpe Ratio")
    ax.set_ylabel("Count")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path
