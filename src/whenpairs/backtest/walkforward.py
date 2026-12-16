"""Multi-window walk-forward chaining, 36-trial MLflow grid search, and sensitivity analysis."""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd

from whenpairs.backtest.engine import (
    BacktestConfig,
    BacktestResult,
    EntryVetoFn,
    _empty_trades_df,
    _empty_vetoed_df,
    compute_last_real_obs_dates,
    run_window_backtest,
)
from whenpairs.backtest.signals import SignalAction, pair_specs_from_formation_df
from whenpairs.config import CONFIGS_DIR, REPO_ROOT, load_yaml
from whenpairs.data.calendar import WalkForwardWindow


def compute_portfolio_summary(
    daily_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    window_summaries: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute portfolio-level performance, risk, trade, and exposure diagnostics."""
    if daily_df.empty:
        return {
            "n_days": 0,
            "n_trades": 0,
            "daily_sharpe": 0.0,
            "ann_sharpe": 0.0,
            "cagr": 0.0,
            "ann_vol": 0.0,
            "max_drawdown": 0.0,
            "calmar": 0.0,
            "ann_turnover": 0.0,
            "end_equity": 1.0,
            "zero_pair_windows": len(window_summaries),
            "n_stop_outs": 0,
            "stop_out_rate": 0.0,
            "n_delistings": 0,
            "max_single_stock_abs_net_exp": 0.0,
            "mean_open_pairs": 0.0,
            "max_open_pairs_observed": 0,
        }

    n_days = int(len(daily_df))
    excess = daily_df["excess_return"].to_numpy(dtype=float)
    rets = daily_df["daily_return"].to_numpy(dtype=float)
    eq = daily_df["equity"].to_numpy(dtype=float)

    ex_std = float(np.std(excess, ddof=1)) if n_days > 1 else 0.0
    daily_sharpe = float(np.mean(excess) / ex_std) if ex_std > 0.0 else 0.0
    ann_sharpe = daily_sharpe * math.sqrt(252.0)

    ret_std = float(np.std(rets, ddof=1)) if n_days > 1 else 0.0
    ann_vol = ret_std * math.sqrt(252.0)

    end_eq = float(eq[-1])
    years = n_days / 252.0
    cagr = (end_eq ** (1.0 / years) - 1.0) if (years > 0.0 and end_eq > 0.0) else -1.0

    running_peak = np.maximum.accumulate(eq)
    drawdowns = (eq / running_peak) - 1.0
    max_dd = float(np.min(drawdowns)) if len(drawdowns) > 0 else 0.0
    calmar = (cagr / abs(max_dd)) if max_dd < 0.0 else 0.0

    ann_turnover = float(daily_df["turnover"].sum() / years) if years > 0.0 else 0.0
    n_trades = int(len(trades_df))
    n_stop_outs = int(trades_df["is_stop_out"].sum()) if n_trades > 0 else 0
    n_delistings = (
        int((trades_df["exit_reason"] == SignalAction.EXIT_DELISTED.value).sum())
        if n_trades > 0
        else 0
    )
    win_rate = float((trades_df["net_pnl"] > 0.0).mean()) if n_trades > 0 else 0.0

    return {
        "n_days": n_days,
        "n_trades": n_trades,
        "n_stop_outs": n_stop_outs,
        "stop_out_rate": float(n_stop_outs / n_trades) if n_trades > 0 else 0.0,
        "n_delistings": n_delistings,
        "win_rate": win_rate,
        "daily_sharpe": daily_sharpe,
        "ann_sharpe": ann_sharpe,
        "cagr": cagr,
        "ann_vol": ann_vol,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "ann_turnover": ann_turnover,
        "total_costs": float(daily_df["daily_costs"].sum()),
        "total_borrow": float(daily_df["daily_borrow"].sum()),
        "total_delisting_loss": float(daily_df["daily_delisting_loss"].sum()),
        "total_cash_income": float(daily_df["daily_cash_income"].sum()),
        "end_equity": end_eq,
        "zero_pair_windows": int(sum(1 for ws in window_summaries if ws.get("zero_pair_window"))),
        "max_single_stock_abs_net_exp": float(daily_df["max_single_stock_abs_net_exp"].max()),
        "mean_open_pairs": float(daily_df["n_open_pairs"].mean()),
        "max_open_pairs_observed": int(daily_df["n_open_pairs"].max()),
    }


def run_walkforward_backtest(
    formation_df: pd.DataFrame,
    windows: list[WalkForwardWindow],
    rule: str,
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    is_ffilled_df: pd.DataFrame,
    tbill_daily: pd.Series,
    spy_calendar: pd.DatetimeIndex,
    config: BacktestConfig,
    start_equity: float = 1.0,
    entry_veto_fn: EntryVetoFn | None = None,
) -> BacktestResult:
    """Chain all walk-forward trading windows sequentially, compounding equity across windows."""
    last_real_map = compute_last_real_obs_dates(close_df, is_ffilled_df)

    equity = float(start_equity)
    daily_parts: list[pd.DataFrame] = []
    trade_parts: list[pd.DataFrame] = []
    vetoed_parts: list[pd.DataFrame] = []
    win_summaries: list[dict[str, Any]] = []

    for w in windows:
        pairs = pair_specs_from_formation_df(formation_df, window_label=w.label, rule=rule)
        res = run_window_backtest(
            pairs=pairs,
            window=w,
            open_df=open_df,
            close_df=close_df,
            is_ffilled_df=is_ffilled_df,
            tbill_daily=tbill_daily,
            spy_calendar=spy_calendar,
            config=config,
            start_equity=equity,
            last_real_obs_dates=last_real_map,
            entry_veto_fn=entry_veto_fn,
        )
        equity = float(res.summary["end_equity"])
        win_summaries.append(res.summary)
        if not res.daily_df.empty:
            daily_parts.append(res.daily_df)
        if not res.trades_df.empty:
            trade_parts.append(res.trades_df)
        if not res.vetoed_signals_df.empty:
            vetoed_parts.append(res.vetoed_signals_df)

    daily_all = pd.concat(daily_parts, ignore_index=True) if daily_parts else pd.DataFrame()
    trades_all = pd.concat(trade_parts, ignore_index=True) if trade_parts else _empty_trades_df()
    vetoed_all = pd.concat(vetoed_parts, ignore_index=True) if vetoed_parts else _empty_vetoed_df()

    summary = compute_portfolio_summary(daily_all, trades_all, win_summaries)
    summary["n_vetoed_episodes"] = int(len(vetoed_all))
    summary["n_vetoed_signal_days"] = int(
        sum(int(ws.get("n_vetoed_signal_days", 0)) for ws in win_summaries)
    )
    summary["rule"] = rule
    summary["z_in"] = config.z_in
    summary["z_out"] = config.z_out
    summary["z_stop"] = config.z_stop
    summary["cost_bps_per_side"] = config.cost_bps_per_side
    summary["borrow_annual_rate"] = config.borrow_annual_rate
    summary["delisting_scenario"] = config.delisting_scenario
    summary["window_summaries"] = win_summaries

    return BacktestResult(
        daily_df=daily_all,
        trades_df=trades_all,
        vetoed_signals_df=vetoed_all,
        summary=summary,
    )


def select_primary_rule_and_grid_winner(
    grid_df: pd.DataFrame,
    primary_rule: str = "bh",
    fallback_rule: str = "naive",
    min_trades: int = 50,
) -> dict[str, Any]:
    """Apply pre-registered BH->naive fallback and highest-Sharpe grid selection.

    Pre-registered spec rules:
    - Primary selection rule is ``bh``; if ``bh`` gives fewer than ``min_trades`` (50) trades
      over the development period (across all 12 grid settings), the primary rule switches to
      ``naive``.
    - Grid selection picks the setting with the highest development Sharpe (at 10 bps/side +
      1% annual borrow) among settings with at least ``min_trades`` (50) trades, breaking ties
      by lower annualized turnover.
    """
    bh_rows = grid_df[grid_df["rule"] == primary_rule]
    bh_max_trades = int(bh_rows["n_trades"].max()) if not bh_rows.empty else 0
    bh_qual = bh_rows[bh_rows["n_trades"] >= min_trades]

    if not bh_qual.empty:
        chosen_rule = primary_rule
        fallback_triggered = False
        qual = bh_qual
    else:
        chosen_rule = fallback_rule
        fallback_triggered = True
        qual = grid_df[(grid_df["rule"] == fallback_rule) & (grid_df["n_trades"] >= min_trades)]
        if qual.empty:
            raise ValueError(
                f"Neither primary rule '{primary_rule}' nor fallback '{fallback_rule}' "
                f"achieved >= {min_trades} development trades."
            )

    best = qual.sort_values(
        by=["ann_sharpe", "ann_turnover", "z_in", "z_out", "z_stop"],
        ascending=[False, True, True, True, True],
        kind="mergesort",
    ).iloc[0]

    return {
        "pre_registered_primary_rule": primary_rule,
        "fallback_rule": fallback_rule,
        "min_dev_trades_required": int(min_trades),
        "bh_max_dev_trades_across_12_grid": bh_max_trades,
        "bh_qualifying_settings_count": int(len(bh_qual)),
        "fallback_triggered": fallback_triggered,
        "active_primary_rule": chosen_rule,
        "selected_z_in": float(best["z_in"]),
        "selected_z_out": float(best["z_out"]),
        "selected_z_stop": float(best["z_stop"]),
        "selected_n_trades": int(best["n_trades"]),
        "selected_ann_sharpe": float(best["ann_sharpe"]),
        "selected_daily_sharpe": float(best["daily_sharpe"]),
        "selected_cagr": float(best["cagr"]),
        "selected_max_drawdown": float(best["max_drawdown"]),
        "selected_ann_turnover": float(best["ann_turnover"]),
        "total_selection_trials_logged": int(len(grid_df)),
    }


def run_dev_grid_and_sensitivities(
    formation_df: pd.DataFrame,
    windows: list[WalkForwardWindow],
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    is_ffilled_df: pd.DataFrame,
    tbill_daily: pd.Series,
    spy_calendar: pd.DatetimeIndex,
    configs_dir: Path = CONFIGS_DIR,
    mlruns_dir: Path | None = None,
    experiment_name: str = "whenpairs_dev_module3",
    engine_version: str = "v1.1_time_stop_reset",
) -> dict[str, Any]:
    """Run all 12x3=36 grid selection trials in MLflow, decide primary rule, and run sensitivities.

    All 36 grid runs are tagged ``is_selection_trial=true`` (feeding DSR's ``N``).
    Cost and delisting sensitivity runs on the winning setting are tagged
    ``is_selection_trial=false`` and do NOT increment the selection trial count.
    """
    s_cfg = load_yaml("strategy.yaml", configs_dir=configs_dir)
    rules = [str(r) for r in s_cfg["cointegration"]["selection_rules"]]
    primary_rule = str(s_cfg["cointegration"]["primary_selection_rule"])
    fallback_rule = str(s_cfg["cointegration"]["primary_fallback_rule"])
    min_trades = int(s_cfg["cointegration"]["min_dev_trades_for_primary"])

    grid_cfg = s_cfg["grid"]
    z_in_list = [float(x) for x in grid_cfg["z_in"]]
    z_out_list = [float(x) for x in grid_cfg["z_out"]]
    z_stop_list = [float(x) for x in grid_cfg["z_stop"]]
    time_stop_mult = float(grid_cfg["time_stop_half_life_mult"])

    sizing_cfg = s_cfg["sizing"]
    max_open = int(sizing_cfg["max_open_pairs"])
    slot_weight = float(sizing_cfg["slot_weight"])

    exec_cfg = s_cfg["execution"]
    primary_cost = float(exec_cfg["primary_cost_bps_per_side"])
    cost_grid = [float(x) for x in exec_cfg["cost_sensitivity_bps_per_side"]]
    borrow_rate = float(exec_cfg["borrow_annual_rate"])
    delist_grid = [str(x) for x in exec_cfg["delisting_scenarios"]]

    tracking_root = mlruns_dir if mlruns_dir is not None else (REPO_ROOT / "mlruns")
    tracking_root.mkdir(parents=True, exist_ok=True)
    db_path = (tracking_root / "mlflow.db").resolve()
    mlflow.set_tracking_uri(f"sqlite:///{db_path.as_posix()}")
    mlflow.set_experiment(experiment_name)

    grid_rows: list[dict[str, Any]] = []
    cached_results: dict[tuple[str, float, float, float], BacktestResult] = {}

    for rule in rules:
        for z_in, z_out, z_stop in itertools.product(z_in_list, z_out_list, z_stop_list):
            cfg = BacktestConfig(
                z_in=z_in,
                z_out=z_out,
                z_stop=z_stop,
                time_stop_mult=time_stop_mult,
                max_open_pairs=max_open,
                slot_weight=slot_weight,
                cost_bps_per_side=primary_cost,
                borrow_annual_rate=borrow_rate,
                delisting_scenario="last_price",
            )
            res = run_walkforward_backtest(
                formation_df=formation_df,
                windows=windows,
                rule=rule,
                open_df=open_df,
                close_df=close_df,
                is_ffilled_df=is_ffilled_df,
                tbill_daily=tbill_daily,
                spy_calendar=spy_calendar,
                config=cfg,
            )
            cached_results[(rule, z_in, z_out, z_stop)] = res
            s = res.summary
            row: dict[str, Any] = {
                "rule": rule,
                "z_in": z_in,
                "z_out": z_out,
                "z_stop": z_stop,
                "n_trades": int(s["n_trades"]),
                "n_stop_outs": int(s["n_stop_outs"]),
                "stop_out_rate": float(s["stop_out_rate"]),
                "n_delistings": int(s["n_delistings"]),
                "zero_pair_windows": int(s["zero_pair_windows"]),
                "daily_sharpe": float(s["daily_sharpe"]),
                "ann_sharpe": float(s["ann_sharpe"]),
                "cagr": float(s["cagr"]),
                "ann_vol": float(s["ann_vol"]),
                "max_drawdown": float(s["max_drawdown"]),
                "calmar": float(s["calmar"]),
                "ann_turnover": float(s["ann_turnover"]),
                "end_equity": float(s["end_equity"]),
                "max_single_stock_abs_net_exp": float(s["max_single_stock_abs_net_exp"]),
                "mean_open_pairs": float(s["mean_open_pairs"]),
                "max_open_pairs_observed": int(s["max_open_pairs_observed"]),
            }
            grid_rows.append(row)

            run_name = f"grid_{rule}_zin{z_in}_zout{z_out}_zstop{z_stop}"
            with mlflow.start_run(run_name=run_name):
                mlflow.set_tags(
                    {
                        "stage": "dev_grid_selection",
                        "is_selection_trial": "true",
                        "rule": rule,
                        "engine_version": engine_version,
                    }
                )
                mlflow.log_params(
                    {
                        "rule": rule,
                        "z_in": z_in,
                        "z_out": z_out,
                        "z_stop": z_stop,
                        "cost_bps_per_side": primary_cost,
                        "borrow_annual_rate": borrow_rate,
                        "delisting_scenario": "last_price",
                    }
                )
                mlflow.log_metrics(
                    {
                        "n_trades": float(row["n_trades"]),
                        "n_stop_outs": float(row["n_stop_outs"]),
                        "daily_sharpe": float(row["daily_sharpe"]),
                        "ann_sharpe": float(row["ann_sharpe"]),
                        "cagr": float(row["cagr"]),
                        "max_drawdown": float(row["max_drawdown"]),
                        "ann_turnover": float(row["ann_turnover"]),
                        "end_equity": float(row["end_equity"]),
                        "zero_pair_windows": float(row["zero_pair_windows"]),
                        "max_single_stock_abs_net_exp": float(row["max_single_stock_abs_net_exp"]),
                    }
                )

    grid_df = pd.DataFrame(grid_rows)
    decision = select_primary_rule_and_grid_winner(
        grid_df=grid_df,
        primary_rule=primary_rule,
        fallback_rule=fallback_rule,
        min_trades=min_trades,
    )
    # Count cumulative selection trials across the MLflow experiment (36 pre-fix + 36 post-fix)
    exp = mlflow.get_experiment_by_name(experiment_name)
    assert exp is not None
    all_runs = mlflow.search_runs(experiment_ids=[exp.experiment_id])
    cum_selection_trials = (
        int((all_runs["tags.is_selection_trial"] == "true").sum())
        if (not all_runs.empty and "tags.is_selection_trial" in all_runs.columns)
        else int(len(grid_df))
    )
    decision["engine_version"] = engine_version
    decision["current_batch_selection_trials"] = int(len(grid_df))
    decision["total_selection_trials_logged"] = cum_selection_trials

    win_rule = str(decision["active_primary_rule"])
    w_zin = float(decision["selected_z_in"])
    w_zout = float(decision["selected_z_out"])
    w_zstop = float(decision["selected_z_stop"])

    # Rule comparison at winning (z_in, z_out, z_stop) across naive / bh / by
    rule_comp_rows: list[dict[str, Any]] = []
    for r in rules:
        sub = grid_df[
            (grid_df["rule"] == r)
            & (grid_df["z_in"] == w_zin)
            & (grid_df["z_out"] == w_zout)
            & (grid_df["z_stop"] == w_zstop)
        ].iloc[0]
        rule_comp_rows.append(sub.to_dict())
    rule_comp_df = pd.DataFrame(rule_comp_rows)

    # Cost sensitivity on winning rule & setting (logged separately; NOT selection trials)
    cost_rows: list[dict[str, Any]] = []
    for bps in cost_grid:
        cfg = BacktestConfig(
            z_in=w_zin,
            z_out=w_zout,
            z_stop=w_zstop,
            time_stop_mult=time_stop_mult,
            max_open_pairs=max_open,
            slot_weight=slot_weight,
            cost_bps_per_side=bps,
            borrow_annual_rate=borrow_rate,
            delisting_scenario="last_price",
        )
        res = run_walkforward_backtest(
            formation_df=formation_df,
            windows=windows,
            rule=win_rule,
            open_df=open_df,
            close_df=close_df,
            is_ffilled_df=is_ffilled_df,
            tbill_daily=tbill_daily,
            spy_calendar=spy_calendar,
            config=cfg,
        )
        s = res.summary
        cost_rows.append(
            {
                "rule": win_rule,
                "cost_bps_per_side": bps,
                "n_trades": int(s["n_trades"]),
                "daily_sharpe": float(s["daily_sharpe"]),
                "ann_sharpe": float(s["ann_sharpe"]),
                "cagr": float(s["cagr"]),
                "max_drawdown": float(s["max_drawdown"]),
                "ann_turnover": float(s["ann_turnover"]),
                "total_costs": float(s["total_costs"]),
                "end_equity": float(s["end_equity"]),
            }
        )
        with mlflow.start_run(run_name=f"sens_cost_{win_rule}_{int(bps)}bps"):
            mlflow.set_tags(
                {
                    "stage": "dev_cost_sensitivity",
                    "is_selection_trial": "false",
                    "engine_version": engine_version,
                }
            )
            mlflow.log_params(
                {
                    "rule": win_rule,
                    "z_in": w_zin,
                    "z_out": w_zout,
                    "z_stop": w_zstop,
                    "cost_bps_per_side": bps,
                }
            )
            mlflow.log_metrics(
                {
                    "ann_sharpe": float(s["ann_sharpe"]),
                    "cagr": float(s["cagr"]),
                    "max_drawdown": float(s["max_drawdown"]),
                    "end_equity": float(s["end_equity"]),
                }
            )
    cost_df = pd.DataFrame(cost_rows)

    # Delisting sensitivity on winning rule & setting (logged separately; NOT selection trials)
    delist_rows: list[dict[str, Any]] = []
    for scen in delist_grid:
        cfg = BacktestConfig(
            z_in=w_zin,
            z_out=w_zout,
            z_stop=w_zstop,
            time_stop_mult=time_stop_mult,
            max_open_pairs=max_open,
            slot_weight=slot_weight,
            cost_bps_per_side=primary_cost,
            borrow_annual_rate=borrow_rate,
            delisting_scenario=scen,
        )
        res = run_walkforward_backtest(
            formation_df=formation_df,
            windows=windows,
            rule=win_rule,
            open_df=open_df,
            close_df=close_df,
            is_ffilled_df=is_ffilled_df,
            tbill_daily=tbill_daily,
            spy_calendar=spy_calendar,
            config=cfg,
        )
        s = res.summary
        delist_rows.append(
            {
                "rule": win_rule,
                "delisting_scenario": scen,
                "n_trades": int(s["n_trades"]),
                "n_delistings": int(s["n_delistings"]),
                "total_delisting_loss": float(s["total_delisting_loss"]),
                "daily_sharpe": float(s["daily_sharpe"]),
                "ann_sharpe": float(s["ann_sharpe"]),
                "cagr": float(s["cagr"]),
                "max_drawdown": float(s["max_drawdown"]),
                "end_equity": float(s["end_equity"]),
            }
        )
        with mlflow.start_run(run_name=f"sens_delist_{win_rule}_{scen}"):
            mlflow.set_tags(
                {
                    "stage": "dev_delisting_sensitivity",
                    "is_selection_trial": "false",
                    "engine_version": engine_version,
                }
            )
            mlflow.log_params(
                {
                    "rule": win_rule,
                    "z_in": w_zin,
                    "z_out": w_zout,
                    "z_stop": w_zstop,
                    "delisting_scenario": scen,
                }
            )
            mlflow.log_metrics(
                {
                    "n_delistings": float(s["n_delistings"]),
                    "ann_sharpe": float(s["ann_sharpe"]),
                    "cagr": float(s["cagr"]),
                    "max_drawdown": float(s["max_drawdown"]),
                    "end_equity": float(s["end_equity"]),
                }
            )
    delist_df = pd.DataFrame(delist_rows)

    winner_result = cached_results[(win_rule, w_zin, w_zout, w_zstop)]
    bh_at_winner = cached_results[("bh", w_zin, w_zout, w_zstop)]
    by_at_winner = cached_results[("by", w_zin, w_zout, w_zstop)]
    naive_at_winner = cached_results[("naive", w_zin, w_zout, w_zstop)]

    return {
        "grid_df": grid_df,
        "decision": decision,
        "rule_comparison_df": rule_comp_df,
        "cost_sensitivity_df": cost_df,
        "delisting_sensitivity_df": delist_df,
        "winner_result": winner_result,
        "rule_results_at_winner": {
            "naive": naive_at_winner,
            "bh": bh_at_winner,
            "by": by_at_winner,
        },
    }
