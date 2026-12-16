"""Strategy performance metrics and exact spec three-way outcome classification."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from whenpairs.backtest.signals import SignalAction


def compute_strategy_metrics(
    daily_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    ann_factor: int = 252,
) -> dict[str, float]:
    """Compute full strategy performance, risk, cost-drag, and trade diagnostics."""
    if daily_df.empty:
        return {
            "n_days": 0.0,
            "cagr": 0.0,
            "ann_vol": 0.0,
            "daily_sharpe": 0.0,
            "ann_sharpe": 0.0,
            "ann_sortino": 0.0,
            "max_drawdown": 0.0,
            "calmar": 0.0,
            "ann_turnover": 0.0,
            "ann_cost_drag": 0.0,
            "n_trades": 0.0,
            "hit_rate": 0.0,
            "avg_holding_days": 0.0,
            "n_stop_outs": 0.0,
            "stop_out_rate": 0.0,
            "n_delistings": 0.0,
            "end_equity": 1.0,
        }

    n_days = int(len(daily_df))
    years = n_days / float(ann_factor)
    eq = daily_df["equity"].to_numpy(dtype=float)
    rets = daily_df["daily_return"].to_numpy(dtype=float)
    excess = daily_df["excess_return"].to_numpy(dtype=float)

    end_eq = float(eq[-1])
    cagr = (end_eq ** (1.0 / years) - 1.0) if (years > 0.0 and end_eq > 0.0) else -1.0
    ann_vol = float(np.std(rets, ddof=1) * math.sqrt(ann_factor)) if n_days > 1 else 0.0

    ex_std = float(np.std(excess, ddof=1)) if n_days > 1 else 0.0
    daily_sharpe = float(np.mean(excess) / ex_std) if ex_std > 0.0 else 0.0
    ann_sharpe = daily_sharpe * math.sqrt(ann_factor)

    # Downside deviation against 0 excess return (standard Sortino denominator)
    downside_sq = np.minimum(excess, 0.0) ** 2
    downside_dev = float(math.sqrt(float(np.mean(downside_sq)))) if n_days > 0 else 0.0
    ann_sortino = (
        float((float(np.mean(excess)) / downside_dev) * math.sqrt(ann_factor))
        if downside_dev > 0.0
        else 0.0
    )

    running_peak = np.maximum.accumulate(eq)
    drawdowns = (eq / running_peak) - 1.0
    max_dd = float(np.min(drawdowns)) if len(drawdowns) > 0 else 0.0
    calmar = (cagr / abs(max_dd)) if max_dd < 0.0 else 0.0

    ann_turnover = float(daily_df["turnover"].sum() / years) if years > 0.0 else 0.0
    total_drag_dollars = float(daily_df["daily_costs"].sum() + daily_df["daily_borrow"].sum())
    mean_eq = float(np.mean(eq)) if n_days > 0 else 1.0
    ann_cost_drag = (
        (total_drag_dollars / mean_eq) / years if (years > 0.0 and mean_eq > 0.0) else 0.0
    )

    n_trades = int(len(trades_df))
    hit_rate = float((trades_df["net_pnl"] > 0.0).mean()) if n_trades > 0 else 0.0
    avg_hold = float(trades_df["holding_days"].mean()) if n_trades > 0 else 0.0
    n_stop_outs = int(trades_df["is_stop_out"].sum()) if n_trades > 0 else 0
    stop_out_rate = float(n_stop_outs / n_trades) if n_trades > 0 else 0.0
    n_delist = (
        int((trades_df["exit_reason"] == SignalAction.EXIT_DELISTED.value).sum())
        if n_trades > 0
        else 0
    )

    return {
        "n_days": float(n_days),
        "cagr": float(cagr),
        "ann_vol": float(ann_vol),
        "daily_sharpe": float(daily_sharpe),
        "ann_sharpe": float(ann_sharpe),
        "ann_sortino": float(ann_sortino),
        "max_drawdown": float(max_dd),
        "calmar": float(calmar),
        "ann_turnover": float(ann_turnover),
        "ann_cost_drag": float(ann_cost_drag),
        "n_trades": float(n_trades),
        "hit_rate": float(hit_rate),
        "avg_holding_days": float(avg_hold),
        "n_stop_outs": float(n_stop_outs),
        "stop_out_rate": float(stop_out_rate),
        "n_delistings": float(n_delist),
        "end_equity": float(end_eq),
    }


def classify_three_way_outcome(
    ci_low: float,
    ci_high: float,
    dsr: float | None = None,
    dsr_threshold: float = 0.95,
    require_dsr: bool = False,
) -> str:
    """Classify an RQ result strictly per Spec Section 2.11 verbatim decision rules.

    Verbatim rules from Development Specification v1.0 (Section 2.11, p. 15):
    - RQ1 (``require_dsr=True``): "Supported if the 95% CI lower bound is above 0 and DSR > 0.95;
      not supported if the upper bound is below 0; otherwise inconclusive"
    - RQ2 (``require_dsr=False``): "Same three-way rule on the difference" (supported if the
      95% CI lower bound is above 0; not supported if the upper bound is below 0; otherwise
      inconclusive).
    """
    if not (np.isfinite(ci_low) and np.isfinite(ci_high)):
        return "inconclusive"
    if ci_high < 0.0:
        return "not_supported"
    if ci_low > 0.0:
        if not require_dsr:
            return "supported"
        if dsr is not None and np.isfinite(dsr) and dsr > dsr_threshold:
            return "supported"
    return "inconclusive"


def summarize_metrics_table(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert a list of evaluation summary dicts into a clean DataFrame."""
    return pd.DataFrame(rows)
