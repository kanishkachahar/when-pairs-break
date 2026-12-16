"""RQ5: Look-ahead-free SEC 8-K entry veto hook and development tau-grid evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd

from whenpairs.backtest.engine import BacktestConfig, BacktestResult, EntryVetoFn
from whenpairs.backtest.signals import PairSpec
from whenpairs.backtest.walkforward import run_walkforward_backtest
from whenpairs.config import REPO_ROOT
from whenpairs.data.calendar import WalkForwardWindow
from whenpairs.data.universe import EntityRecord


@dataclass
class FilingVetoIndex:
    """Fast O(1) index enforcing ``usable_open_date <= signal_date`` within k trading days."""

    entity_to_cik: dict[str, str]
    cal_pos: dict[pd.Timestamp, int]
    # cik -> list of (usable_cal_idx, filing_score)
    filings_by_cik: dict[str, list[tuple[int, float]]]

    @classmethod
    def from_dataframes(
        cls,
        scored_filings_df: pd.DataFrame,
        entity_table: dict[str, EntityRecord],
        spy_calendar: pd.DatetimeIndex,
    ) -> FilingVetoIndex:
        ent_to_cik = {eid: str(meta.cik).zfill(10) for eid, meta in entity_table.items()}
        cal_pos = {pd.Timestamp(d): i for i, d in enumerate(spy_calendar)}
        by_cik: dict[str, list[tuple[int, float]]] = {}
        for row in scored_filings_df.itertuples(index=False):
            u_dt = pd.Timestamp(row.usable_open_date)
            if u_dt not in cal_pos:
                continue
            cik10 = str(row.cik).zfill(10)
            by_cik.setdefault(cik10, []).append((cal_pos[u_dt], float(row.filing_score)))
        return cls(entity_to_cik=ent_to_cik, cal_pos=cal_pos, filings_by_cik=by_cik)

    def min_filing_score_in_lookback(
        self,
        entity_a: str,
        entity_b: str,
        signal_date: pd.Timestamp,
        lookback_trading_days: int = 5,
    ) -> float | None:
        """Return min usable ``filing_score`` on either leg in ``[signal_date-k, signal_date]``."""
        sig_idx = self.cal_pos.get(pd.Timestamp(signal_date))
        if sig_idx is None:
            return None
        min_sc: float | None = None
        for ent in (entity_a, entity_b):
            cik = self.entity_to_cik.get(ent)
            if not cik:
                continue
            for u_idx, fsc in self.filings_by_cik.get(cik, ()):
                lag = sig_idx - u_idx
                if 0 <= lag <= lookback_trading_days:
                    if min_sc is None or fsc < min_sc:
                        min_sc = fsc
        return min_sc


def build_filing_veto_fn(
    veto_index: FilingVetoIndex,
    tau: float,
    lookback_trading_days: int = 5,
) -> EntryVetoFn:
    """Build ``EntryVetoFn`` returning True iff either leg has usable filing_score < ``tau``."""

    def _veto(pair: PairSpec, signal_date: pd.Timestamp) -> bool:
        min_sc = veto_index.min_filing_score_in_lookback(
            pair.entity_a,
            pair.entity_b,
            signal_date,
            lookback_trading_days=lookback_trading_days,
        )
        return (min_sc is not None) and (min_sc < tau)

    return _veto


def compute_stop_out_loss_total(trades_df: pd.DataFrame) -> float:
    """Return total net PnL across all stop-out trades (negative value = loss magnitude)."""
    if trades_df.empty:
        return 0.0
    so = trades_df[trades_df["is_stop_out"].astype(bool)]
    return float(so["net_pnl"].sum()) if not so.empty else 0.0


def run_veto_tau_grid(
    formation_df: pd.DataFrame,
    windows: list[WalkForwardWindow],
    rule: str,
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    is_ffilled_df: pd.DataFrame,
    tbill_daily: pd.Series,
    spy_calendar: pd.DatetimeIndex,
    config: BacktestConfig,
    veto_index: FilingVetoIndex,
    tau_grid: list[float],
    lookback_trading_days: int = 5,
    min_vetoed_episodes: int = 20,
    log_to_mlflow: bool = True,
    mlruns_dir: Path | None = None,
    experiment_name: str = "whenpairs_dev_module3",
) -> tuple[pd.DataFrame, dict[float, BacktestResult], dict[str, Any]]:
    """Run all tau thresholds with Option A disarm, log trials to MLflow, apply >=20 gate.

    Counts distinct vetoed episodes in the actual dynamic backtest toward ``min_vetoed_episodes``
    and records raw vetoed signal-days alongside. Never alters rules, tau, or aggregation if
    no tau meets the 20-episode gate.
    """
    if log_to_mlflow:
        tracking_root = mlruns_dir if mlruns_dir is not None else (REPO_ROOT / "mlruns")
        tracking_root.mkdir(parents=True, exist_ok=True)
        db_path = (tracking_root / "mlflow.db").resolve()
        mlflow.set_tracking_uri(f"sqlite:///{db_path.as_posix()}")
        mlflow.set_experiment(experiment_name)

    rows: list[dict[str, Any]] = []
    results_by_tau: dict[float, BacktestResult] = {}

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

    for tau in tau_grid:
        veto_fn = build_filing_veto_fn(
            veto_index=veto_index, tau=float(tau), lookback_trading_days=lookback_trading_days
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
            config=cfg_opt_a,
            entry_veto_fn=veto_fn,
        )
        results_by_tau[float(tau)] = res
        s = res.summary
        n_ep = int(s["n_vetoed_episodes"])
        n_sig_days = int(s["n_vetoed_signal_days"])
        so_pnl = compute_stop_out_loss_total(res.trades_df)

        row = {
            "rule": rule,
            "tau": float(tau),
            "n_trades": int(s["n_trades"]),
            "n_stop_outs": int(s["n_stop_outs"]),
            "stop_out_rate": float(s["stop_out_rate"]),
            "stop_out_net_pnl": so_pnl,
            "n_vetoed_episodes": n_ep,
            "n_vetoed_signal_days": n_sig_days,
            "meets_min_20_episodes": bool(n_ep >= min_vetoed_episodes),
            "daily_sharpe": float(s["daily_sharpe"]),
            "ann_sharpe": float(s["ann_sharpe"]),
            "cagr": float(s["cagr"]),
            "max_drawdown": float(s["max_drawdown"]),
            "ann_turnover": float(s["ann_turnover"]),
            "end_equity": float(s["end_equity"]),
        }
        rows.append(row)

        if log_to_mlflow:
            is_trial_tag = "true" if rule == "naive" else "false"
            with mlflow.start_run(run_name=f"veto_{rule}_tau_{tau:.1f}"):
                mlflow.set_tags(
                    {
                        "stage": "dev_veto_tau_grid",
                        "is_selection_trial": is_trial_tag,
                        "rule": rule,
                        "veto_reentry_rule": "option_a_episode_disarm",
                    }
                )
                mlflow.log_params(
                    {
                        "rule": rule,
                        "tau": float(tau),
                        "z_in": cfg_opt_a.z_in,
                        "z_out": cfg_opt_a.z_out,
                        "z_stop": cfg_opt_a.z_stop,
                        "lookback_trading_days": lookback_trading_days,
                        "enable_veto_episode_disarm": True,
                    }
                )
                mlflow.log_metrics(
                    {
                        "n_trades": float(s["n_trades"]),
                        "n_stop_outs": float(s["n_stop_outs"]),
                        "n_vetoed_episodes": float(n_ep),
                        "n_vetoed_signal_days": float(n_sig_days),
                        "ann_sharpe": float(s["ann_sharpe"]),
                        "daily_sharpe": float(s["daily_sharpe"]),
                        "max_drawdown": float(s["max_drawdown"]),
                        "stop_out_net_pnl": float(so_pnl),
                    }
                )

    grid_df = pd.DataFrame(rows)
    qual = grid_df[grid_df["meets_min_20_episodes"]]
    if not qual.empty:
        best = qual.sort_values(
            by=["ann_sharpe", "ann_turnover", "tau"],
            ascending=[False, True, False],
            kind="mergesort",
        ).iloc[0]
        selected_tau: float | None = float(best["tau"])
        underpowered = False
    else:
        selected_tau = None
        underpowered = True

    decision = {
        "rule": rule,
        "min_vetoed_episodes_required": int(min_vetoed_episodes),
        "tau_grid": [float(t) for t in tau_grid],
        "n_tau_trials": len(tau_grid),
        "qualifying_taus": [float(x) for x in qual["tau"].tolist()],
        "selected_tau": selected_tau,
        "underpowered_below_20_gate": underpowered,
        "diagnostic_tau_if_underpowered": float(tau_grid[0]) if underpowered else selected_tau,
    }
    return grid_df, results_by_tau, decision
