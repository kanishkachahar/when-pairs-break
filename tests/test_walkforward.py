"""Unit tests for walk-forward chaining, BH->naive primary fallback, and MLflow trial counts."""

from __future__ import annotations

import math
from pathlib import Path

import mlflow
import pandas as pd

from whenpairs.backtest.engine import BacktestConfig
from whenpairs.backtest.walkforward import (
    run_dev_grid_and_sensitivities,
    run_walkforward_backtest,
    select_primary_rule_and_grid_winner,
)
from whenpairs.data.calendar import WalkForwardWindow


def test_primary_rule_fallback_and_turnover_tie_breaker() -> None:
    """BH < 50 trades triggers fallback to naive; equal Sharpe breaks tie by lower turnover."""
    # Case 1: BH has max 42 trades (< 50) -> falls back to naive; tie-break by lower turnover
    df_fallback = pd.DataFrame(
        [
            {
                "rule": "bh",
                "z_in": 1.5,
                "z_out": 0.0,
                "z_stop": 3.0,
                "n_trades": 42,
                "ann_sharpe": 1.2,
                "daily_sharpe": 0.075,
                "cagr": 0.05,
                "max_drawdown": -0.02,
                "ann_turnover": 1.0,
            },
            {
                "rule": "naive",
                "z_in": 1.5,
                "z_out": 0.0,
                "z_stop": 3.0,
                "n_trades": 120,
                "ann_sharpe": 0.80,
                "daily_sharpe": 0.05,
                "cagr": 0.04,
                "max_drawdown": -0.05,
                "ann_turnover": 8.0,
            },
            {
                "rule": "naive",
                "z_in": 2.0,
                "z_out": 0.0,
                "z_stop": 3.0,
                "n_trades": 90,
                "ann_sharpe": 0.80,
                "daily_sharpe": 0.05,
                "cagr": 0.04,
                "max_drawdown": -0.04,
                "ann_turnover": 5.0,
            },
            {
                "rule": "naive",
                "z_in": 2.5,
                "z_out": 0.0,
                "z_stop": 3.0,
                "n_trades": 30,
                "ann_sharpe": 1.50,
                "daily_sharpe": 0.09,
                "cagr": 0.06,
                "max_drawdown": -0.03,
                "ann_turnover": 2.0,
            },
        ]
    )
    dec1 = select_primary_rule_and_grid_winner(
        df_fallback, primary_rule="bh", fallback_rule="naive", min_trades=50
    )
    assert dec1["fallback_triggered"] is True
    assert dec1["active_primary_rule"] == "naive"
    assert (
        dec1["selected_z_in"] == 2.0
    )  # lower turnover (5.0 < 8.0); z_in=2.5 disqualified (<50 trades)
    assert dec1["total_selection_trials_logged"] == 4

    # Case 2: BH reaches 55 trades -> BH stays primary
    df_bh_ok = pd.DataFrame(
        [
            {
                "rule": "bh",
                "z_in": 1.5,
                "z_out": 0.0,
                "z_stop": 3.0,
                "n_trades": 55,
                "ann_sharpe": 0.65,
                "daily_sharpe": 0.041,
                "cagr": 0.03,
                "max_drawdown": -0.02,
                "ann_turnover": 1.2,
            },
            {
                "rule": "naive",
                "z_in": 2.0,
                "z_out": 0.0,
                "z_stop": 3.0,
                "n_trades": 200,
                "ann_sharpe": 1.10,
                "daily_sharpe": 0.07,
                "cagr": 0.06,
                "max_drawdown": -0.04,
                "ann_turnover": 6.0,
            },
        ]
    )
    dec2 = select_primary_rule_and_grid_winner(
        df_bh_ok, primary_rule="bh", fallback_rule="naive", min_trades=50
    )
    assert dec2["fallback_triggered"] is False
    assert dec2["active_primary_rule"] == "bh"
    assert dec2["selected_z_in"] == 1.5


def test_walkforward_compounding_and_mlflow_trial_counting(tmp_path: Path) -> None:
    """Verify multi-window compounding and MLflow tagging of 36 selection vs sensitivity runs."""
    cal = pd.bdate_range("2015-01-05", periods=20)
    w1 = WalkForwardWindow(
        "W01", cal[0] - pd.Timedelta(days=365), cal[0] - pd.Timedelta(days=1), cal[0], cal[9]
    )
    w2 = WalkForwardWindow(
        "W02", cal[10] - pd.Timedelta(days=365), cal[10] - pd.Timedelta(days=1), cal[10], cal[19]
    )

    # Alternating pattern generating trades cleanly
    a_close = [90.0 if i % 2 == 0 else 100.0 for i in range(20)]
    a_open = [100.0] + a_close[:-1]
    open_df = pd.DataFrame({"AAA": a_open, "BBB": [100.0] * 20}, index=cal)
    close_df = pd.DataFrame({"AAA": a_close, "BBB": [100.0] * 20}, index=cal)
    is_ff = pd.DataFrame(False, index=cal, columns=["AAA", "BBB"])
    tbill = pd.Series(0.0001, index=cal)

    form_df = pd.DataFrame(
        [
            {
                "window": "W01",
                "sector": "Utilities",
                "pair": "AAA/BBB",
                "entity_a": "AAA",
                "entity_b": "BBB",
                "price_ticker_a": "AAA",
                "price_ticker_b": "BBB",
                "beta": 1.0,
                "spread_mean": 0.0,
                "spread_std": 0.05,
                "weight_a": 0.5,
                "weight_b": -0.5,
                "half_life_days": 5.0,
                "pvalue": 0.001,
                "surviving_naive": True,
                "surviving_bh": False,
                "surviving_by": False,
                "rank_naive": 1,
                "rank_bh": pd.NA,
                "rank_by": pd.NA,
            },
            {
                "window": "W02",
                "sector": "Utilities",
                "pair": "AAA/BBB",
                "entity_a": "AAA",
                "entity_b": "BBB",
                "price_ticker_a": "AAA",
                "price_ticker_b": "BBB",
                "beta": 1.0,
                "spread_mean": 0.0,
                "spread_std": 0.05,
                "weight_a": 0.5,
                "weight_b": -0.5,
                "half_life_days": 5.0,
                "pvalue": 0.001,
                "surviving_naive": True,
                "surviving_bh": True,
                "surviving_by": False,
                "rank_naive": 1,
                "rank_bh": 1,
                "rank_by": pd.NA,
            },
        ]
    )

    # Check BH: W01 is a zero-pair window (pure cash), W02 trades -> compounds smoothly
    res_bh = run_walkforward_backtest(
        form_df, [w1, w2], "bh", open_df, close_df, is_ff, tbill, cal, BacktestConfig()
    )
    assert res_bh.summary["zero_pair_windows"] == 1
    assert len(res_bh.daily_df) == 20
    assert math.isclose(
        float(res_bh.daily_df.iloc[9]["equity"]),
        (1.0 + 0.0001) ** 10,
        rel_tol=1e-12,
    )

    # Verify MLflow selection trial tag counts using a temporary strategy config with min_trades=1
    tmp_cfg = tmp_path / "configs"
    tmp_cfg.mkdir()
    (tmp_cfg / "strategy.yaml").write_text(
        """
cointegration:
  selection_rules: ["naive", "bh", "by"]
  primary_selection_rule: "bh"
  primary_fallback_rule: "naive"
  min_dev_trades_for_primary: 1
grid:
  z_in: [1.5, 2.0, 2.5]
  z_out: [0.0, 0.5]
  z_stop: [3.0, 4.0]
  time_stop_half_life_mult: 2.0
sizing:
  max_open_pairs: 20
  slot_weight: 0.05
execution:
  primary_cost_bps_per_side: 10
  cost_sensitivity_bps_per_side: [0, 5, 10, 20]
  borrow_annual_rate: 0.01
  delisting_scenarios: ["last_price", -0.30, -1.00]
""",
        encoding="utf-8",
    )
    mlruns_dir = tmp_path / "mlruns"
    out = run_dev_grid_and_sensitivities(
        formation_df=form_df,
        windows=[w1, w2],
        open_df=open_df,
        close_df=close_df,
        is_ffilled_df=is_ff,
        tbill_daily=tbill,
        spy_calendar=cal,
        configs_dir=tmp_cfg,
        mlruns_dir=mlruns_dir,
        experiment_name="test_m3_trials",
    )
    assert len(out["grid_df"]) == 36
    assert out["decision"]["total_selection_trials_logged"] == 36

    mlflow.set_tracking_uri(f"sqlite:///{(mlruns_dir / 'mlflow.db').resolve().as_posix()}")
    exp = mlflow.get_experiment_by_name("test_m3_trials")
    assert exp is not None
    runs = mlflow.search_runs(experiment_ids=[exp.experiment_id])
    sel_runs = runs[runs["tags.is_selection_trial"] == "true"]
    sens_runs = runs[runs["tags.is_selection_trial"] == "false"]
    assert len(sel_runs) == 36
    assert len(sens_runs) == 7  # 4 cost + 3 delisting sensitivity runs
