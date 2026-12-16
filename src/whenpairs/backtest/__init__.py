"""Module 3: Walk-forward pairs backtest engine, signal rules, and MLflow grid runner."""

from whenpairs.backtest.engine import (
    BacktestConfig,
    BacktestResult,
    EntryVetoFn,
    compute_last_real_obs_dates,
    run_window_backtest,
)
from whenpairs.backtest.signals import (
    PairSpec,
    SignalAction,
    compute_trading_zscores,
    compute_zscore_value,
    evaluate_entry_signal,
    evaluate_exit_signal,
    pair_specs_from_formation_df,
)
from whenpairs.backtest.walkforward import (
    compute_portfolio_summary,
    run_dev_grid_and_sensitivities,
    run_walkforward_backtest,
    select_primary_rule_and_grid_winner,
)

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "EntryVetoFn",
    "PairSpec",
    "SignalAction",
    "compute_last_real_obs_dates",
    "compute_portfolio_summary",
    "compute_trading_zscores",
    "compute_zscore_value",
    "evaluate_entry_signal",
    "evaluate_exit_signal",
    "pair_specs_from_formation_df",
    "run_dev_grid_and_sensitivities",
    "run_walkforward_backtest",
    "run_window_backtest",
    "select_primary_rule_and_grid_winner",
]
