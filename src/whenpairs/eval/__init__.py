"""Module 4: Performance metrics, Politis-Romano stationary block bootstrap, and Deflated Sharpe."""

from whenpairs.eval.bootstrap import (
    BootstrapCIResult,
    paired_block_bootstrap_sharpe_diff,
    stationary_block_bootstrap_sharpe,
    stationary_block_indices,
)
from whenpairs.eval.deflated_sharpe import (
    DSRResult,
    EffectiveTrialsResult,
    compute_deflated_sharpe,
    estimate_effective_trials,
    expected_max_sharpe_sr0,
    probabilistic_sharpe_ratio,
)
from whenpairs.eval.metrics import (
    classify_three_way_outcome,
    compute_strategy_metrics,
    summarize_metrics_table,
)

__all__ = [
    "BootstrapCIResult",
    "DSRResult",
    "EffectiveTrialsResult",
    "classify_three_way_outcome",
    "compute_deflated_sharpe",
    "compute_strategy_metrics",
    "estimate_effective_trials",
    "expected_max_sharpe_sr0",
    "paired_block_bootstrap_sharpe_diff",
    "probabilistic_sharpe_ratio",
    "stationary_block_bootstrap_sharpe",
    "stationary_block_indices",
    "summarize_metrics_table",
]
