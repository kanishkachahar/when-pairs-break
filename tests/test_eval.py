"""Unit and replay-parity tests for Module 4 (metrics, stationary bootstrap, DSR, effective N)."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from whenpairs.backtest.engine import BacktestConfig
from whenpairs.backtest.walkforward import run_walkforward_backtest
from whenpairs.config import REPO_ROOT, load_yaml
from whenpairs.data.calendar import generate_walkforward_windows
from whenpairs.eval.bootstrap import (
    paired_block_bootstrap_sharpe_diff,
    stationary_block_bootstrap_sharpe,
    stationary_block_indices,
)
from whenpairs.eval.deflated_sharpe import (
    EULER_MASCHERONI,
    compute_deflated_sharpe,
    estimate_effective_trials,
    expected_max_sharpe_sr0,
)
from whenpairs.eval.metrics import classify_three_way_outcome, compute_strategy_metrics


def test_stationary_block_bootstrap_mean_length_and_autocorrelation() -> None:
    """Empirical block length converges to L=20 and preserves lag-1 autocorrelation on AR(1)."""
    rng = np.random.default_rng(123)
    n_obs = 20_000
    idx = stationary_block_indices(n_obs=n_obs, block_len=20.0, rng=rng)
    # A step continues a block iff idx[t] == (idx[t-1] + 1) % n_obs
    breaks = np.sum(idx[1:] != ((idx[:-1] + 1) % n_obs)) + 1
    mean_len = n_obs / float(breaks)
    assert 17.0 <= mean_len <= 23.0

    # AR(1) series with strong positive autocorrelation phi = 0.7
    ar = np.zeros(1000, dtype=float)
    for t in range(1, 1000):
        ar[t] = 0.7 * ar[t - 1] + rng.normal(0.0, 0.01)
    idx_ar = stationary_block_indices(n_obs=1000, block_len=20.0, rng=rng)
    boot_ar = ar[idx_ar]
    orig_acf1 = float(np.corrcoef(ar[:-1], ar[1:])[0, 1])
    boot_acf1 = float(np.corrcoef(boot_ar[:-1], boot_ar[1:])[0, 1])
    assert boot_acf1 > 0.55 and abs(boot_acf1 - orig_acf1) < 0.15


def test_paired_bootstrap_identities_and_variance_reduction() -> None:
    """Identical series give exact [0, 0] diff CI; correlated pair tightens SE vs unpaired."""
    rng = np.random.default_rng(42)
    base = rng.normal(0.0002, 0.01, size=500)
    res_same = paired_block_bootstrap_sharpe_diff(base, base, block_len=20, n_resamples=500, seed=7)
    assert res_same.point_estimate == 0.0
    assert res_same.ci_low == 0.0
    assert res_same.ci_high == 0.0

    # Series A = base + constant alpha; strongly correlated with B = base
    a = base + 0.0005
    b = base
    paired = paired_block_bootstrap_sharpe_diff(a, b, block_len=20, n_resamples=1000, seed=7)
    boot_a = stationary_block_bootstrap_sharpe(a, block_len=20, n_resamples=1000, seed=7)
    boot_b = stationary_block_bootstrap_sharpe(b, block_len=20, n_resamples=1000, seed=8)
    unpaired_se = math.sqrt(boot_a.std_error**2 + boot_b.std_error**2)

    assert paired.ci_low > 0.0
    assert paired.std_error < 0.3 * unpaired_se


def test_dsr_exact_formula_daily_scale_pearson_kurtosis_and_monotonicity() -> None:
    """Verify exact Bailey-Lopez de Prado DSR using daily SR and Pearson kurtosis (fisher=False)."""
    rng = np.random.default_rng(99)
    n_obs = 1000
    # Construct synthetic daily excess returns with known positive daily Sharpe
    raw = rng.normal(0.0, 1.0, size=n_obs)
    raw = (raw - np.mean(raw)) / np.std(raw, ddof=1)
    target_daily_sr = 0.08
    excess = raw * 0.01 + target_daily_sr * 0.01

    trial_daily_srs = np.linspace(-0.04, 0.08, 72)
    sr_var = float(np.var(trial_daily_srs, ddof=1))

    res = compute_deflated_sharpe(
        excess_returns=excess,
        trial_daily_sharpes=trial_daily_srs,
        n_trials_raw=72,
    )
    # Daily (non-annualised) Sharpe matches target_daily_sr
    assert math.isclose(res.daily_sharpe, target_daily_sr, rel_tol=1e-12, abs_tol=1e-12)
    # Pearson kurtosis (fisher=False) for Gaussian is near 3.0, NOT near 0.0
    assert 2.5 <= res.pearson_kurtosis <= 3.5

    # Manual exact formula verification
    q1 = float(norm.ppf(1.0 - 1.0 / 72.0))
    q2 = float(norm.ppf(1.0 - 1.0 / (72.0 * math.e)))
    expected_sr0 = math.sqrt(sr_var) * ((1.0 - EULER_MASCHERONI) * q1 + EULER_MASCHERONI * q2)
    assert math.isclose(res.sr0_raw, expected_sr0, rel_tol=1e-12)
    denom = math.sqrt(
        1.0
        - res.skewness * res.daily_sharpe
        + ((res.pearson_kurtosis - 1.0) / 4.0) * (res.daily_sharpe**2)
    )
    expected_dsr = float(
        norm.cdf(((res.daily_sharpe - expected_sr0) * math.sqrt(n_obs - 1)) / denom)
    )
    assert math.isclose(res.dsr_raw, expected_dsr, rel_tol=1e-12)

    # Monotonicity: SR0 rises and DSR falls as N increases (1 -> 10 -> 72)
    sr0_1 = expected_max_sharpe_sr0(sr_var, 1.0)
    sr0_10 = expected_max_sharpe_sr0(sr_var, 10.0)
    sr0_72 = expected_max_sharpe_sr0(sr_var, 72.0)
    assert sr0_1 == 0.0 < sr0_10 < sr0_72
    dsr_1 = compute_deflated_sharpe(excess, trial_daily_srs, n_trials_raw=1).dsr_raw
    dsr_10 = compute_deflated_sharpe(excess, trial_daily_srs, n_trials_raw=10).dsr_raw
    assert dsr_1 > dsr_10 > res.dsr_raw


def test_effective_n_boundary_invariants() -> None:
    """Verify N_eff = N on orthogonal trials, 1 on identical trials, and K on K identical blocks."""
    # Exact orthonormal columns -> correlation matrix = I_10 -> N_eff == 10.0
    rng = np.random.default_rng(2026)
    q_mat, _ = np.linalg.qr(rng.normal(size=(500, 10)))
    # Center columns to ensure exact zero sample mean before checking correlation
    q_centered = q_mat - q_mat.mean(axis=0, keepdims=True)
    q_orth, _ = np.linalg.qr(q_centered)
    res_indep = estimate_effective_trials(q_orth)
    assert math.isclose(res_indep.n_effective, 10.0, rel_tol=1e-10, abs_tol=1e-10)

    # Identical columns -> correlation matrix = 1 1^T -> N_eff == 1.0
    col = rng.normal(size=(500, 1))
    mat_dup = np.repeat(col, 12, axis=1)
    res_dup = estimate_effective_trials(mat_dup)
    assert math.isclose(res_dup.n_effective, 1.0, rel_tol=1e-10, abs_tol=1e-10)

    # 3 orthogonal clusters of 24 identical trials each (N = 72) -> exact N_eff == 3.0
    base3 = q_orth[:, :3]
    mat_3blocks = np.hstack([np.repeat(base3[:, k : k + 1], 24, axis=1) for k in range(3)])
    res_3 = estimate_effective_trials(mat_3blocks)
    assert res_3.n_raw == 72
    assert math.isclose(res_3.n_effective, 3.0, rel_tol=1e-10, abs_tol=1e-10)


def test_strategy_metrics_and_verbatim_three_way_classifier() -> None:
    """Verify Sortino/Calmar/cost-drag computation and exact RQ1/RQ2 three-way outcome rules."""
    dates = pd.bdate_range("2020-01-02", periods=4)
    daily_df = pd.DataFrame(
        {
            "date": dates,
            "equity": [1.01, 1.00, 1.02, 1.03],
            "daily_return": [0.01, -0.00990099, 0.02, 0.00980392],
            "excess_return": [0.0099, -0.01, 0.0199, 0.0097],
            "turnover": [0.05, 0.0, 0.05, 0.0],
            "daily_costs": [0.0001, 0.0, 0.0001, 0.0],
            "daily_borrow": [0.00001, 0.00001, 0.0, 0.0],
        }
    )
    trades_df = pd.DataFrame(
        {
            "net_pnl": [0.02, -0.01],
            "holding_days": [5, 3],
            "is_stop_out": [False, True],
            "exit_reason": ["EXIT_MEAN_REVERT", "EXIT_STOP_LOSS"],
        }
    )
    m = compute_strategy_metrics(daily_df, trades_df)
    assert m["n_trades"] == 2.0
    assert m["hit_rate"] == 0.5
    assert m["stop_out_rate"] == 0.5
    assert m["avg_holding_days"] == 4.0
    assert m["ann_sortino"] > 0.0
    assert m["ann_cost_drag"] > 0.0

    # RQ1 verbatim rule: supported iff ci_low > 0 AND dsr > 0.95; not_supported iff ci_high < 0
    assert classify_three_way_outcome(0.1, 0.8, dsr=0.96, require_dsr=True) == "supported"
    assert classify_three_way_outcome(0.1, 0.8, dsr=0.90, require_dsr=True) == "inconclusive"
    assert classify_three_way_outcome(-0.8, -0.1, dsr=0.99, require_dsr=True) == "not_supported"
    assert classify_three_way_outcome(-0.2, 0.4, dsr=0.99, require_dsr=True) == "inconclusive"

    # RQ2 verbatim rule (paired diff, no DSR): ci_low > 0 -> supported; ci_high < 0 -> not_supported
    assert classify_three_way_outcome(0.05, 0.50, require_dsr=False) == "supported"
    assert classify_three_way_outcome(-0.50, -0.05, require_dsr=False) == "not_supported"
    assert classify_three_way_outcome(-0.10, 0.25, require_dsr=False) == "inconclusive"


@pytest.mark.skipif(
    not (REPO_ROOT / "data" / "processed" / "close_prices_dev.parquet").exists(),
    reason="Local processed dev Parquet files not present in headless CI",
)
def test_v1_0_replay_reproduces_superseded_grid_exactly() -> None:
    """Replaying enable_time_stop_reset=False must match archived superseded v1.0 grid exactly."""
    u_cfg = load_yaml("universe.yaml")
    s_cfg = load_yaml("strategy.yaml")
    proc = REPO_ROOT / "data" / "processed"

    spy_cal = pd.DatetimeIndex(pd.read_parquet(proc / "spy_calendar.parquet")["date"])
    open_df = pd.read_parquet(proc / "open_prices_dev.parquet")
    close_df = pd.read_parquet(proc / "close_prices_dev.parquet")
    is_ff_df = pd.read_parquet(proc / "is_ffilled_dev.parquet")
    tbill_s = pd.read_parquet(proc / "tbill_daily_dev.parquet").iloc[:, 0]
    formation_df = pd.read_parquet(proc / "pairs_formation_dev.parquet")
    windows = generate_walkforward_windows(
        start=str(u_cfg["periods"]["development_start"]),
        end=str(u_cfg["periods"]["development_end"]),
        allow_heldout=False,
    )

    superseded = pd.read_csv(
        REPO_ROOT
        / "docs"
        / "superseded"
        / "module_3_pre_timestop_reset"
        / "module_3_grid_results.csv"
    )
    assert len(superseded) == 36

    rules = [str(r) for r in s_cfg["cointegration"]["selection_rules"]]
    z_ins = [float(x) for x in s_cfg["grid"]["z_in"]]
    z_outs = [float(x) for x in s_cfg["grid"]["z_out"]]
    z_stops = [float(x) for x in s_cfg["grid"]["z_stop"]]

    # Verify all 36 superseded trials match exactly (n_trades, daily_sharpe, ann_sharpe, end_equity)
    idx = 0
    for rule in rules:
        for z_in, z_out, z_stop in itertools.product(z_ins, z_outs, z_stops):
            cfg = BacktestConfig(
                z_in=z_in,
                z_out=z_out,
                z_stop=z_stop,
                enable_time_stop_reset=False,
            )
            res = run_walkforward_backtest(
                formation_df=formation_df,
                windows=windows,
                rule=rule,
                open_df=open_df,
                close_df=close_df,
                is_ffilled_df=is_ff_df,
                tbill_daily=tbill_s,
                spy_calendar=spy_cal,
                config=cfg,
            )
            row = superseded.iloc[idx]
            assert str(row["rule"]) == rule
            assert int(res.summary["n_trades"]) == int(row["n_trades"])
            assert math.isclose(
                float(res.summary["daily_sharpe"]),
                float(row["daily_sharpe"]),
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
            assert math.isclose(
                float(res.summary["ann_sharpe"]),
                float(row["ann_sharpe"]),
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
            assert math.isclose(
                float(res.summary["end_equity"]),
                float(row["end_equity"]),
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
            idx += 1
