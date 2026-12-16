"""Unit tests for OU half-life estimation, 0 < b < 1 guard, and consecutive-real-day guard."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from whenpairs.pairs.ou import fit_ou_half_life


def _simulate_ar1(b_true: float, n: int = 5000, sigma: float = 0.05, seed: int = 42) -> pd.Series:
    rng = np.random.default_rng(seed)
    eps = rng.normal(0.0, sigma, size=n)
    s = np.zeros(n, dtype=float)
    for t in range(1, n):
        s[t] = b_true * s[t - 1] + eps[t]
    idx = pd.bdate_range("2010-01-04", periods=n)
    return pd.Series(s, index=idx, dtype=float)


def test_ou_recovers_synthetic_half_life() -> None:
    """AR(1) with known b = exp(-ln(2)/15) recovers half-life ~ 15 trading days."""
    hl_true = 15.0
    b_true = math.exp(-math.log(2.0) / hl_true)
    spread = _simulate_ar1(b_true=b_true, n=6000, seed=123)
    is_real = pd.Series(True, index=spread.index, dtype=bool)

    res = fit_ou_half_life(spread, is_real, min_days=1.0, max_days=63.0)
    assert res.passed_b_guard is True
    assert res.passed_hl_filter is True
    assert res.n_consecutive_pairs == len(spread) - 1
    assert abs(res.b - b_true) < 0.015
    assert abs(res.half_life_days - hl_true) < 2.0


def test_ou_guards_nonpositive_and_unit_or_explosive_b() -> None:
    """Strictly reject b <= 0 (oscillating) and b >= 1 (random walk / explosive) before -ln(b)."""
    idx = pd.bdate_range("2015-01-02", periods=300)
    is_real = pd.Series(True, index=idx, dtype=bool)

    # Oscillating process: b < 0
    osc = pd.Series([(-1.0) ** i * (1.0 + 0.01 * (i % 5)) for i in range(300)], index=idx)
    res_osc = fit_ou_half_life(osc, is_real)
    assert res_osc.b < 0.0
    assert res_osc.passed_b_guard is False
    assert res_osc.passed_hl_filter is False
    assert math.isnan(res_osc.theta)
    assert math.isnan(res_osc.half_life_days)

    # Explosive process: b > 1
    exp_vals = [1.01**i for i in range(300)]
    res_exp = fit_ou_half_life(pd.Series(exp_vals, index=idx), is_real)
    assert res_exp.b >= 1.0
    assert res_exp.passed_b_guard is False
    assert res_exp.passed_hl_filter is False
    assert math.isnan(res_exp.half_life_days)


def test_ou_half_life_bounds_filter() -> None:
    """Half-life outside [1, 63] days passes b-guard (0 < b < 1) but fails hl filter."""
    # Too fast: hl = 0.5 days -> b = exp(-2*ln 2) = 0.25
    s_fast = _simulate_ar1(b_true=0.25, n=4000, seed=7)
    res_fast = fit_ou_half_life(s_fast, pd.Series(True, index=s_fast.index))
    assert res_fast.passed_b_guard is True
    assert res_fast.half_life_days < 1.0
    assert res_fast.passed_hl_filter is False

    # Too slow: hl = 120 days -> b = exp(-ln 2 / 120) ~ 0.99424
    s_slow = _simulate_ar1(b_true=math.exp(-math.log(2.0) / 120.0), n=4000, seed=8)
    res_slow = fit_ou_half_life(s_slow, pd.Series(True, index=s_slow.index))
    assert res_slow.passed_b_guard is True
    assert res_slow.half_life_days > 63.0
    assert res_slow.passed_hl_filter is False


def test_ou_consecutive_real_day_guard_excludes_gaps_and_ffilled_days() -> None:
    """Multi-day gaps or forward-filled days must NEVER be paired as Delta t = 1 transitions."""
    idx = pd.bdate_range("2018-01-02", periods=100)
    # Build two disjoint clean segments separated by a 5-day forward-filled halt (indices 45..49).
    # Within each clean segment, S_t = 0.8 * S_{t-1} EXACTLY (zero noise, so true b = 0.8).
    # Across the 5-day gap, jump the level massively to +100.0 so any naive dropna().shift(1)
    # would pair index 44 with index 50 and corrupt b wildly.
    s = np.zeros(100, dtype=float)
    s[0] = 5.0
    for t in range(1, 45):
        s[t] = 0.8 * s[t - 1]
    # Forward-filled plateau on indices 45..49
    s[45:50] = s[44]
    # Second segment starts at +100.0 on index 50, then decays strictly at 0.8
    s[50] = 100.0
    for t in range(51, 100):
        s[t] = 0.8 * s[t - 1]

    spread = pd.Series(s, index=idx, dtype=float)
    is_real = pd.Series(True, index=idx, dtype=bool)
    is_real.iloc[45:50] = False  # mark the 5-day halt as forward-filled / non-real

    res = fit_ou_half_life(spread, is_real, min_days=1.0, max_days=63.0)

    # Consecutive real pairs: 44 in segment 1 (0..44) + 49 in segment 2 (50..99) = 93 exact pairs
    assert res.n_consecutive_pairs == 93
    assert res.passed_b_guard is True
    assert math.isclose(res.b, 0.8, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(res.half_life_days, math.log(2.0) / (-math.log(0.8)), rel_tol=1e-12)
