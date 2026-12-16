"""Politis-Romano (1994) stationary block bootstrap CIs for Sharpe and paired Sharpe differences."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BootstrapCIResult:
    """Stationary block bootstrap confidence interval result."""

    point_estimate: float
    ci_low: float
    ci_high: float
    p_value_two_sided: float
    std_error: float
    n_resamples: int
    block_len: float
    seed: int
    annualized: bool


def stationary_block_indices(
    n_obs: int,
    block_len: float = 20.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate one Politis-Romano (1994) stationary bootstrap index vector of length ``n_obs``.

    Blocks have circular wrap-around and geometric random lengths with mean ``block_len``
    (restart probability ``p = 1 / block_len`` at each step).
    """
    if n_obs <= 0:
        raise ValueError("n_obs must be positive.")
    if block_len < 1.0:
        raise ValueError("block_len must be >= 1.0.")

    gen = rng if rng is not None else np.random.default_rng()
    p_restart = 1.0 / float(block_len)

    restarts = gen.random(n_obs) < p_restart
    restarts[0] = True
    starts = gen.integers(0, n_obs, size=n_obs)

    idx = np.empty(n_obs, dtype=np.int64)
    cur = int(starts[0])
    idx[0] = cur
    for t in range(1, n_obs):
        if restarts[t]:
            cur = int(starts[t])
        else:
            cur = (cur + 1) % n_obs
        idx[t] = cur
    return idx


def _stationary_block_index_matrix(
    n_obs: int,
    n_resamples: int,
    block_len: float,
    seed: int,
) -> np.ndarray:
    """Vectorized generation of ``(n_resamples, n_obs)`` stationary bootstrap index paths."""
    if n_obs <= 1:
        raise ValueError("Need at least 2 observations for Sharpe bootstrap.")
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1.")
    if block_len < 1.0:
        raise ValueError("block_len must be >= 1.0.")

    rng = np.random.default_rng(seed)
    p_restart = 1.0 / float(block_len)

    restarts = rng.random((n_resamples, n_obs)) < p_restart
    restarts[:, 0] = True
    starts = rng.integers(0, n_obs, size=(n_resamples, n_obs), dtype=np.int64)

    indices = np.empty((n_resamples, n_obs), dtype=np.int64)
    indices[:, 0] = starts[:, 0]
    for t in range(1, n_obs):
        cont = (indices[:, t - 1] + 1) % n_obs
        indices[:, t] = np.where(restarts[:, t], starts[:, t], cont)
    return indices


def _compute_sharpe_1d(arr: np.ndarray, scale: float) -> float:
    std = float(np.std(arr, ddof=1))
    if std <= 0.0 or not np.isfinite(std):
        return 0.0
    return float((float(np.mean(arr)) / std) * scale)


def _compute_sharpe_rows(mat: np.ndarray, scale: float) -> np.ndarray:
    means = np.mean(mat, axis=1)
    stds = np.std(mat, axis=1, ddof=1)
    out = np.zeros(mat.shape[0], dtype=float)
    valid = stds > 0.0
    out[valid] = (means[valid] / stds[valid]) * scale
    return out


def stationary_block_bootstrap_sharpe(
    excess_returns: pd.Series | np.ndarray,
    block_len: float = 20.0,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
    annualize: bool = True,
    ann_factor: int = 252,
) -> BootstrapCIResult:
    """Compute percentile CI for the Sharpe ratio via Politis-Romano stationary block bootstrap."""
    arr = np.asarray(excess_returns, dtype=float)
    arr = arr[np.isfinite(arr)]
    n_obs = int(len(arr))
    scale = math.sqrt(float(ann_factor)) if annualize else 1.0

    point = _compute_sharpe_1d(arr, scale=scale)
    idx_mat = _stationary_block_index_matrix(
        n_obs=n_obs,
        n_resamples=n_resamples,
        block_len=block_len,
        seed=seed,
    )
    boot_stats = _compute_sharpe_rows(arr[idx_mat], scale=scale)

    lo = float(np.percentile(boot_stats, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_stats, 100.0 * (1.0 - alpha / 2.0)))
    se = float(np.std(boot_stats, ddof=1)) if n_resamples > 1 else 0.0

    # Two-sided bootstrap p-value against H0: Sharpe = 0 (centered distribution)
    centered = boot_stats - float(np.mean(boot_stats))
    pval = float(np.mean(np.abs(centered) >= abs(point)))

    return BootstrapCIResult(
        point_estimate=point,
        ci_low=lo,
        ci_high=hi,
        p_value_two_sided=pval,
        std_error=se,
        n_resamples=n_resamples,
        block_len=float(block_len),
        seed=seed,
        annualized=annualize,
    )


def paired_block_bootstrap_sharpe_diff(
    excess_a: pd.Series | np.ndarray,
    excess_b: pd.Series | np.ndarray,
    block_len: float = 20.0,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
    annualize: bool = True,
    ann_factor: int = 252,
) -> BootstrapCIResult:
    """Paired stationary block bootstrap CI for ``Sharpe(A) - Sharpe(B)`` (RQ2).

    Draws the exact same resampled block index path for both series in every replicate so
    contemporaneous cross-strategy correlation is preserved.
    """
    a = np.asarray(excess_a, dtype=float)
    b = np.asarray(excess_b, dtype=float)
    if len(a) != len(b):
        raise ValueError(f"Paired series must have equal length, got {len(a)} vs {len(b)}.")
    valid = np.isfinite(a) & np.isfinite(b)
    a = a[valid]
    b = b[valid]
    n_obs = int(len(a))
    scale = math.sqrt(float(ann_factor)) if annualize else 1.0

    point = _compute_sharpe_1d(a, scale=scale) - _compute_sharpe_1d(b, scale=scale)
    idx_mat = _stationary_block_index_matrix(
        n_obs=n_obs,
        n_resamples=n_resamples,
        block_len=block_len,
        seed=seed,
    )
    boot_diffs = _compute_sharpe_rows(a[idx_mat], scale=scale) - _compute_sharpe_rows(
        b[idx_mat], scale=scale
    )

    lo = float(np.percentile(boot_diffs, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_diffs, 100.0 * (1.0 - alpha / 2.0)))
    se = float(np.std(boot_diffs, ddof=1)) if n_resamples > 1 else 0.0

    centered = boot_diffs - float(np.mean(boot_diffs))
    pval = float(np.mean(np.abs(centered) >= abs(point)))

    return BootstrapCIResult(
        point_estimate=point,
        ci_low=lo,
        ci_high=hi,
        p_value_two_sided=pval,
        std_error=se,
        n_resamples=n_resamples,
        block_len=float(block_len),
        seed=seed,
        annualized=annualize,
    )
