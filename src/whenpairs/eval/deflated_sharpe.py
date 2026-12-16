"""Bailey-Lopez de Prado (2014) Deflated Sharpe Ratio and correlation-adjusted effective N."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

EULER_MASCHERONI = 0.5772156649015329


@dataclass(frozen=True)
class EffectiveTrialsResult:
    """Effective independent trial count estimated from the trial-return correlation matrix."""

    n_raw: int
    n_effective: float
    mean_offdiag_corr: float
    min_eigenvalue: float
    max_eigenvalue: float


@dataclass(frozen=True)
class DSRResult:
    """Deflated Sharpe Ratio on daily Sharpe and Pearson kurtosis (fisher=False)."""

    daily_sharpe: float
    ann_sharpe: float
    skewness: float
    pearson_kurtosis: float
    n_obs: int
    n_trials_raw: int
    n_trials_effective: float
    mean_offdiag_corr: float
    trial_daily_sr_variance: float
    sr0_raw: float
    sr0_effective: float
    dsr_raw: float
    dsr_effective: float


def estimate_effective_trials(
    trial_excess_returns: pd.DataFrame | np.ndarray,
) -> EffectiveTrialsResult:
    """Estimate effective independent trial count ``N_eff`` from trial daily excess returns.

    Method: eigenvalue participation ratio of the ``N x N`` sample correlation matrix ``C``:
        ``N_eff = (sum_i lambda_i)^2 / (sum_i lambda_i^2) = N^2 / ||C||_F^2``
    Properties:
    - Bounded strictly in ``[1, N]``.
    - Equals ``N`` when all trials are uncorrelated (``C = I_N``).
    - Equals ``1`` when all trials are perfectly correlated (``C = 1 1^T``).
    - Recovers the exact block count ``K`` when ``N`` trials form ``K`` uncorrelated clusters
      of identical strategies (e.g. naive / BH / BY clusters).
    """
    mat = np.asarray(trial_excess_returns, dtype=float)
    if mat.ndim != 2 or mat.shape[1] < 1:
        raise ValueError("trial_excess_returns must be a 2D (T, N) array with N >= 1.")

    n_raw = int(mat.shape[1])
    if n_raw == 1:
        return EffectiveTrialsResult(
            n_raw=1,
            n_effective=1.0,
            mean_offdiag_corr=1.0,
            min_eigenvalue=1.0,
            max_eigenvalue=1.0,
        )

    # Guard against any zero-variance column by assigning unit self-correlation and 0 off-diagonal
    stds = np.std(mat, axis=0, ddof=1)
    corr = np.eye(n_raw, dtype=float)
    non_const = stds > 0.0
    if int(np.sum(non_const)) >= 2:
        sub_corr = np.corrcoef(mat[:, non_const], rowvar=False)
        sub_corr = np.nan_to_num(sub_corr, nan=0.0)
        np.fill_diagonal(sub_corr, 1.0)
        idx = np.where(non_const)[0]
        corr[np.ix_(idx, idx)] = sub_corr

    # Symmetrize for numerical hygiene
    corr = 0.5 * (corr + corr.T)
    eigvals = np.linalg.eigvalsh(corr)
    eigvals_pos = np.clip(eigvals, 0.0, None)
    denom = float(np.sum(eigvals_pos**2))
    n_eff = float((float(np.sum(eigvals_pos)) ** 2) / denom) if denom > 0.0 else 1.0
    n_eff = float(np.clip(n_eff, 1.0, float(n_raw)))

    offdiag_sum = float(np.sum(corr) - np.trace(corr))
    mean_offdiag = offdiag_sum / float(n_raw * (n_raw - 1))

    return EffectiveTrialsResult(
        n_raw=n_raw,
        n_effective=n_eff,
        mean_offdiag_corr=mean_offdiag,
        min_eigenvalue=float(np.min(eigvals)),
        max_eigenvalue=float(np.max(eigvals)),
    )


def expected_max_sharpe_sr0(
    trial_daily_sr_variance: float,
    n_trials: float,
) -> float:
    """Compute Bailey-Lopez de Prado expected maximum daily Sharpe ``SR_0`` across ``n_trials``."""
    if (
        n_trials <= 1.0
        or trial_daily_sr_variance <= 0.0
        or not np.isfinite(trial_daily_sr_variance)
    ):
        return 0.0

    # For continuous N_eff in (1, N], both Gaussian quantiles remain well-defined
    q1 = float(norm.ppf(1.0 - (1.0 / float(n_trials))))
    q2 = float(norm.ppf(1.0 - (1.0 / (float(n_trials) * math.e))))
    return float(
        math.sqrt(trial_daily_sr_variance) * ((1.0 - EULER_MASCHERONI) * q1 + EULER_MASCHERONI * q2)
    )


def probabilistic_sharpe_ratio(
    daily_sharpe: float,
    benchmark_daily_sr: float,
    n_obs: int,
    skewness: float,
    pearson_kurtosis: float,
) -> float:
    """Compute PSR / DSR probability using daily Sharpe and Pearson kurtosis (Gaussian = 3.0)."""
    if n_obs <= 1:
        return 0.5
    var_term = 1.0 - skewness * daily_sharpe + ((pearson_kurtosis - 1.0) / 4.0) * (daily_sharpe**2)
    if var_term <= 0.0 or not np.isfinite(var_term):
        # Fallback if extreme negative skewness causes non-positive asymptotic variance
        return 1.0 if daily_sharpe > benchmark_daily_sr else 0.0
    z_stat = ((daily_sharpe - benchmark_daily_sr) * math.sqrt(float(n_obs - 1))) / math.sqrt(
        var_term
    )
    return float(norm.cdf(z_stat))


def compute_deflated_sharpe(
    excess_returns: pd.Series | np.ndarray,
    trial_daily_sharpes: pd.Series | np.ndarray,
    trial_excess_returns_matrix: pd.DataFrame | np.ndarray | None = None,
    n_trials_raw: int | None = None,
    ann_factor: int = 252,
) -> DSRResult:
    """Compute Deflated Sharpe Ratio (Bailey-Lopez de Prado 2014) at raw N and effective N_eff.

    Spec conventions (enforced strictly):
    - Uses **daily (non-annualised)** Sharpe ratio ``SR_hat`` and cross-trial variance
      ``V[SR_n]`` on the same daily scale.
    - Uses **Pearson kurtosis** (``fisher=False``, so Gaussian kurtosis is ``3.0`` and
      ``(gamma_4 - 1) / 4 = 0.5``).
    - Reports both ``dsr_raw`` (conservative primary RQ1 gate at ``N_raw``) and
      ``dsr_effective`` (correlation-adjusted ``N_eff``).
    """
    arr = np.asarray(excess_returns, dtype=float)
    arr = arr[np.isfinite(arr)]
    n_obs = int(len(arr))
    if n_obs <= 1:
        raise ValueError("Need at least 2 daily excess returns to compute DSR.")

    std = float(np.std(arr, ddof=1))
    daily_sr = float(np.mean(arr) / std) if std > 0.0 else 0.0
    ann_sr = daily_sr * math.sqrt(float(ann_factor))

    # Skewness and Pearson kurtosis (fisher=False -> Gaussian = 3.0)
    gamma3 = float(skew(arr, bias=False)) if std > 0.0 else 0.0
    gamma4 = float(kurtosis(arr, fisher=False, bias=False)) if std > 0.0 else 3.0

    trial_srs = np.asarray(trial_daily_sharpes, dtype=float)
    trial_srs = trial_srs[np.isfinite(trial_srs)]
    n_raw = int(n_trials_raw) if n_trials_raw is not None else int(len(trial_srs))
    sr_var = float(np.var(trial_srs, ddof=1)) if len(trial_srs) > 1 else 0.0

    if trial_excess_returns_matrix is not None:
        eff_res = estimate_effective_trials(trial_excess_returns_matrix)
        n_eff = eff_res.n_effective
        mean_corr = eff_res.mean_offdiag_corr
    else:
        n_eff = float(n_raw)
        mean_corr = 0.0

    sr0_raw = expected_max_sharpe_sr0(sr_var, float(n_raw))
    sr0_eff = expected_max_sharpe_sr0(sr_var, n_eff)

    dsr_raw = probabilistic_sharpe_ratio(
        daily_sharpe=daily_sr,
        benchmark_daily_sr=sr0_raw,
        n_obs=n_obs,
        skewness=gamma3,
        pearson_kurtosis=gamma4,
    )
    dsr_eff = probabilistic_sharpe_ratio(
        daily_sharpe=daily_sr,
        benchmark_daily_sr=sr0_eff,
        n_obs=n_obs,
        skewness=gamma3,
        pearson_kurtosis=gamma4,
    )

    return DSRResult(
        daily_sharpe=daily_sr,
        ann_sharpe=ann_sr,
        skewness=gamma3,
        pearson_kurtosis=gamma4,
        n_obs=n_obs,
        n_trials_raw=n_raw,
        n_trials_effective=n_eff,
        mean_offdiag_corr=mean_corr,
        trial_daily_sr_variance=sr_var,
        sr0_raw=sr0_raw,
        sr0_effective=sr0_eff,
        dsr_raw=dsr_raw,
        dsr_effective=dsr_eff,
    )
