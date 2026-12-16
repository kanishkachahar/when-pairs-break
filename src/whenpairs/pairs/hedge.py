"""Static OLS hedge ratio estimation and gross-exposure-1 dollar leg weights."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class HedgeResult:
    """Static formation-window OLS hedge ratio, spread moments, and dollar leg weights.

    Regression direction (identical to Engle-Granger in ``coint.py``):
        ``log P_t^A = alpha + beta * log P_t^B + eps_t`` (A < B alphabetically).

    Spread and leg weights:
        ``S_t = log P_t^A - beta * log P_t^B``
        ``w_A = 1 / (1 + |beta|)``, ``w_B = -beta / (1 + |beta|)`` (so ``|w_A| + |w_B| = 1``).
    """

    alpha: float
    beta: float
    spread_mean: float
    spread_std: float
    weight_a: float
    weight_b: float
    n_obs: int
    passed_beta_filter: bool


def fit_static_ols_hedge(
    log_p_a: pd.Series,
    log_p_b: pd.Series,
    beta_min: float = 0.2,
    beta_max: float = 5.0,
) -> HedgeResult:
    """Fit static OLS regression of leg A log-price on leg B log-price (alphabetical A on B).

    Uses strictly overlapping finite observations (real non-forward-filled formation days).
    Computes spread ``S_t = log_p_a - beta * log_p_b``, formation mean and sample std
    (``ddof=1``), dollar leg weights with unit gross exposure, and the ``beta in [0.2, 5.0]``
    plausibility filter.
    """
    aligned = pd.concat([log_p_a.rename("a"), log_p_b.rename("b")], axis=1).dropna()
    n_obs = int(len(aligned))
    if n_obs < 3:
        return HedgeResult(
            alpha=float("nan"),
            beta=float("nan"),
            spread_mean=float("nan"),
            spread_std=float("nan"),
            weight_a=float("nan"),
            weight_b=float("nan"),
            n_obs=n_obs,
            passed_beta_filter=False,
        )

    ya = aligned["a"].to_numpy(dtype=float)
    yb = aligned["b"].to_numpy(dtype=float)
    yb_centered = yb - float(np.mean(yb))
    denom = float(np.dot(yb_centered, yb_centered))
    if denom <= 0.0 or not np.isfinite(denom):
        return HedgeResult(
            alpha=float("nan"),
            beta=float("nan"),
            spread_mean=float("nan"),
            spread_std=float("nan"),
            weight_a=float("nan"),
            weight_b=float("nan"),
            n_obs=n_obs,
            passed_beta_filter=False,
        )

    ya_centered = ya - float(np.mean(ya))
    beta = float(np.dot(yb_centered, ya_centered) / denom)
    alpha = float(np.mean(ya) - beta * np.mean(yb))

    spread = ya - beta * yb
    spread_mean = float(np.mean(spread))
    spread_std = float(np.std(spread, ddof=1))

    denom_w = 1.0 + abs(beta)
    weight_a = float(1.0 / denom_w)
    weight_b = float(-beta / denom_w)

    passed_beta = bool(
        np.isfinite(beta)
        and (beta_min <= beta <= beta_max)
        and np.isfinite(spread_std)
        and (spread_std > 0.0)
    )

    return HedgeResult(
        alpha=alpha,
        beta=beta,
        spread_mean=spread_mean,
        spread_std=spread_std,
        weight_a=weight_a,
        weight_b=weight_b,
        n_obs=n_obs,
        passed_beta_filter=passed_beta,
    )
