"""Ornstein-Uhlenbeck half-life estimation via AR(1) with a consecutive-real-day guard."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class OUResult:
    """Discrete-time AR(1) / Ornstein-Uhlenbeck mean-reversion half-life fit.

    Model:
        ``S_t = a + b * S_{t-1} + eta_t`` fitted strictly over adjacent trading-calendar pairs
        ``(t-1, t)`` where BOTH days have real (non-forward-filled) observations.

    Guard and half-life:
        Requires ``0 < b < 1`` strictly before computing ``theta = -ln(b)`` and
        ``half_life_days = ln(2) / theta``.
    """

    a: float
    b: float
    theta: float
    half_life_days: float
    n_consecutive_pairs: int
    passed_b_guard: bool
    passed_hl_filter: bool


def fit_ou_half_life(
    spread_on_calendar: pd.Series,
    is_real_obs: pd.Series,
    min_days: float = 1.0,
    max_days: float = 63.0,
    min_pairs: int = 20,
) -> OUResult:
    """Estimate OU mean-reversion speed and half-life using strictly consecutive real days.

    Parameters
    ----------
    spread_on_calendar:
        Spread series ``S_t = log P_t^A - beta * log P_t^B`` indexed by the unbroken formation
        trading calendar (chronological order, no missing calendar dates dropped).
    is_real_obs:
        Boolean mask aligned to ``spread_on_calendar.index`` that is ``True`` only when BOTH
        legs have real (non-forward-filled, positive) prices on that calendar date.
    min_days, max_days:
        Inclusive admissible half-life bounds in trading days (default ``[1, 63]``).
    min_pairs:
        Minimum number of consecutive real-day pairs ``(t-1, t)`` required to fit AR(1).

    Consecutive-real-day guard:
        A transition ``(t-1, t)`` enters the AR(1) OLS regression if and only if
        ``is_real[t-1] and is_real[t]`` and both ``S_{t-1}`` and ``S_t`` are finite.
        Multi-day gaps or forward-filled days are never compressed into a spurious
        ``Delta t = 1`` lag pair.
    """
    if len(spread_on_calendar) != len(is_real_obs) or not spread_on_calendar.index.equals(
        is_real_obs.index
    ):
        raise ValueError("spread_on_calendar and is_real_obs must share the exact same index.")

    s_vals = spread_on_calendar.to_numpy(dtype=float)
    real_mask = is_real_obs.to_numpy(dtype=bool) & np.isfinite(s_vals)

    if len(s_vals) < 2:
        return OUResult(
            a=float("nan"),
            b=float("nan"),
            theta=float("nan"),
            half_life_days=float("nan"),
            n_consecutive_pairs=0,
            passed_b_guard=False,
            passed_hl_filter=False,
        )

    consec_mask = real_mask[:-1] & real_mask[1:]
    n_pairs = int(np.sum(consec_mask))
    if n_pairs < min_pairs:
        return OUResult(
            a=float("nan"),
            b=float("nan"),
            theta=float("nan"),
            half_life_days=float("nan"),
            n_consecutive_pairs=n_pairs,
            passed_b_guard=False,
            passed_hl_filter=False,
        )

    s_prev = s_vals[:-1][consec_mask]
    s_curr = s_vals[1:][consec_mask]

    prev_centered = s_prev - float(np.mean(s_prev))
    denom = float(np.dot(prev_centered, prev_centered))
    if denom <= 0.0 or not np.isfinite(denom):
        return OUResult(
            a=float("nan"),
            b=float("nan"),
            theta=float("nan"),
            half_life_days=float("nan"),
            n_consecutive_pairs=n_pairs,
            passed_b_guard=False,
            passed_hl_filter=False,
        )

    curr_centered = s_curr - float(np.mean(s_curr))
    b = float(np.dot(prev_centered, curr_centered) / denom)
    a = float(np.mean(s_curr) - b * np.mean(s_prev))

    # Strict guard 0 < b < 1 before taking -ln(b)
    if not (np.isfinite(b) and 0.0 < b < 1.0):
        return OUResult(
            a=a,
            b=b,
            theta=float("nan"),
            half_life_days=float("nan"),
            n_consecutive_pairs=n_pairs,
            passed_b_guard=False,
            passed_hl_filter=False,
        )

    theta = -math.log(b)
    half_life_days = math.log(2.0) / theta
    passed_hl = bool(np.isfinite(half_life_days) and (min_days <= half_life_days <= max_days))

    return OUResult(
        a=a,
        b=b,
        theta=theta,
        half_life_days=half_life_days,
        n_consecutive_pairs=n_pairs,
        passed_b_guard=True,
        passed_hl_filter=passed_hl,
    )
