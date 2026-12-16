"""Trading-window z-score computation and signal generation with strict forward-fill guards."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import pandas as pd


class SignalAction(StrEnum):
    """Discrete trading actions evaluated strictly at session close for next-open execution."""

    NONE = "NONE"
    ENTER_LONG_SPREAD = "ENTER_LONG_SPREAD"
    ENTER_SHORT_SPREAD = "ENTER_SHORT_SPREAD"
    EXIT_MEAN_REVERT = "EXIT_MEAN_REVERT"
    EXIT_STOP_LOSS = "EXIT_STOP_LOSS"
    EXIT_TIME_STOP = "EXIT_TIME_STOP"
    EXIT_WINDOW_END = "EXIT_WINDOW_END"
    EXIT_DELISTED = "EXIT_DELISTED"


@dataclass(frozen=True)
class PairSpec:
    """Frozen formation-window parameters for a tradable pair in one walk-forward window."""

    window: str
    sector: str
    pair: str
    entity_a: str
    entity_b: str
    price_ticker_a: str
    price_ticker_b: str
    beta: float
    spread_mean: float
    spread_std: float
    weight_a: float
    weight_b: float
    half_life_days: float
    pvalue: float
    rank: int

    @property
    def time_stop_days_mult_2(self) -> int:
        """Default 2x half-life holding cap in trading days (rounded up)."""
        return int(math.ceil(2.0 * self.half_life_days))

    def time_stop_days(self, mult: float = 2.0) -> int:
        """Holding cap in trading days for a given half-life multiplier."""
        return max(1, int(math.ceil(mult * self.half_life_days)))


def pair_specs_from_formation_df(
    formation_df: pd.DataFrame,
    window_label: str,
    rule: str,
) -> list[PairSpec]:
    """Extract sorted surviving PairSpecs for ``window_label`` under ``rule`` (naive/bh/by)."""
    surv_col = f"surviving_{rule}"
    rank_col = f"rank_{rule}"
    if formation_df.empty or surv_col not in formation_df.columns:
        return []

    sub = formation_df[
        (formation_df["window"] == window_label) & (formation_df[surv_col].astype(bool))
    ].copy()
    if sub.empty:
        return []

    sub = sub.sort_values(by=[rank_col, "entity_a", "entity_b"], ascending=True, kind="mergesort")
    specs: list[PairSpec] = []
    for row in sub.itertuples(index=False):
        specs.append(
            PairSpec(
                window=str(row.window),
                sector=str(row.sector),
                pair=str(row.pair),
                entity_a=str(row.entity_a),
                entity_b=str(row.entity_b),
                price_ticker_a=str(row.price_ticker_a),
                price_ticker_b=str(row.price_ticker_b),
                beta=float(row.beta),
                spread_mean=float(row.spread_mean),
                spread_std=float(row.spread_std),
                weight_a=float(row.weight_a),
                weight_b=float(row.weight_b),
                half_life_days=float(row.half_life_days),
                pvalue=float(row.pvalue),
                rank=int(getattr(row, rank_col)),
            )
        )
    return specs


def compute_pair_spread_and_z(
    close_a: pd.Series,
    close_b: pd.Series,
    beta: float,
    spread_mean: float,
    spread_std: float,
) -> tuple[pd.Series, pd.Series]:
    """Compute canonical log-spread ``log(A) - beta * log(B)`` and formation-scaled z-score.

    Single source of truth shared between the backtest engine and dashboard Pair Explorer so
    plotted z-scores match ledger ``entry_z`` / ``exit_z`` exactly (never double-subtracting alpha).
    """
    valid = close_a.notna() & close_b.notna() & (close_a > 0.0) & (close_b > 0.0)
    ca = close_a[valid].astype(float)
    cb = close_b[valid].astype(float)
    spread = np.log(ca) - float(beta) * np.log(cb)
    z = (spread - float(spread_mean)) / float(spread_std) if spread_std > 0.0 else spread * 0.0
    return spread, z


def compute_zscore_value(
    close_a: float,
    close_b: float,
    pair: PairSpec,
) -> float:
    """Compute spread z-score from real positive close prices using frozen formation moments."""
    if not (
        np.isfinite(close_a)
        and np.isfinite(close_b)
        and close_a > 0.0
        and close_b > 0.0
        and pair.spread_std > 0.0
    ):
        return float("nan")
    spread = math.log(close_a) - pair.beta * math.log(close_b)
    return float((spread - pair.spread_mean) / pair.spread_std)


def compute_trading_zscores(
    pair: PairSpec,
    close_df: pd.DataFrame,
    is_ffilled_df: pd.DataFrame,
    trade_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Compute daily spread, z-score, and ``signal_allowed`` flag over ``trade_dates``.

    ``signal_allowed`` is ``True`` strictly when BOTH legs have finite, strictly positive,
    non-forward-filled Close observations on that trading day. Forward-filled days and
    halted/NaN days always have ``signal_allowed == False``.
    """
    tk_a, tk_b = pair.price_ticker_a, pair.price_ticker_b
    ca = (
        close_df[tk_a].reindex(trade_dates).astype(float)
        if tk_a in close_df.columns
        else pd.Series(float("nan"), index=trade_dates, dtype=float)
    )
    cb = (
        close_df[tk_b].reindex(trade_dates).astype(float)
        if tk_b in close_df.columns
        else pd.Series(float("nan"), index=trade_dates, dtype=float)
    )
    ffa = (
        is_ffilled_df[tk_a].reindex(trade_dates).fillna(False).astype(bool)
        if tk_a in is_ffilled_df.columns
        else pd.Series(False, index=trade_dates, dtype=bool)
    )
    ffb = (
        is_ffilled_df[tk_b].reindex(trade_dates).fillna(False).astype(bool)
        if tk_b in is_ffilled_df.columns
        else pd.Series(False, index=trade_dates, dtype=bool)
    )

    real_a = (~ffa) & ca.notna() & (ca > 0.0)
    real_b = (~ffb) & cb.notna() & (cb > 0.0)
    signal_allowed = real_a & real_b

    spread = pd.Series(float("nan"), index=trade_dates, dtype=float)
    zscore = pd.Series(float("nan"), index=trade_dates, dtype=float)
    if bool(signal_allowed.any()):
        sa = np.log(ca[signal_allowed].to_numpy(dtype=float))
        sb = np.log(cb[signal_allowed].to_numpy(dtype=float))
        sp_vals = sa - pair.beta * sb
        spread.loc[signal_allowed] = sp_vals
        zscore.loc[signal_allowed] = (sp_vals - pair.spread_mean) / pair.spread_std

    return pd.DataFrame(
        {
            "close_a": ca,
            "close_b": cb,
            "real_a": real_a,
            "real_b": real_b,
            "signal_allowed": signal_allowed,
            "spread": spread,
            "zscore": zscore,
        },
        index=trade_dates,
    )


def evaluate_entry_signal(
    zscore: float,
    signal_allowed: bool,
    z_in: float,
    z_stop: float,
) -> SignalAction:
    """Evaluate entry signal at close for a flat, non-locked pair.

    Requires ``z_in <= |z| < z_stop`` on a real (non-forward-filled) observation day so we
    never enter a spread that has already breached its stop-loss threshold.
    """
    if not signal_allowed or not np.isfinite(zscore):
        return SignalAction.NONE
    abs_z = abs(zscore)
    if abs_z < z_in or abs_z >= z_stop:
        return SignalAction.NONE
    if zscore <= -z_in:
        return SignalAction.ENTER_LONG_SPREAD
    return SignalAction.ENTER_SHORT_SPREAD


def evaluate_exit_signal(
    zscore: float,
    signal_allowed: bool,
    direction: int,
    holding_days: int,
    time_stop_days: int,
    z_out: float,
    z_stop: float,
) -> SignalAction:
    """Evaluate exit signal at close for an open position (direction: +1 long, -1 short).

    Priority:
    1. Stop-loss (``|z| >= z_stop``) on a real close day -> ``EXIT_STOP_LOSS``
    2. Mean reversion (long and ``z >= -z_out``, or short and ``z <= +z_out``) on a real close
       day -> ``EXIT_MEAN_REVERT``
    3. Time stop (``holding_days >= time_stop_days``) -> ``EXIT_TIME_STOP`` (counts trading
       days even during an interior halt; actual execution waits for the next real open).
    """
    if signal_allowed and np.isfinite(zscore):
        if abs(zscore) >= z_stop:
            return SignalAction.EXIT_STOP_LOSS
        if direction == 1 and zscore >= -z_out:
            return SignalAction.EXIT_MEAN_REVERT
        if direction == -1 and zscore <= z_out:
            return SignalAction.EXIT_MEAN_REVERT

    if holding_days >= time_stop_days:
        return SignalAction.EXIT_TIME_STOP
    return SignalAction.NONE
