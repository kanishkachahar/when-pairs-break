"""NYSE trading calendar derived from frozen SPY development data and walk-forward windows."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from whenpairs.config import enforce_dev_cutoff


@dataclass(frozen=True)
class WalkForwardWindow:
    """One walk-forward formation + trading window pair."""

    label: str
    form_start: pd.Timestamp
    form_end: pd.Timestamp
    trade_start: pd.Timestamp
    trade_end: pd.Timestamp


def extract_spy_calendar(
    spy_df: pd.DataFrame,
    allow_heldout: bool = False,
) -> pd.DatetimeIndex:
    """Derive canonical NYSE trading days from SPY price data without external calendar libraries.

    Validates that prices are positive and enforces the development cut-off unless unlocked.
    """
    if spy_df.empty:
        raise ValueError("SPY DataFrame is empty; cannot derive trading calendar.")

    close_col = "Close" if "Close" in spy_df.columns else spy_df.columns[0]
    raw_close = spy_df[close_col]
    series = (
        raw_close.iloc[:, 0].dropna() if isinstance(raw_close, pd.DataFrame) else raw_close.dropna()
    )
    if bool((series <= 0).any()):
        raise ValueError("SPY calendar input contains non-positive prices.")

    idx = pd.DatetimeIndex(series.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    idx = idx.normalize().unique().sort_values()

    if len(idx) == 0:
        raise ValueError("No valid trading dates found in SPY input.")

    enforce_dev_cutoff(idx[-1].date(), allow_heldout=allow_heldout)
    return idx


def next_trading_day(
    dt: pd.Timestamp | date | str,
    calendar: pd.DatetimeIndex,
) -> pd.Timestamp | None:
    """Return the first NYSE trading day strictly after ``dt``, or None if beyond calendar end."""
    if len(calendar) == 0:
        raise ValueError("Trading calendar is empty.")

    ts = pd.Timestamp(dt)
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    ts_norm = ts.normalize()

    pos = int(calendar.searchsorted(ts_norm, side="right"))
    if pos >= len(calendar):
        return None
    return pd.Timestamp(calendar[pos])


def generate_walkforward_windows(
    start: date | str = "2010-01-01",
    end: date | str = "2021-12-31",
    formation_months: int = 12,
    trading_months: int = 6,
    step_months: int = 6,
    allow_heldout: bool = False,
    include_trailing_partial: bool = False,
) -> list[WalkForwardWindow]:
    """Generate non-overlapping trading windows paired with trailing formation windows.

    Every window's ``trade_end`` is verified against the development cut-off unless
    ``allow_heldout=True``. When ``include_trailing_partial=True``, a final window whose
    ``trade_start <= end`` but ``trade_end > end`` is truncated cleanly to ``end`` rather
    than dropped (used for held-out ending 2026-11-30).
    """
    end_dt = enforce_dev_cutoff(end, allow_heldout=allow_heldout)
    end_ts = pd.Timestamp(end_dt)
    cur_start = pd.Timestamp(start)

    windows: list[WalkForwardWindow] = []
    idx = 1
    while True:
        form_end = cur_start + pd.DateOffset(months=formation_months) - pd.Timedelta(days=1)
        trade_start = form_end + pd.Timedelta(days=1)
        trade_end = trade_start + pd.DateOffset(months=trading_months) - pd.Timedelta(days=1)
        if trade_end > end_ts:
            if include_trailing_partial and trade_start <= end_ts:
                label = f"W{idx:02d}_{cur_start.strftime('%Y%m')}_{form_end.strftime('%Y%m')}"
                windows.append(
                    WalkForwardWindow(
                        label=label,
                        form_start=cur_start,
                        form_end=form_end,
                        trade_start=trade_start,
                        trade_end=end_ts,
                    )
                )
            break
        label = f"W{idx:02d}_{cur_start.strftime('%Y%m')}_{form_end.strftime('%Y%m')}"
        windows.append(
            WalkForwardWindow(
                label=label,
                form_start=cur_start,
                form_end=form_end,
                trade_start=trade_start,
                trade_end=trade_end,
            )
        )
        cur_start = cur_start + pd.DateOffset(months=step_months)
        idx += 1
    return windows
