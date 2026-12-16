"""Tests for SPY-derived NYSE trading calendar and walk-forward window generation."""

from __future__ import annotations

import pandas as pd
import pytest

from whenpairs.data.calendar import (
    extract_spy_calendar,
    generate_walkforward_windows,
    next_trading_day,
)


def test_extract_spy_calendar_and_next_trading_day() -> None:
    # Includes Friday -> skips Sat/Sun + Monday MLK Day -> Tuesday
    dates = pd.to_datetime(["2021-01-14", "2021-01-15", "2021-01-19", "2021-01-20"])
    spy = pd.DataFrame({"Close": [378.0, 375.7, 378.6, 383.9]}, index=dates)
    cal = extract_spy_calendar(spy)

    assert len(cal) == 4
    assert next_trading_day("2021-01-14", cal) == pd.Timestamp("2021-01-15")
    # Signal at Friday close fills at Tuesday open (skipping weekend + Monday holiday)
    assert next_trading_day("2021-01-15", cal) == pd.Timestamp("2021-01-19")
    # Weekend date also maps to Tuesday open
    assert next_trading_day("2021-01-17", cal) == pd.Timestamp("2021-01-19")
    # Beyond calendar returns None
    assert next_trading_day("2021-01-20", cal) is None


def test_extract_spy_calendar_rejects_non_positive() -> None:
    spy = pd.DataFrame({"Close": [100.0, 0.0]}, index=pd.to_datetime(["2021-01-04", "2021-01-05"]))
    with pytest.raises(ValueError, match="non-positive"):
        extract_spy_calendar(spy)


def test_generate_22_dev_walkforward_windows() -> None:
    windows = generate_walkforward_windows(start="2010-01-01", end="2021-12-31")
    assert len(windows) == 22
    assert windows[0].form_start == pd.Timestamp("2010-01-01")
    assert windows[0].form_end == pd.Timestamp("2010-12-31")
    assert windows[0].trade_start == pd.Timestamp("2011-01-01")
    assert windows[0].trade_end == pd.Timestamp("2011-06-30")
    assert windows[-1].form_start == pd.Timestamp("2020-07-01")
    assert windows[-1].form_end == pd.Timestamp("2021-06-30")
    assert windows[-1].trade_end == pd.Timestamp("2021-12-31")
    # Strictly non-overlapping trading windows
    for w_prev, w_next in zip(windows[:-1], windows[1:], strict=True):
        assert w_prev.trade_end < w_next.trade_start


def test_include_trailing_partial_preserves_dev_and_closes_heldout_w10_flat() -> None:
    """Dev stays 22 windows with flag off; held-out W10 trades Jul-Nov 2026 and exits flat."""
    from whenpairs.backtest.engine import BacktestConfig, run_window_backtest
    from whenpairs.backtest.signals import PairSpec, SignalAction

    dev_default = generate_walkforward_windows("2010-01-01", "2021-12-31", allow_heldout=False)
    dev_explicit = generate_walkforward_windows(
        "2010-01-01", "2021-12-31", allow_heldout=False, include_trailing_partial=False
    )
    assert dev_default == dev_explicit
    assert len(dev_default) == 22
    assert dev_default[-1].trade_end == pd.Timestamp("2021-12-31")

    ho_windows = generate_walkforward_windows(
        "2021-01-01", "2026-11-30", allow_heldout=True, include_trailing_partial=True
    )
    assert len(ho_windows) == 10
    w10 = ho_windows[-1]
    assert w10.label == "W10_202507_202606"
    assert w10.trade_start == pd.Timestamp("2026-07-01")
    assert w10.trade_end == pd.Timestamp("2026-11-30")

    # Open position in W10 must exit flat (EXIT_WINDOW_END) on the last real trading day
    cal = pd.bdate_range("2026-07-01", "2026-11-30")
    p_a = pd.Series(100.0, index=cal)
    p_b = pd.Series(100.0, index=cal)
    # Trigger entry near window end so only EXIT_WINDOW_END can close it
    p_a.iloc[-4:] = 100.0 * 1.04  # log(1.04)/0.02 ~ +1.96 -> ENTER_SHORT_SPREAD
    open_df = pd.DataFrame({"AAA": p_a, "BBB": p_b}, index=cal)
    close_df = open_df.copy()
    ff_df = pd.DataFrame(False, index=cal, columns=["AAA", "BBB"])
    tbill = pd.Series(0.0, index=cal)
    pair = PairSpec(
        window=w10.label,
        sector="Utilities",
        pair="AAA/BBB",
        entity_a="AAA",
        entity_b="BBB",
        price_ticker_a="AAA",
        price_ticker_b="BBB",
        beta=1.0,
        spread_mean=0.0,
        spread_std=0.02,
        weight_a=0.5,
        weight_b=-0.5,
        half_life_days=20.0,
        pvalue=0.01,
        rank=1,
    )
    res = run_window_backtest(
        [pair], w10, open_df, close_df, ff_df, tbill, cal, BacktestConfig(z_in=1.5, z_stop=3.0)
    )
    assert len(res.trades_df) == 1
    assert res.trades_df.iloc[0]["exit_reason"] == SignalAction.EXIT_WINDOW_END.value
    assert pd.Timestamp(res.trades_df.iloc[0]["exit_date"]) == cal[-1]
    assert int(res.daily_df.iloc[-1]["n_open_pairs"]) == 0
