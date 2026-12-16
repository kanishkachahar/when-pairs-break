"""Strict SEC EDGAR acceptance timestamp (UTC->ET DST-aware) and market-open timing tests."""

from __future__ import annotations

import pandas as pd

from whenpairs.data.edgar import (
    ET_TZ,
    acceptance_to_usable_trading_day,
    is_filing_usable_for_close_signal,
    parse_acceptance_timestamp_et,
)


def _sample_nyse_calendar() -> pd.DatetimeIndex:
    """Synthetic NYSE calendar including DST boundary (Oct/Nov 2021) and Thanksgiving holiday."""
    days = pd.bdate_range("2021-10-25", "2021-12-15")
    # Remove US Thanksgiving Thursday 2021-11-25
    return days[days != pd.Timestamp("2021-11-25")]


def test_utc_to_et_conversion_handles_est_and_edt_and_sgml_format() -> None:
    """Verified against live SEC SGML headers: EST=UTC-5, EDT=UTC-4, 14-digit SGML=ET."""
    # EDT (Oct 28, 2021 -> UTC-4): 11:00:10Z == 07:00:10 EDT
    dt_edt = parse_acceptance_timestamp_et("2021-10-28T11:00:10.000Z")
    assert dt_edt.tzinfo == ET_TZ
    assert (dt_edt.year, dt_edt.month, dt_edt.day, dt_edt.hour, dt_edt.minute, dt_edt.second) == (
        2021,
        10,
        28,
        7,
        0,
        10,
    )

    # EST (Dec 8, 2021 -> UTC-5): 14:55:40Z == 09:55:40 EST
    dt_est = parse_acceptance_timestamp_et("2021-12-08T14:55:40.000Z")
    assert (dt_est.year, dt_est.month, dt_est.day, dt_est.hour, dt_est.minute, dt_est.second) == (
        2021,
        12,
        8,
        9,
        55,
        40,
    )

    # 14-digit SGML Eastern format
    dt_sgml = parse_acceptance_timestamp_et("20211208095540")
    assert dt_sgml == dt_est


def test_premarket_exact_open_intraday_afterhours_and_holiday_timing() -> None:
    """Filing becomes usable ONLY at the first trading day whose 09:30 ET open > acceptance."""
    cal = _sample_nyse_calendar()

    # 1) Pre-market EST (08:30:00 ET = 13:30:00Z on Wed 2021-12-08) -> usable SAME day 2021-12-08
    assert acceptance_to_usable_trading_day("2021-12-08T13:30:00.000Z", cal) == pd.Timestamp(
        "2021-12-08"
    )

    # 2) Exact 09:30:00 ET boundary (14:30:00Z EST) -> NOT strictly before open -> NEXT day 12-09
    assert acceptance_to_usable_trading_day("2021-12-08T14:30:00.000Z", cal) == pd.Timestamp(
        "2021-12-09"
    )

    # 3) Intraday EST (09:55:40 ET = 14:55:40Z) -> NEXT trading day 2021-12-09
    assert acceptance_to_usable_trading_day("2021-12-08T14:55:40.000Z", cal) == pd.Timestamp(
        "2021-12-09"
    )

    # 4) After-hours EST (16:58:47 ET = 21:58:47Z on Tue 2021-11-16) -> NEXT trading day 2021-11-17
    assert acceptance_to_usable_trading_day("2021-11-16T21:58:47.000Z", cal) == pd.Timestamp(
        "2021-11-17"
    )

    # 5) EDT (summer, UTC-4): 09:29:59 EDT (13:29:59Z) -> same day; 09:35:00 EDT (13:35:00Z) -> next
    assert acceptance_to_usable_trading_day("2021-10-28T13:29:59.000Z", cal) == pd.Timestamp(
        "2021-10-28"
    )
    assert acceptance_to_usable_trading_day("2021-10-28T13:35:00.000Z", cal) == pd.Timestamp(
        "2021-10-29"
    )

    # 6) Friday after-hours (2021-11-19 17:00 ET) -> Monday 2021-11-22
    assert acceptance_to_usable_trading_day("2021-11-19T22:00:00.000Z", cal) == pd.Timestamp(
        "2021-11-22"
    )

    # 7) Thanksgiving holiday filing (Thu 2021-11-25 08:00 ET) -> Friday 2021-11-26
    assert acceptance_to_usable_trading_day("2021-11-25T13:00:00.000Z", cal) == pd.Timestamp(
        "2021-11-26"
    )

    # 8) After calendar end (2021-12-15 16:30 ET) -> None
    assert acceptance_to_usable_trading_day("2021-12-15T21:30:00.000Z", cal) is None


def test_conservative_close_signal_rule_blocks_afterhours_leakage_and_enforces_lookback() -> None:
    """After-hours day-t filing MUST NOT be usable at day-t close; 5-day lookback enforced."""
    cal = _sample_nyse_calendar()

    # Pre-market on 2021-11-16 (08:15 ET) -> usable_open = 2021-11-16 -> usable at 11-16 close
    u_pre = acceptance_to_usable_trading_day("2021-11-16T13:15:00.000Z", cal)
    assert is_filing_usable_for_close_signal(u_pre, pd.Timestamp("2021-11-16"), cal, 5) is True

    # After-hours on 2021-11-16 (16:15 ET) -> usable_open = 2021-11-17 -> BLOCKED at 11-16 close!
    u_ah = acceptance_to_usable_trading_day("2021-11-16T21:15:00.000Z", cal)
    assert u_ah == pd.Timestamp("2021-11-17")
    assert is_filing_usable_for_close_signal(u_ah, pd.Timestamp("2021-11-16"), cal, 5) is False
    # Usable on 2021-11-17 close (lag 0) through 5 trading days later (2021-11-24, lag 5)
    assert is_filing_usable_for_close_signal(u_ah, pd.Timestamp("2021-11-17"), cal, 5) is True
    assert is_filing_usable_for_close_signal(u_ah, pd.Timestamp("2021-11-24"), cal, 5) is True
    # 6 trading days later (2021-11-26, since 11-25 is Thanksgiving) -> outside 5-day lookback
    assert is_filing_usable_for_close_signal(u_ah, pd.Timestamp("2021-11-26"), cal, 5) is False
