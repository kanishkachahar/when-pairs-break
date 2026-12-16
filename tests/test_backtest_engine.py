"""Unit tests for Module 3 backtest engine accounting, halt/delisting, lockouts, and invariants."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from whenpairs.backtest.engine import BacktestConfig, run_window_backtest
from whenpairs.backtest.signals import PairSpec, SignalAction
from whenpairs.data.calendar import WalkForwardWindow


def _make_pair(
    entity_a: str = "AAA",
    entity_b: str = "BBB",
    beta: float = 1.0,
    spread_mean: float = 0.0,
    spread_std: float = 0.05,
    half_life_days: float = 10.0,
    pvalue: float = 0.001,
    rank: int = 1,
    sector: str = "Utilities",
) -> PairSpec:
    wa = 1.0 / (1.0 + abs(beta))
    wb = -beta / (1.0 + abs(beta))
    return PairSpec(
        window="W_TEST",
        sector=sector,
        pair=f"{entity_a}/{entity_b}",
        entity_a=entity_a,
        entity_b=entity_b,
        price_ticker_a=entity_a,
        price_ticker_b=entity_b,
        beta=beta,
        spread_mean=spread_mean,
        spread_std=spread_std,
        weight_a=wa,
        weight_b=wb,
        half_life_days=half_life_days,
        pvalue=pvalue,
        rank=rank,
    )


def _window_for(cal: pd.DatetimeIndex) -> WalkForwardWindow:
    return WalkForwardWindow(
        label="W_TEST",
        form_start=cal[0] - pd.Timedelta(days=365),
        form_end=cal[0] - pd.Timedelta(days=1),
        trade_start=cal[0],
        trade_end=cal[-1],
    )


def test_two_day_hand_calculated_pnl_costs_borrow_cash_and_reconciliation() -> None:
    """Hand-computed PnL, 10bps costs, 1%/252 short borrow, T-bill cash, and reconciliation."""
    cal = pd.bdate_range("2015-01-05", periods=5)
    # beta = 1.0, spread_mean = 0.0, spread_std = 0.05 -> w_A = +0.5, w_B = -0.5
    # Day 0 close: A=90, B=100 -> log(90/100) = -0.10536 -> z = -2.107 <= -2.0 -> ENTER_LONG_SPREAD
    # Day 1 open: fill A=90, B=100; Day 1 close: A=100, B=100 -> z=0 -> EXIT_MEAN_REVERT
    # Day 2 open: exit at A=102, B=98
    open_df = pd.DataFrame(
        {"AAA": [100.0, 90.0, 102.0, 102.0, 102.0], "BBB": [100.0, 100.0, 98.0, 98.0, 98.0]},
        index=cal,
    )
    close_df = pd.DataFrame(
        {"AAA": [90.0, 100.0, 102.0, 102.0, 102.0], "BBB": [100.0, 100.0, 98.0, 98.0, 98.0]},
        index=cal,
    )
    is_ff = pd.DataFrame(False, index=cal, columns=["AAA", "BBB"])
    rf_val = 0.0001  # 1 bp/day T-bill
    tbill = pd.Series(rf_val, index=cal)

    pair = _make_pair(beta=1.0, spread_mean=0.0, spread_std=0.05, half_life_days=10.0)
    cfg = BacktestConfig(
        z_in=2.0,
        z_out=0.0,
        z_stop=3.0,
        max_open_pairs=20,
        slot_weight=0.05,
        cost_bps_per_side=10.0,
        borrow_annual_rate=0.01,
    )
    res = run_window_backtest(
        pairs=[pair],
        window=_window_for(cal),
        open_df=open_df,
        close_df=close_df,
        is_ffilled_df=is_ff,
        tbill_daily=tbill,
        spy_calendar=cal,
        config=cfg,
        start_equity=1.0,
    )

    assert len(res.trades_df) == 1
    tr = res.trades_df.iloc[0]
    assert tr["entry_date"] == cal[1]
    assert tr["exit_date"] == cal[2]
    assert tr["exit_reason"] == SignalAction.EXIT_MEAN_REVERT.value
    assert bool(tr["is_stop_out"]) is False
    assert int(tr["holding_days"]) == 1

    # Hand calculation:
    # Day 0: 100% idle cash -> eq0 = 1.0 * (1 + 0.0001) = 1.0001
    eq0 = 1.0 + rf_val
    # Day 1 open: notional = 0.05 * eq0; long A = +0.5*notional @ 90; short B = -0.5*notional @ 100
    notional = 0.05 * eq0
    shares_a = (0.5 * notional) / 90.0
    shares_b = (-0.5 * notional) / 100.0
    entry_cost = 0.001 * notional
    # Day 1 close: A=100, B=100
    mtm1 = shares_a * (100.0 - 90.0) + shares_b * (100.0 - 100.0)
    borrow1 = (0.01 / 252.0) * (-shares_b * 100.0)
    idle1 = (eq0 - entry_cost) - notional
    cash1 = idle1 * rf_val
    eq1 = eq0 - entry_cost + mtm1 - borrow1 + cash1

    # Day 2 open: exit at A=102, B=98 (no borrow on exit day; freed cash earns T-bill on Day 2)
    overnight2 = shares_a * (102.0 - 100.0) + shares_b * (98.0 - 100.0)
    exit_gross = abs(shares_a * 102.0) + abs(shares_b * 98.0)
    exit_cost = 0.001 * exit_gross
    eq2_open = eq1 + overnight2 - exit_cost
    cash2 = eq2_open * rf_val
    eq2 = eq2_open + cash2

    expected_gross_pnl = shares_a * (102.0 - 90.0) + shares_b * (98.0 - 100.0)
    expected_net_pnl = expected_gross_pnl - (entry_cost + exit_cost) - borrow1

    assert math.isclose(float(tr["gross_pnl"]), expected_gross_pnl, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(float(tr["costs"]), entry_cost + exit_cost, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(float(tr["borrow"]), borrow1, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(float(tr["net_pnl"]), expected_net_pnl, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(float(res.daily_df.iloc[1]["equity"]), eq1, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(float(res.daily_df.iloc[2]["equity"]), eq2, rel_tol=1e-12, abs_tol=1e-12)

    # Exact portfolio-to-trade reconciliation to 1e-12
    assert math.isclose(
        float(res.daily_df["daily_trade_pnl"].sum()),
        float(res.trades_df["net_pnl"].sum()),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert math.isclose(
        float(res.summary["end_equity"]) - 1.0,
        float(res.trades_df["net_pnl"].sum()) + float(res.daily_df["daily_cash_income"].sum()),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )


def test_next_open_execution_and_zero_lookahead() -> None:
    """Mutating prices strictly after day t+1 must never alter day t+1 fill or equity."""
    cal = pd.bdate_range("2016-01-04", periods=8)
    open_df = pd.DataFrame(
        {"AAA": [100.0, 90.0, 95.0, 100.0, 101.0, 102.0, 103.0, 104.0], "BBB": [100.0] * 8},
        index=cal,
    )
    close_df = pd.DataFrame(
        {"AAA": [90.0, 94.0, 100.0, 101.0, 102.0, 103.0, 104.0, 105.0], "BBB": [100.0] * 8},
        index=cal,
    )
    is_ff = pd.DataFrame(False, index=cal, columns=["AAA", "BBB"])
    tbill = pd.Series(0.0, index=cal)
    pair = _make_pair()
    cfg = BacktestConfig()

    base = run_window_backtest([pair], _window_for(cal), open_df, close_df, is_ff, tbill, cal, cfg)

    open_pert = open_df.copy()
    close_pert = close_df.copy()
    open_pert.iloc[3:, :] = 999.0
    close_pert.iloc[3:, :] = 999.0
    pert = run_window_backtest(
        [pair], _window_for(cal), open_pert, close_pert, is_ff, tbill, cal, cfg
    )

    pd.testing.assert_frame_equal(
        base.daily_df.iloc[:3].reset_index(drop=True),
        pert.daily_df.iloc[:3].reset_index(drop=True),
        check_exact=True,
    )


def test_forward_filled_day_forbids_signals_and_fills() -> None:
    """No signal may be generated on an ffilled close, and no fill may occur on an ffilled open."""
    cal = pd.bdate_range("2016-02-01", periods=6)
    # Day 0 close triggers entry (z = -2.1), Day 1 open would fill
    open_df = pd.DataFrame(
        {"AAA": [100.0, 90.0, 90.0, 100.0, 100.0, 100.0], "BBB": [100.0] * 6}, index=cal
    )
    close_df = pd.DataFrame(
        {"AAA": [90.0, 90.0, 100.0, 100.0, 100.0, 100.0], "BBB": [100.0] * 6}, index=cal
    )
    tbill = pd.Series(0.0, index=cal)
    pair = _make_pair()
    cfg = BacktestConfig()

    # Case 1: signal day (Day 0) is forward-filled -> 0 trades (no signal generated on Day 0;
    # set Day 1 close=100 so Day 1 does not independently trigger an entry)
    close_c1 = close_df.copy()
    close_c1.loc[cal[1], "AAA"] = 100.0
    ff_c1 = pd.DataFrame(False, index=cal, columns=["AAA", "BBB"])
    ff_c1.loc[cal[0], "AAA"] = True
    res_c1 = run_window_backtest(
        [pair], _window_for(cal), open_df, close_c1, ff_c1, tbill, cal, cfg
    )
    assert len(res_c1.trades_df) == 0

    # Case 2: signal day (Day 0) real, fill day (Day 1) forward-filled -> open fill blocked
    ff_c2 = pd.DataFrame(False, index=cal, columns=["AAA", "BBB"])
    ff_c2.loc[cal[1], "AAA"] = True
    res_c2 = run_window_backtest(
        [pair], _window_for(cal), open_df, close_c1, ff_c2, tbill, cal, cfg
    )
    assert len(res_c2.trades_df) == 0


def test_stop_loss_lockout_for_rest_of_window_and_rq4_flag() -> None:
    """After EXIT_STOP_LOSS, pair is locked out for rest of window and flagged is_stop_out."""
    cal = pd.bdate_range("2016-03-01", periods=10)
    # Day 0 close: A=90 (z=-2.11) -> enters long spread at Day 1 open
    # Day 1 close: A=84 (z = -3.49 <= -3.0) -> EXIT_STOP_LOSS at Day 2 open -> LOCKED OUT
    # Days 3..7: A oscillates back to 90 (z=-2.11, normally an entry!) -> MUST NOT RE-ENTER!
    a_close = [90.0, 84.0, 88.0, 90.0, 100.0, 90.0, 100.0, 90.0, 100.0, 100.0]
    a_open = [100.0, 90.0, 84.0, 88.0, 90.0, 100.0, 90.0, 100.0, 90.0, 100.0]
    open_df = pd.DataFrame({"AAA": a_open, "BBB": [100.0] * 10}, index=cal)
    close_df = pd.DataFrame({"AAA": a_close, "BBB": [100.0] * 10}, index=cal)
    is_ff = pd.DataFrame(False, index=cal, columns=["AAA", "BBB"])
    tbill = pd.Series(0.0, index=cal)

    pair = _make_pair(beta=1.0, spread_mean=0.0, spread_std=0.05, half_life_days=10.0)
    cfg = BacktestConfig(z_in=2.0, z_out=0.0, z_stop=3.0)

    res = run_window_backtest([pair], _window_for(cal), open_df, close_df, is_ff, tbill, cal, cfg)
    assert len(res.trades_df) == 1
    tr = res.trades_df.iloc[0]
    assert tr["exit_reason"] == SignalAction.EXIT_STOP_LOSS.value
    assert bool(tr["is_stop_out"]) is True
    assert tr["exit_date"] == cal[2]


def test_eight_day_interior_halt_no_haircut_holds_and_counts_time_stop() -> None:
    """8-day interior NaN halt holds with zero haircut, counts time stop, exits at resume open."""
    cal = pd.bdate_range("2017-01-03", periods=15)
    # half_life = 3.0 -> time_stop = ceil(2 * 3.0) = 6 trading days
    # Day 0 close: A=90 -> ENTER_LONG_SPREAD at Day 1 open
    # Days 2..9 (8 trading days): AAA is halted (NaN, is_ffilled=False), resumes on Day 10 at A=96!
    # Because AAA has real prices on Days 10..14, Days 2..9 are an INTERIOR HALT, NOT a delisting!
    # Time stop reaches holding_days=6 on Day 6 (during halt), defers through Days 7..9, and
    # executes EXIT_TIME_STOP at Day 10 open (A=96) with ZERO delisting haircut!
    a_open = [100.0, 90.0] + [float("nan")] * 8 + [96.0, 98.0, 99.0, 100.0, 100.0]
    a_close = [90.0, 91.0] + [float("nan")] * 8 + [97.0, 98.0, 99.0, 100.0, 100.0]
    open_df = pd.DataFrame({"AAA": a_open, "BBB": [100.0] * 15}, index=cal)
    close_df = pd.DataFrame({"AAA": a_close, "BBB": [100.0] * 15}, index=cal)
    is_ff = pd.DataFrame(False, index=cal, columns=["AAA", "BBB"])
    tbill = pd.Series(0.0, index=cal)

    pair = _make_pair(beta=1.0, spread_mean=0.0, spread_std=0.05, half_life_days=3.0)
    cfg = BacktestConfig(delisting_scenario="-1.00")

    res = run_window_backtest([pair], _window_for(cal), open_df, close_df, is_ff, tbill, cal, cfg)
    assert len(res.trades_df) == 1
    tr = res.trades_df.iloc[0]

    # Must NOT be treated as a delisting, zero delisting loss, exited at resume Day 10 open
    assert tr["exit_reason"] == SignalAction.EXIT_TIME_STOP.value
    assert bool(tr["is_stop_out"]) is False
    assert float(tr["delisting_loss"]) == 0.0
    assert bool(tr["had_interior_halt"]) is True
    assert tr["entry_date"] == cal[1]
    assert tr["exit_date"] == cal[10]
    assert math.isclose(float(tr["exit_price_a"]), 96.0, rel_tol=1e-12)
    # Held open through all 8 halted days (Days 1..9 inclusive = 9 holding days)
    assert int(tr["holding_days"]) == 9
    assert int(res.daily_df.iloc[5]["n_open_pairs"]) == 1
    assert math.isclose(
        float(res.daily_df["daily_trade_pnl"].sum()),
        float(res.trades_df["net_pnl"].sum()),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )


def test_adverse_delisting_scenarios_hurt_both_long_and_short_legs() -> None:
    """Delisting scenarios (-0.30, -1.00) must book an ADVERSE loss on BOTH long and short legs."""
    cal = pd.bdate_range("2017-06-01", periods=6)
    tbill = pd.Series(0.0, index=cal)
    is_ff = pd.DataFrame(False, index=cal, columns=["AAA", "BBB"])
    pair = _make_pair(beta=1.0, spread_mean=0.0, spread_std=0.05, half_life_days=10.0)

    # Scenario A: LONG AAA, SHORT BBB; AAA delists permanently after Day 1 (Days 2..5 NaN)
    open_long_delist = pd.DataFrame(
        {"AAA": [100.0, 90.0, np.nan, np.nan, np.nan, np.nan], "BBB": [100.0] * 6},
        index=cal,
    )
    close_long_delist = pd.DataFrame(
        {"AAA": [90.0, 90.0, np.nan, np.nan, np.nan, np.nan], "BBB": [100.0] * 6},
        index=cal,
    )

    # Scenario B: SHORT AAA, LONG BBB (Day 0 close A=111 -> z=+2.09 -> ENTER_SHORT_SPREAD);
    # AAA delists permanently after Day 1 (Days 2..5 NaN)
    open_short_delist = pd.DataFrame(
        {"AAA": [100.0, 111.0, np.nan, np.nan, np.nan, np.nan], "BBB": [100.0] * 6},
        index=cal,
    )
    close_short_delist = pd.DataFrame(
        {"AAA": [111.0, 111.0, np.nan, np.nan, np.nan, np.nan], "BBB": [100.0] * 6},
        index=cal,
    )

    for label, odf, cdf, expected_dir in [
        ("long_leg_delist", open_long_delist, close_long_delist, 1),
        ("short_leg_delist", open_short_delist, close_short_delist, -1),
    ]:
        pnls: dict[str, float] = {}
        for scen in ("last_price", "-0.30", "-1.00"):
            cfg = BacktestConfig(
                cost_bps_per_side=0.0, borrow_annual_rate=0.0, delisting_scenario=scen
            )
            res = run_window_backtest([pair], _window_for(cal), odf, cdf, is_ff, tbill, cal, cfg)
            assert len(res.trades_df) == 1, label
            tr = res.trades_df.iloc[0]
            assert int(tr["direction"]) == expected_dir
            assert tr["exit_reason"] == SignalAction.EXIT_DELISTED.value
            assert bool(tr["is_stop_out"]) is False
            assert tr["exit_date"] == cal[2]
            pnls[scen] = float(tr["net_pnl"])
            # Exact reconciliation even with delisting loss
            assert math.isclose(
                float(res.daily_df["daily_trade_pnl"].sum()),
                float(tr["net_pnl"]),
                rel_tol=1e-12,
                abs_tol=1e-12,
            )

        # Leg A notional is 0.5 * 0.05 = 0.025 (half of 5% slot)
        assert math.isclose(pnls["last_price"], 0.0, abs_tol=1e-12)
        assert math.isclose(pnls["-0.30"], -0.30 * 0.025, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(pnls["-1.00"], -1.00 * 0.025, rel_tol=1e-12, abs_tol=1e-12)
        assert pnls["-1.00"] < pnls["-0.30"] < pnls["last_price"]


def test_twenty_slot_cap_tie_breaker_and_shared_leg_exposure_diagnostic() -> None:
    """25 entries admit top-20 by (pvalue, hl, alphabetical) and track shared-leg exposure."""
    cal = pd.bdate_range("2018-01-02", periods=5)
    # Shared anchor stock "ANCH" paired with 25 distinct stocks "S00".."S24"
    # Day 0 close: ANCH=90, all S_k=100 -> all 25 trigger ENTER_LONG_SPREAD simultaneously
    cols = ["ANCH"] + [f"S{k:02d}" for k in range(25)]
    open_data = {c: [100.0] * 5 for c in cols}
    close_data = {c: [100.0] * 5 for c in cols}
    open_data["ANCH"] = [100.0, 90.0, 90.0, 90.0, 90.0]
    close_data["ANCH"] = [90.0, 90.0, 90.0, 90.0, 90.0]

    open_df = pd.DataFrame(open_data, index=cal)
    close_df = pd.DataFrame(close_data, index=cal)
    is_ff = pd.DataFrame(False, index=cal, columns=cols)
    tbill = pd.Series(0.0, index=cal)

    # Reverse order in input list to confirm tie-breaker sorting works independently of list order
    pairs = [
        _make_pair(
            entity_a="ANCH",
            entity_b=f"S{k:02d}",
            pvalue=0.001 + 0.0001 * k,
            half_life_days=5.0 + k,
            rank=k + 1,
        )
        for k in reversed(range(25))
    ]
    cfg = BacktestConfig(
        max_open_pairs=20, slot_weight=0.05, cost_bps_per_side=0.0, borrow_annual_rate=0.0
    )
    res = run_window_backtest(pairs, _window_for(cal), open_df, close_df, is_ff, tbill, cal, cfg)

    # Exactly 20 trades admitted: S00..S19 (top 20 lowest p-values)
    assert len(res.trades_df) == 20
    admitted = sorted(res.trades_df["entity_b"].tolist())
    assert admitted == [f"S{k:02d}" for k in range(20)]
    # All 20 slots are long ANCH (0.5 * 0.05 = 0.025 each -> 20 * 0.025 = 0.50 net exposure)
    assert math.isclose(float(res.summary["max_single_stock_abs_net_exp"]), 0.50, rel_tol=1e-9)


def test_zero_pair_window_earns_exact_tbill_and_veto_hook() -> None:
    """Zero-pair window earns exact compounded T-bill; veto hook blocks entries cleanly."""
    cal = pd.bdate_range("2018-07-02", periods=5)
    rf = 0.0002
    tbill = pd.Series(rf, index=cal)
    open_df = pd.DataFrame(
        {"AAA": [100.0, 90.0, 100.0, 100.0, 100.0], "BBB": [100.0] * 5}, index=cal
    )
    close_df = pd.DataFrame(
        {"AAA": [90.0, 100.0, 100.0, 100.0, 100.0], "BBB": [100.0] * 5}, index=cal
    )
    is_ff = pd.DataFrame(False, index=cal, columns=["AAA", "BBB"])
    cfg = BacktestConfig()

    # Zero pairs
    res_zero = run_window_backtest([], _window_for(cal), open_df, close_df, is_ff, tbill, cal, cfg)
    assert len(res_zero.trades_df) == 0
    assert bool(res_zero.summary["zero_pair_window"]) is True
    assert math.isclose(float(res_zero.summary["end_equity"]), (1.0 + rf) ** 5, rel_tol=1e-12)

    # Veto hook blocks entry on Day 0
    pair = _make_pair()
    res_veto = run_window_backtest(
        [pair],
        _window_for(cal),
        open_df,
        close_df,
        is_ff,
        tbill,
        cal,
        cfg,
        entry_veto_fn=lambda p, d: p.pair == "AAA/BBB" and d == cal[0],
    )
    assert len(res_veto.trades_df) == 0
    assert len(res_veto.vetoed_signals_df) == 1
    assert res_veto.vetoed_signals_df.iloc[0]["signal_date"] == cal[0]


def test_time_stop_disarm_prevents_cms_xel_churn_and_resets_on_reversion_or_sign_flip() -> None:
    """CMS/XEL-style un-reverted episode yields 1 trade; re-arms on |z|<=z_out or sign flip."""
    # Case 1: CMS/XEL-style persistent z ~ +2.4 for 30 days (half_life=3.17 -> time_stop=7)
    # Without reset rule this would churn 4 consecutive trades; WITH rule -> EXACTLY 1 trade!
    cal1 = pd.bdate_range("2012-02-01", periods=30)
    # A=112.75, B=100 -> log(1.1275)/0.05 = +2.40 (between z_in=2.0 and z_stop=4.0)
    open1 = pd.DataFrame({"CMS": [112.75] * 30, "XEL": [100.0] * 30}, index=cal1)
    close1 = pd.DataFrame({"CMS": [112.75] * 30, "XEL": [100.0] * 30}, index=cal1)
    ff1 = pd.DataFrame(False, index=cal1, columns=["CMS", "XEL"])
    tbill1 = pd.Series(0.0, index=cal1)
    pair = _make_pair(
        entity_a="CMS",
        entity_b="XEL",
        beta=1.0,
        spread_mean=0.0,
        spread_std=0.05,
        half_life_days=3.17,
    )
    cfg = BacktestConfig(z_in=2.0, z_out=0.0, z_stop=4.0)

    res1 = run_window_backtest([pair], _window_for(cal1), open1, close1, ff1, tbill1, cal1, cfg)
    assert len(res1.trades_df) == 1
    assert res1.trades_df.iloc[0]["exit_reason"] == SignalAction.EXIT_TIME_STOP.value
    assert int(res1.trades_df.iloc[0]["holding_days"]) == 7

    # Case 2: Re-arms after |z| <= z_out (A returns to 100 on Day 12 -> z=0), then diverges again
    # on Day 14 (A=112.75 -> z=+2.4) -> produces exactly 2 trades!
    a2 = [112.75] * 12 + [100.0, 100.0] + [112.75] * 16
    open2 = pd.DataFrame({"CMS": a2, "XEL": [100.0] * 30}, index=cal1)
    close2 = pd.DataFrame({"CMS": a2, "XEL": [100.0] * 30}, index=cal1)
    res2 = run_window_backtest([pair], _window_for(cal1), open2, close2, ff1, tbill1, cal1, cfg)
    assert len(res2.trades_df) == 2
    assert res2.trades_df.iloc[0]["exit_reason"] == SignalAction.EXIT_TIME_STOP.value
    assert res2.trades_df.iloc[1]["entry_date"] == cal1[15]

    # Case 3: Sign flip without ever closing at |z| <= 0: A jumps from 112.75 (z=+2.4) straight
    # to 89.0 (z=-2.33) on Day 12 -> z changes sign vs entry_z (+2.4) -> re-arms and enters long!
    a3 = [112.75] * 12 + [89.0] * 18
    open3 = pd.DataFrame({"CMS": a3, "XEL": [100.0] * 30}, index=cal1)
    close3 = pd.DataFrame({"CMS": a3, "XEL": [100.0] * 30}, index=cal1)
    res3 = run_window_backtest([pair], _window_for(cal1), open3, close3, ff1, tbill1, cal1, cfg)
    assert len(res3.trades_df) == 2
    assert int(res3.trades_df.iloc[0]["direction"]) == -1
    assert int(res3.trades_df.iloc[1]["direction"]) == 1
    assert res3.trades_df.iloc[1]["entry_date"] == cal1[13]


def test_pair_explorer_spread_and_z_matches_ledger_entry_z() -> None:
    """Plotted z-score from compute_pair_spread_and_z matches ledger entry_z (no double alpha)."""
    from whenpairs.backtest.signals import compute_pair_spread_and_z
    from whenpairs.config import REPO_ROOT

    # 1) Synthetic check with large non-zero alpha (= spread_mean = -1.5)
    idx = pd.bdate_range("2020-01-02", periods=5)
    beta = 0.85
    s_mean = -1.50
    s_std = 0.04
    cb = pd.Series([50.0] * 5, index=idx)
    target_z = np.array([-2.0, -1.0, 0.0, 1.5, 2.5])
    ca = pd.Series(np.exp(s_mean + target_z * s_std + beta * np.log(cb)), index=idx)
    spread, z = compute_pair_spread_and_z(ca, cb, beta=beta, spread_mean=s_mean, spread_std=s_std)
    np.testing.assert_allclose(z.to_numpy(), target_z, atol=1e-12)
    np.testing.assert_allclose(spread.to_numpy(), s_mean + target_z * s_std, atol=1e-12)

    # 2) Empirical check on frozen dev ledger for KR/WMT W01 (-1.83 and +1.84)
    proc = REPO_ROOT / "data" / "processed"
    close_p = proc / "close_prices_dev.parquet"
    form_p = proc / "pairs_formation_dev.parquet"
    tr_p = proc / "backtest_dev" / "trades_naive.parquet"
    if close_p.exists() and form_p.exists() and tr_p.exists():
        close_df = pd.read_parquet(close_p)
        form_df = pd.read_parquet(form_p)
        tr_df = pd.read_parquet(tr_p)

        prow = form_df[
            (form_df["window"] == "W01_201001_201012") & (form_df["pair"] == "KR/WMT")
        ].iloc[0]
        kw_trades = tr_df[
            (tr_df["window"] == "W01_201001_201012") & (tr_df["pair"] == "KR/WMT")
        ].sort_values("signal_date")
        assert len(kw_trades) == 2

        _sp, z_ser = compute_pair_spread_and_z(
            close_df[str(prow["price_ticker_a"])],
            close_df[str(prow["price_ticker_b"])],
            beta=float(prow["beta"]),
            spread_mean=float(prow["spread_mean"]),
            spread_std=float(prow["spread_std"]),
        )
        plotted_zs: list[float] = []
        for _, trow in kw_trades.iterrows():
            sig_dt = pd.Timestamp(trow["signal_date"])
            z_at_sig = float(z_ser.loc[sig_dt])
            assert math.isclose(z_at_sig, float(trow["entry_z"]), abs_tol=1e-10)
            plotted_zs.append(round(z_at_sig, 2))
        assert plotted_zs == [-1.83, 1.84]
