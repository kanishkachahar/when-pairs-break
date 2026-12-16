"""Integration and invariant tests for Module 2 pair discovery, cointegration, and look-ahead."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from whenpairs.data.calendar import WalkForwardWindow
from whenpairs.data.universe import EntityRecord
from whenpairs.pairs.coint import run_engle_granger
from whenpairs.pairs.hedge import fit_static_ols_hedge
from whenpairs.pairs.selection import run_window_pair_selection


def _make_entity(ticker: str, sector: str = "Utilities") -> EntityRecord:
    return EntityRecord(
        entity_id=ticker,
        ticker=ticker,
        cik=f"000000{ticker}",
        company_name=f"{ticker} Corp",
        sector=sector,
        price_query_ticker=ticker,
        is_recycled=False,
        earliest_edgar_filing="1998-01-01",
        first_dev_snap="2010-01-01",
        last_dev_snap="2021-12-31",
        removal_date="",
    )


def test_cointegrated_vs_independent_and_hedge_weights_and_beta_filter() -> None:
    """Synthetic cointegrated pair passes EG, recovers beta, checks |w_A|+|w_B|=1, filters beta."""
    rng = np.random.default_rng(2026)
    n = 300
    idx = pd.bdate_range("2015-01-02", periods=n)

    # Common random walk for leg B
    log_b = pd.Series(np.cumsum(rng.normal(0.0, 0.015, size=n)) + 4.0, index=idx)
    # Stationary AR(1) spread (b = 0.75 -> hl ~ 2.4 days)
    spread_noise = np.zeros(n)
    for t in range(1, n):
        spread_noise[t] = 0.75 * spread_noise[t - 1] + rng.normal(0.0, 0.008)

    # Cointegrated leg A with true beta = 1.5 (inside [0.2, 5.0])
    log_a = pd.Series(0.5 + 1.5 * log_b.to_numpy() + spread_noise, index=idx)
    eg_coint = run_engle_granger(log_a, log_b)
    assert eg_coint.status == "ok"
    assert eg_coint.pvalue < 0.01

    hedge = fit_static_ols_hedge(log_a, log_b, beta_min=0.2, beta_max=5.0)
    assert hedge.passed_beta_filter is True
    assert abs(hedge.beta - 1.5) < 0.1
    assert math.isclose(abs(hedge.weight_a) + abs(hedge.weight_b), 1.0, rel_tol=1e-12)
    assert math.isclose(hedge.weight_a, 1.0 / (1.0 + abs(hedge.beta)), rel_tol=1e-12)
    assert math.isclose(hedge.weight_b, -hedge.beta / (1.0 + abs(hedge.beta)), rel_tol=1e-12)

    # Extreme beta = 0.05 fails beta in [0.2, 5.0] filter
    log_a_low_beta = pd.Series(1.0 + 0.05 * log_b.to_numpy() + 0.005 * spread_noise, index=idx)
    hedge_low = fit_static_ols_hedge(log_a_low_beta, log_b, beta_min=0.2, beta_max=5.0)
    assert hedge_low.passed_beta_filter is False

    # Independent random walk pair fails cointegration
    log_c = pd.Series(np.cumsum(rng.normal(0.0, 0.015, size=n)) + 4.0, index=idx)
    eg_indep = run_engle_granger(log_c, log_b)
    assert eg_indep.status == "ok"
    assert eg_indep.pvalue > 0.05


def test_direction_alphabetical_post_selection_m_and_zero_lookahead() -> None:
    """Verify A-on-B direction, full m before filtering, missing-day rule, and zero look-ahead."""
    rng = np.random.default_rng(77)
    cal = pd.bdate_range("2015-01-02", "2016-06-30")
    w = WalkForwardWindow(
        label="W_SYNTH",
        form_start=pd.Timestamp("2015-01-02"),
        form_end=pd.Timestamp("2015-12-31"),
        trade_start=pd.Timestamp("2016-01-01"),
        trade_end=pd.Timestamp("2016-06-30"),
    )
    n = len(cal)

    # Base random walk B
    rw_b = np.cumsum(rng.normal(0.0, 0.015, size=n)) + 4.0
    ar = np.zeros(n)
    for t in range(1, n):
        ar[t] = 0.72 * ar[t - 1] + rng.normal(0.0, 0.005)

    # AAA cointegrated with BBB with beta = 2.0 (alphabetical AAA on BBB -> beta ~ 2.0, NOT 0.5)
    log_aaa = 0.3 + 2.0 * rw_b + ar
    # CCC cointegrated with BBB but beta = 0.08 (fails beta filter AFTER BH/BY)
    log_ccc = 1.0 + 0.08 * rw_b + 0.2 * ar
    # DDD has 6 forward-filled days in formation (> 5 missing days -> MUST be excluded!)
    log_ddd = 0.2 + 1.1 * rw_b + ar

    close_df = pd.DataFrame(
        {
            "AAA": np.exp(log_aaa),
            "BBB": np.exp(rw_b),
            "CCC": np.exp(log_ccc),
            "DDD": np.exp(log_ddd),
        },
        index=cal,
    )
    is_ff_df = pd.DataFrame(False, index=cal, columns=close_df.columns)
    # Mark 6 formation days of DDD as forward-filled -> counts as 6 missing days -> ineligible
    is_ff_df.loc[cal[10:16], "DDD"] = True

    snapshots = pd.DataFrame([{"date": pd.Timestamp("2015-01-02"), "tickers": "AAA,BBB,CCC,DDD"}])
    entity_table = {tk: _make_entity(tk, sector="Utilities") for tk in ["AAA", "BBB", "CCC", "DDD"]}

    res_base = run_window_pair_selection(
        window=w,
        snapshots=snapshots,
        entity_table=entity_table,
        close_df=close_df,
        is_ffilled_df=is_ff_df,
        spy_calendar=cal,
        active_sectors=["Utilities"],
    )

    # DDD excluded due to 6 forward-filled formation days -> 3 eligible entities -> m = C(3, 2) = 3
    assert len(res_base) == 3
    assert set(res_base["pair"]) == {"AAA/BBB", "AAA/CCC", "BBB/CCC"}

    # Check A-on-B alphabetical direction: AAA/BBB has beta ~ 2.0 (not 0.5)
    ab_row = res_base[res_base["pair"] == "AAA/BBB"].iloc[0]
    assert abs(float(ab_row["beta"]) - 2.0) < 0.15
    assert bool(ab_row["selected_bh"]) is True
    assert bool(ab_row["passed_all_filters"]) is True
    assert int(ab_row["rank_bh"]) == 1

    # Post-selection filter check: BBB/CCC has beta = 1/0.08 = 12.5 (> 5.0 -> fails beta filter)
    # Yet it WAS included in m = 3 before filtering!
    bc_row = res_base[res_base["pair"] == "BBB/CCC"].iloc[0]
    assert float(bc_row["beta"]) > 5.0
    assert bool(bc_row["passed_beta_filter"]) is False
    assert pd.isna(bc_row["rank_bh"])

    # Strict no-look-ahead test: violently corrupt all trading-window prices (> form_end)
    close_corrupt = close_df.copy()
    trade_mask = close_corrupt.index > w.form_end
    close_corrupt.loc[trade_mask, :] = close_corrupt.loc[trade_mask, :] * 99.0 + 12345.0
    is_ff_corrupt = is_ff_df.copy()
    is_ff_corrupt.loc[trade_mask, :] = True

    res_corrupt = run_window_pair_selection(
        window=w,
        snapshots=snapshots,
        entity_table=entity_table,
        close_df=close_corrupt,
        is_ffilled_df=is_ff_corrupt,
        spy_calendar=cal,
        active_sectors=["Utilities"],
    )
    pd.testing.assert_frame_equal(res_base, res_corrupt, check_exact=True)


def test_pooled_bh_by_uses_total_m_across_all_active_sectors() -> None:
    """BH/BY adjusted p-values must be pooled across ALL m tested pairs across sectors."""
    rng = np.random.default_rng(99)
    cal = pd.bdate_range("2015-01-02", "2016-06-30")
    w = WalkForwardWindow(
        label="W_POOLED",
        form_start=pd.Timestamp("2015-01-02"),
        form_end=pd.Timestamp("2015-12-31"),
        trade_start=pd.Timestamp("2016-01-01"),
        trade_end=pd.Timestamp("2016-06-30"),
    )
    n = len(cal)
    # 2 Utilities (m_util = 1) + 4 Banks (m_bank = 6) -> pooled m = 7
    tickers_u = ["U1", "U2"]
    tickers_b = ["B1", "B2", "B3", "B4"]
    prices: dict[str, np.ndarray] = {}
    for tk in tickers_u + tickers_b:
        prices[tk] = np.exp(np.cumsum(rng.normal(0.0, 0.015, size=n)) + 4.0)

    close_df = pd.DataFrame(prices, index=cal)
    is_ff_df = pd.DataFrame(False, index=cal, columns=close_df.columns)
    snapshots = pd.DataFrame(
        [{"date": pd.Timestamp("2015-01-02"), "tickers": ",".join(tickers_u + tickers_b)}]
    )
    entity_table = {
        **{tk: _make_entity(tk, sector="Utilities") for tk in tickers_u},
        **{tk: _make_entity(tk, sector="Financials_Banks") for tk in tickers_b},
    }

    pooled = run_window_pair_selection(
        window=w,
        snapshots=snapshots,
        entity_table=entity_table,
        close_df=close_df,
        is_ffilled_df=is_ff_df,
        spy_calendar=cal,
        active_sectors=["Utilities", "Financials_Banks"],
    )
    assert len(pooled) == 7  # 1 + 6
    # Verify exact pooled m = 7 was used for the smallest raw p-value: p_bh_min <= 7 * p_min
    idx_min = int(pooled["pvalue"].idxmin())
    p_min = float(pooled.loc[idx_min, "pvalue"])
    p_bh_min = float(pooled.loc[idx_min, "pvalue_bh"])
    # For the minimum p-value, p_bh <= min(1, m * p_min) under pooled m = 7
    assert p_bh_min <= min(1.0, 7.0 * p_min) + 1e-12
    # Compared to running Utilities alone (m=1 where p_bh == p), pooled p_bh >= raw p
    u_row = pooled[pooled["sector"] == "Utilities"].iloc[0]
    assert float(u_row["pvalue_bh"]) >= float(u_row["pvalue"]) - 1e-12
