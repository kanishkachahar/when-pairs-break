"""Unit tests for Module 6: Event Study [-5, +20], RQ4 causality, Option A veto, matched placebo."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from whenpairs.backtest.engine import BacktestConfig, run_window_backtest
from whenpairs.backtest.signals import PairSpec
from whenpairs.backtest.walkforward import run_walkforward_backtest
from whenpairs.data.calendar import WalkForwardWindow
from whenpairs.data.universe import EntityRecord
from whenpairs.events.event_study import bootstrap_event_study, build_event_study_panel
from whenpairs.events.stopout_model import build_rq4_trade_features, run_walkforward_rq4
from whenpairs.veto.placebo import (
    replay_exact_veto_skips_through_placebo_engine,
    run_matched_placebo,
)
from whenpairs.veto.veto import FilingVetoIndex, build_filing_veto_fn


def _make_entity(ticker: str, cik: str, sector: str = "Utilities") -> EntityRecord:
    return EntityRecord(
        entity_id=ticker,
        ticker=ticker,
        cik=cik,
        company_name=f"{ticker} Corp",
        sector=sector,
        price_query_ticker=ticker,
        is_recycled=False,
        earliest_edgar_filing="2005-01-01",
        first_dev_snap="2010-01-01",
        last_dev_snap="2021-12-31",
        removal_date="",
    )


def _make_pair(a: str, b: str, sector: str = "Utilities", spread_std: float = 0.02) -> PairSpec:
    return PairSpec(
        window="W01",
        sector=sector,
        pair=f"{a}/{b}",
        entity_a=a,
        entity_b=b,
        price_ticker_a=a,
        price_ticker_b=b,
        beta=1.0,
        spread_mean=0.0,
        spread_std=spread_std,
        weight_a=0.5,
        weight_b=-0.5,
        half_life_days=10.0,
        pvalue=0.01,
        rank=1,
    )


def test_rq4_and_veto_timing_no_lookahead() -> None:
    """Filing usable_open_date strictly controls lookback eligibility with zero look-ahead."""
    cal = pd.bdate_range("2020-01-02", periods=30)
    ent_tbl = {"AAA": _make_entity("AAA", "0000000001"), "BBB": _make_entity("BBB", "0000000002")}
    # Filing becomes usable at open of cal[10]
    scored = pd.DataFrame(
        [
            {
                "event_id": "EV1",
                "cik": "0000000001",
                "usable_open_date": cal[10].date().isoformat(),
                "filing_score": -0.35,
                "has_eligible_sentences": True,
            }
        ]
    )
    v_idx = FilingVetoIndex.from_dataframes(scored, ent_tbl, cal)
    veto_fn = build_filing_veto_fn(v_idx, tau=-0.1, lookback_trading_days=5)
    pair = _make_pair("AAA", "BBB")

    # Day before usable_open_date (cal[9]): MUST NOT veto (no look-ahead!)
    assert veto_fn(pair, cal[9]) is False
    # Exact usable_open_date (cal[10], lag 0) through cal[15] (lag 5): MUST veto
    for d in range(10, 16):
        assert veto_fn(pair, cal[d]) is True
    # Day cal[16] (lag 6 > 5): MUST NOT veto
    assert veto_fn(pair, cal[16]) is False

    # Verify RQ4 feature builder enforces exact same causal boundary
    trades = pd.DataFrame(
        [
            {
                "window": "W01",
                "sector": "Utilities",
                "pair": "AAA/BBB",
                "entity_a": "AAA",
                "entity_b": "BBB",
                "signal_date": cal[9],
                "entry_date": cal[10],
                "exit_reason": "EXIT_STOP_LOSS",
                "is_stop_out": True,
                "entry_z": 2.0,
            },
            {
                "window": "W01",
                "sector": "Utilities",
                "pair": "AAA/BBB",
                "entity_a": "AAA",
                "entity_b": "BBB",
                "signal_date": cal[12],
                "entry_date": cal[13],
                "exit_reason": "EXIT_STOP_LOSS",
                "is_stop_out": True,
                "entry_z": -2.1,
            },
        ]
    )
    form_df = pd.DataFrame(
        [{"window": "W01", "pair": "AAA/BBB", "spread_std": 0.02, "half_life_days": 8.0}]
    )
    feats = build_rq4_trade_features(trades, form_df, scored, ent_tbl, cal, lookback_trading_days=5)
    assert int(feats["has_filing_5d"].iloc[0]) == 0
    assert float(feats["min_filing_score_5d"].iloc[0]) == 0.0
    assert int(feats["has_filing_5d"].iloc[1]) == 1
    assert math.isclose(float(feats["min_filing_score_5d"].iloc[1]), -0.35, abs_tol=1e-12)


def test_rq4_walkforward_strictly_causal() -> None:
    """Perturbing outcomes in window w+1 must not alter OOS predictions in window w."""
    rng = np.random.default_rng(11)
    windows_order = [f"W{i:02d}" for i in range(1, 7)]
    rows = []
    for w in windows_order:
        for _ in range(35):
            has_f = int(rng.random() < 0.5)
            fsc = float(rng.normal(-0.05, 0.12)) if has_f else 0.0
            az = float(rng.uniform(1.5, 2.8))
            logit = -1.2 + 0.4 * az - 2.5 * fsc
            y = int(rng.random() < (1.0 / (1.0 + math.exp(-logit))))
            rows.append(
                {
                    "window": w,
                    "sector": "Utilities",
                    "pair": "AAA/BBB",
                    "entity_a": "AAA",
                    "entity_b": "BBB",
                    "signal_date": pd.Timestamp("2015-01-05"),
                    "entry_date": pd.Timestamp("2015-01-06"),
                    "exit_reason": "EXIT_STOP_LOSS" if y == 1 else "EXIT_MEAN_REVERT",
                    "is_stop_out": y,
                    "abs_entry_z": az,
                    "spread_std": float(rng.uniform(0.01, 0.05)),
                    "half_life_days": float(rng.uniform(5.0, 30.0)),
                    "has_filing_5d": has_f,
                    "min_filing_score_5d": fsc,
                    "n_filings_5d": has_f,
                }
            )
    df1 = pd.DataFrame(rows)
    df2 = df1.copy()
    # Flip ALL outcomes in the final window W06
    df2.loc[df2["window"] == "W06", "is_stop_out"] = (
        1 - df2.loc[df2["window"] == "W06", "is_stop_out"]
    )

    _s1, oos1 = run_walkforward_rq4(
        df1, windows_order, min_train_windows=2, n_bootstrap=200, seed=7
    )
    _s2, oos2 = run_walkforward_rq4(
        df2, windows_order, min_train_windows=2, n_bootstrap=200, seed=7
    )

    early1 = oos1[oos1["window"].isin(["W03", "W04", "W05"])]
    early2 = oos2[oos2["window"].isin(["W03", "W04", "W05"])]
    assert np.allclose(early1["p_base"].to_numpy(), early2["p_base"].to_numpy(), atol=1e-12)
    assert np.allclose(early1["p_ext"].to_numpy(), early2["p_ext"].to_numpy(), atol=1e-12)


def test_event_study_alignment_and_filing_cluster_bootstrap() -> None:
    """Verify [-5, +20] alignment and that multiple pairs sharing one filing cluster together."""
    cal = pd.bdate_range("2020-01-02", periods=60)
    w = WalkForwardWindow(
        label="W01",
        form_start=pd.Timestamp("2019-01-01"),
        form_end=pd.Timestamp("2019-12-31"),
        trade_start=cal[0],
        trade_end=cal[-1],
    )
    # Build prices where AAA jumps on day 20 (usable_open_date of EV1) -> |z| jumps from 0 to 4.0
    p_a = np.full(60, 100.0)
    p_a[20:] = 100.0 * np.exp(0.08)  # z = 0.08 / 0.02 = 4.0
    p_b = np.full(60, 100.0)
    p_c = np.full(60, 100.0)
    close_df = pd.DataFrame({"AAA": p_a, "BBB": p_b, "CCC": p_c}, index=cal)
    ff_df = pd.DataFrame(False, index=cal, columns=["AAA", "BBB", "CCC"])

    ent_tbl = {
        "AAA": _make_entity("AAA", "0000000001"),
        "BBB": _make_entity("BBB", "0000000002"),
        "CCC": _make_entity("CCC", "0000000003"),
    }
    form_df = pd.DataFrame(
        [
            {
                "window": "W01",
                "sector": "Utilities",
                "pair": "AAA/BBB",
                "entity_a": "AAA",
                "entity_b": "BBB",
                "price_ticker_a": "AAA",
                "price_ticker_b": "BBB",
                "alpha": 0.0,
                "beta": 1.0,
                "spread_mean": 0.0,
                "spread_std": 0.02,
                "weight_a": 0.5,
                "weight_b": -0.5,
                "half_life_days": 10.0,
                "pvalue": 0.01,
                "surviving_naive": True,
                "surviving_bh": True,
                "surviving_by": False,
                "rank_naive": 1,
                "rank_bh": 1,
                "rank_by": 0,
            },
            {
                "window": "W01",
                "sector": "Utilities",
                "pair": "AAA/CCC",
                "entity_a": "AAA",
                "entity_b": "CCC",
                "price_ticker_a": "AAA",
                "price_ticker_b": "CCC",
                "alpha": 0.0,
                "beta": 1.0,
                "spread_mean": 0.0,
                "spread_std": 0.02,
                "weight_a": 0.5,
                "weight_b": -0.5,
                "half_life_days": 10.0,
                "pvalue": 0.02,
                "surviving_naive": True,
                "surviving_bh": True,
                "surviving_by": False,
                "rank_naive": 1,
                "rank_bh": 1,
                "rank_by": 0,
            },
        ]
    )
    scored = pd.DataFrame(
        [
            {
                "event_id": "EV1",
                "cik": "0000000001",
                "usable_open_date": cal[20].date().isoformat(),
                "filing_score": -0.25,
                "has_eligible_sentences": True,
            }
        ]
    )
    obs_df, paths_df = build_event_study_panel(
        formation_df=form_df,
        trades_df=pd.DataFrame(),
        scored_filings_df=scored,
        windows=[w],
        close_df=close_df,
        is_ffilled_df=ff_df,
        entity_table=ent_tbl,
        spy_calendar=cal,
        rule="naive",
    )
    # 1 filing affects 2 pairs -> 2 pair-filing obs but 1 unique filing cluster!
    assert len(obs_df) == 2
    assert obs_df["event_id"].nunique() == 1
    assert obs_df["hit_z_stop_20d"].all()

    p_sum, so_sum = bootstrap_event_study(obs_df, paths_df, scope="all_selected", n_resamples=200)
    neg_so = so_sum[so_sum["group"] == "negative"].iloc[0]
    assert int(neg_so["n_filings"]) == 1
    assert int(neg_so["n_pair_obs"]) == 2
    assert math.isclose(float(neg_so["hit_z_stop_20d_rate"]), 1.0)
    neg_d_m1 = p_sum[(p_sum["group"] == "negative") & (p_sum["rel_day"] == -1)].iloc[0]
    neg_d_0 = p_sum[(p_sum["group"] == "negative") & (p_sum["rel_day"] == 0)].iloc[0]
    assert math.isclose(float(neg_d_m1["mean_abs_z"]), 0.0, abs_tol=1e-9)
    assert math.isclose(float(neg_d_0["mean_abs_z"]), 4.0, abs_tol=1e-6)


def test_option_a_veto_episode_disarm_and_signal_day_count() -> None:
    """Option A disarms a vetoed pair until |z| <= z_out or sign flip; counts 1 episode."""
    cal = pd.bdate_range("2020-01-02", periods=25)
    w = WalkForwardWindow(
        label="W01",
        form_start=pd.Timestamp("2019-01-01"),
        form_end=pd.Timestamp("2019-12-31"),
        trade_start=cal[0],
        trade_end=cal[-1],
    )
    # Spread stays at z = +2.0 on days 2..10 (veto active on days 2..6), resets to z = 0 on day 12,
    # then triggers again cleanly at z = +2.0 on day 15 (no veto) -> MUST produce 1 veto episode
    # and 1 subsequent trade after reset (never entering on day 7 before reset!).
    z_seq = np.zeros(25)
    z_seq[2:11] = 2.0
    z_seq[11:14] = 0.0
    z_seq[15:20] = 2.0
    p_b = np.full(25, 100.0)
    p_a = 100.0 * np.exp(z_seq * 0.02)
    open_df = pd.DataFrame({"AAA": p_a, "BBB": p_b}, index=cal)
    close_df = open_df.copy()
    ff_df = pd.DataFrame(False, index=cal, columns=["AAA", "BBB"])
    tbill = pd.Series(0.0, index=cal)
    pair = _make_pair("AAA", "BBB")

    veto_dates = set(cal[2:7])  # days 2..6 vetoed; days 7..10 NOT vetoed (must stay disarmed!)

    def _vfn(_p: PairSpec, dt: pd.Timestamp) -> bool:
        return dt in veto_dates

    cfg = BacktestConfig(
        z_in=1.5,
        z_out=0.5,
        z_stop=3.0,
        enable_veto_episode_disarm=True,
    )
    res = run_window_backtest(
        pairs=[pair],
        window=w,
        open_df=open_df,
        close_df=close_df,
        is_ffilled_df=ff_df,
        tbill_daily=tbill,
        spy_calendar=cal,
        config=cfg,
        entry_veto_fn=_vfn,
    )
    assert int(res.summary["n_vetoed"]) == 1  # 1 distinct vetoed episode (not 5!)
    assert int(res.summary["n_vetoed_signal_days"]) == 5  # days 2, 3, 4, 5, 6
    assert len(res.trades_df) == 1
    # Trade MUST open ONLY after the day-11..13 reset (signal day 15 -> entry day 16)
    assert pd.Timestamp(res.trades_df["signal_date"].iloc[0]) == cal[15]


def test_matched_placebo_window_cache_matches_full_run_and_cell_counts() -> None:
    """Window-cached matched placebo matches uncached full execution and cell skip counts."""
    cal = pd.bdate_range("2020-01-02", periods=80)
    w1 = WalkForwardWindow(
        "W01", pd.Timestamp("2019-01-01"), pd.Timestamp("2019-12-31"), cal[0], cal[39]
    )
    w2 = WalkForwardWindow(
        "W02", pd.Timestamp("2019-07-01"), pd.Timestamp("2020-06-30"), cal[40], cal[79]
    )

    rng = np.random.default_rng(42)
    z1 = np.zeros(80)
    z1[5:12] = 2.0
    z1[20:26] = -2.0
    z1[45:52] = 2.0
    z2 = np.zeros(80)
    z2[8:15] = 2.0
    z2[50:58] = -2.0

    p_ref = np.full(80, 100.0) * np.exp(np.cumsum(rng.normal(0.0, 0.002, 80)))
    p_a = p_ref * np.exp(z1 * 0.02)
    p_c = p_ref * np.exp(z2 * 0.02)

    open_df = pd.DataFrame({"AAA": p_a, "BBB": p_ref, "CCC": p_c}, index=cal)
    close_df = open_df.copy()
    ff_df = pd.DataFrame(False, index=cal, columns=["AAA", "BBB", "CCC"])
    tbill = pd.Series(0.0001, index=cal)

    form_rows = []
    for wl in ("W01", "W02"):
        for ea, eb, pv in (("AAA", "BBB", 0.01), ("BBB", "CCC", 0.02)):
            form_rows.append(
                {
                    "window": wl,
                    "sector": "Utilities",
                    "pair": f"{ea}/{eb}",
                    "entity_a": ea,
                    "entity_b": eb,
                    "price_ticker_a": ea,
                    "price_ticker_b": eb,
                    "alpha": 0.0,
                    "beta": 1.0,
                    "spread_mean": 0.0,
                    "spread_std": 0.02,
                    "weight_a": 0.5,
                    "weight_b": -0.5,
                    "half_life_days": 10.0,
                    "pvalue": pv,
                    "surviving_naive": True,
                    "surviving_bh": True,
                    "surviving_by": False,
                    "rank_naive": 1 if ea == "AAA" else 2,
                    "rank_bh": 1 if ea == "AAA" else 2,
                    "rank_by": 0,
                }
            )
    form_df = pd.DataFrame(form_rows)
    cfg = BacktestConfig(z_in=1.5, z_out=0.5, z_stop=3.0, enable_veto_episode_disarm=True)

    base_res = run_walkforward_backtest(
        form_df, [w1, w2], "naive", open_df, close_df, ff_df, tbill, cal, cfg
    )
    # Veto one entry in W01 on cal[5]
    veto_res = run_walkforward_backtest(
        form_df,
        [w1, w2],
        "naive",
        open_df,
        close_df,
        ff_df,
        tbill,
        cal,
        cfg,
        entry_veto_fn=lambda p, dt: p.pair == "AAA/BBB" and dt == cal[5],
    )
    assert int(veto_res.summary["n_vetoed_episodes"]) == 1

    p_sum, p_df = run_matched_placebo(
        base_result=base_res,
        veto_result=veto_res,
        formation_df=form_df,
        windows=[w1, w2],
        rule="naive",
        open_df=open_df,
        close_df=close_df,
        is_ffilled_df=ff_df,
        tbill_daily=tbill,
        spy_calendar=cal,
        config=cfg,
        n_reps=20,
        bootstrap_resamples=200,
        seed=42,
        underpowered_below_20_gate=True,
        n_workers=1,
    )
    assert len(p_df) == 20
    assert (p_df["target_skips"] == 1).all()
    assert (p_df["realized_skips"] == 1).all()
    # Strictly inconclusive when underpowered_below_20_gate=True
    assert p_sum["verdict"] == "inconclusive"
    assert p_sum["diagnostic_label"] == "underpowered diagnostic, not evidence"

    # Condition (1) test: placebo skipping the exact veto episodes reproduces veto bit-for-bit
    replay = replay_exact_veto_skips_through_placebo_engine(
        base_result=base_res,
        veto_result=veto_res,
        formation_df=form_df,
        windows=[w1, w2],
        rule="naive",
        open_df=open_df,
        close_df=close_df,
        is_ffilled_df=ff_df,
        tbill_daily=tbill,
        spy_calendar=cal,
        config=cfg,
    )
    assert replay["realized_skips"] == int(veto_res.summary["n_vetoed_episodes"])
    assert replay["n_trades"] == int(veto_res.summary["n_trades"])
    assert math.isclose(replay["ann_sharpe"], float(veto_res.summary["ann_sharpe"]), abs_tol=1e-12)
    assert math.isclose(
        replay["max_drawdown"], float(veto_res.summary["max_drawdown"]), abs_tol=1e-12
    )
    assert math.isclose(replay["end_equity"], float(veto_res.summary["end_equity"]), abs_tol=1e-12)

    # Condition (2) test: parallel run matches serial bit-for-bit on 20 reps with same seed
    p_sum_par, p_df_par = run_matched_placebo(
        base_result=base_res,
        veto_result=veto_res,
        formation_df=form_df,
        windows=[w1, w2],
        rule="naive",
        open_df=open_df,
        close_df=close_df,
        is_ffilled_df=ff_df,
        tbill_daily=tbill,
        spy_calendar=cal,
        config=cfg,
        n_reps=20,
        bootstrap_resamples=200,
        seed=42,
        underpowered_below_20_gate=True,
        n_workers=2,
    )
    for col in (
        "realized_skips",
        "n_trades",
        "ann_sharpe",
        "max_drawdown",
        "stop_out_net_pnl",
        "end_equity",
    ):
        assert np.array_equal(p_df[col].to_numpy(), p_df_par[col].to_numpy()), f"Mismatch in {col}"
    assert p_sum["placebo_sharpe_mean"] == p_sum_par["placebo_sharpe_mean"]
    assert p_sum["placebo_sharpe_p95"] == p_sum_par["placebo_sharpe_p95"]


def test_placebo_min_cell_pool_size_widens_small_cells() -> None:
    """Cells with < min_cell_pool_size candidates widen along the pre-registered hierarchy."""
    from whenpairs.veto.placebo import _sample_matched_placebo_skips

    vetoed = pd.DataFrame(
        [
            {
                "window": "W01",
                "sector": "Utilities",
                "entry_month": "2020-01",
                "spread_vol_tercile": 0,
            }
        ]
    )
    # Only 2 exact candidates in (Utilities, 2020-01, tercile 0), plus 4 in tercile 1 (same month)
    # -> total 6 in (Utilities, 2020-01).
    pool = pd.DataFrame(
        [
            {
                "window": "W01",
                "sector": "Utilities",
                "pair": f"P{i}",
                "signal_date": pd.Timestamp(f"2020-01-{i + 2:02d}"),
                "entry_month": "2020-01",
                "spread_vol_tercile": 0 if i < 2 else 1,
            }
            for i in range(6)
        ]
    )

    # With min_cell_pool_size=1, stays in exact cell (size 2)
    chosen_1, stats_1 = _sample_matched_placebo_skips(
        vetoed, pool, np.random.default_rng(7), min_cell_pool_size=1
    )
    assert len(chosen_1) == 1
    assert stats_1["exact_sector_month_tercile"] == 1
    assert stats_1["fallback_sector_month"] == 0

    # With min_cell_pool_size=5, exact cell (2 < 5) widens cleanly to (sector, entry_month) (6 >= 5)
    chosen_5, stats_5 = _sample_matched_placebo_skips(
        vetoed, pool, np.random.default_rng(7), min_cell_pool_size=5
    )
    assert len(chosen_5) == 1
    assert stats_5["exact_sector_month_tercile"] == 0
    assert stats_5["fallback_sector_month"] == 1
