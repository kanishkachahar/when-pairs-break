"""Tests for PIT universe reconstruction, GICS invariance, CIK splits, and coverage baseline.

All PIT membership expectations come directly from frozen snapshot fixtures, never from memory.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from whenpairs.config import REPO_ROOT
from whenpairs.data.calendar import WalkForwardWindow, generate_walkforward_windows
from whenpairs.data.universe import (
    EntityRecord,
    build_formation_universe,
    classify_sic_to_sector,
    compute_formation_coverage,
    get_members_as_of,
    get_pinned_pit_url,
    load_active_sectors,
    load_entity_table_from_audit,
    load_pit_snapshots,
    resolve_pit_sector,
    resolve_price_query_ticker,
    split_multi_entity_ticker,
    verify_gics_invariance_across_snapshots,
)


def _frozen_snapshot_fixture() -> pd.DataFrame:
    """Minimal frozen PIT snapshot fixture covering additions, removals, and GAS entity split."""
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2011-06-30", "2011-12-13", "2018-06-30", "2019-06-30"]),
            "tickers": [
                "AEP,GAS,XOM,JPM,CVS,TGT",
                "AEP,GAS,XOM,MPC,JPM,CVS,TGT",
                "AEP,XOM,MPC,JPM,CVS,DG,DLTR,TGT",
                "AEP,ATO,XOM,MPC,JPM,CVS,DG,DLTR,TGT",
            ],
        }
    )


def test_active_sectors_and_pinned_pit_commit() -> None:
    active = load_active_sectors()
    assert active == ["Utilities", "Financials_Banks", "Consumer_Staples"]
    url, sha = get_pinned_pit_url()
    assert len(sha) == 40
    assert sha in url and "master" not in url


def test_multi_entity_gas_split_by_cik() -> None:
    snap = _frozen_snapshot_fixture()
    assert split_multi_entity_ticker("GAS", "2011-06-30") == "GAS__0000072020"
    assert split_multi_entity_ticker("GAS", "2011-12-12") == "GAS__0000072020"
    assert split_multi_entity_ticker("GAS", "2011-12-13") == "GAS__0001004155"

    m_before = get_members_as_of(snap, "2011-12-10")
    m_after = get_members_as_of(snap, "2011-12-13")
    assert "GAS__0000072020" in m_before and "GAS__0001004155" not in m_before
    assert "GAS__0001004155" in m_after and "GAS__0000072020" not in m_after


def test_pit_sector_rules_and_gics_invariance_check() -> None:
    # CVS: Consumer_Staples only before 2018-09-24 reclassification
    assert resolve_pit_sector("CVS", "2018-06-30", static_sector="Consumer_Staples") == (
        "Consumer_Staples"
    )
    assert resolve_pit_sector("CVS", "2018-12-31", static_sector="Consumer_Staples") is None

    # DG, DLTR, TGT excluded from Consumer_Staples during 2010-2021
    for tk in ("DG", "DLTR", "TGT"):
        assert resolve_pit_sector(tk, "2019-06-30", static_sector="Consumer_Staples") is None

    # Fixed verified overrides
    for tk in ("OKE", "EQT", "QEP"):
        assert resolve_pit_sector(tk, "2015-06-30") == "Energy"
    for tk in ("WEC", "NU"):
        assert resolve_pit_sector(tk, "2015-06-30") == "Utilities"

    # SIC fallback: 4955 excluded; 4922 -> Energy; 4924 -> Utilities; 4923 manual check
    assert classify_sic_to_sector(4955, "STERICYCLE INC") is None
    assert classify_sic_to_sector(4922, "PIPELINE CO") == "Energy"
    assert classify_sic_to_sector(4924, "LOCAL GAS DIST") == "Utilities"
    assert classify_sic_to_sector(4923, "MIXED GAS CO") == "manual_check_4923"
    assert classify_sic_to_sector(6021, "State Street Corp") is None
    assert classify_sic_to_sector(6021, "Comerica Inc") == "Financials_Banks"

    # GICS invariance passes for listed exceptions (CVS) and fails loudly on unlisted change
    listed_snaps = {
        "CVS": [
            {"year": "2015", "gics_sector": "Consumer Staples", "gics_sub_industry": "Drug Retail"},
            {"year": "2021", "gics_sector": "Health Care", "gics_sub_industry": "Health Care"},
        ]
    }
    inv_df = verify_gics_invariance_across_snapshots(listed_snaps)
    assert len(inv_df) == 1 and bool(inv_df.iloc[0]["listed_exception"]) is True

    unlisted_snaps = {
        "FAKE": [
            {"year": "2015", "gics_sector": "Utilities", "gics_sub_industry": ""},
            {"year": "2018", "gics_sector": "Industrials", "gics_sub_industry": ""},
        ]
    }
    with pytest.raises(ValueError, match="Unlisted GICS sector changes"):
        verify_gics_invariance_across_snapshots(unlisted_snaps)


def test_cik_renames_and_recycled_ticker_blocking() -> None:
    assert resolve_price_query_ticker("BBT", is_recycled=True) == "TFC"
    assert resolve_price_query_ticker("BHGE", is_recycled=False) == "BKR"
    assert resolve_price_query_ticker("KFT", is_recycled=False) == "MDLZ"
    assert resolve_price_query_ticker("HFC", is_recycled=False) == "DINO"
    assert resolve_price_query_ticker("NU", is_recycled=False) == "ES"
    assert resolve_price_query_ticker("EP", is_recycled=True) == ""
    assert resolve_price_query_ticker("STI", is_recycled=True) == ""


def test_formation_coverage_ipo_safeguard_and_pair_level_math() -> None:
    snap = _frozen_snapshot_fixture()
    cal = pd.bdate_range("2011-01-03", "2011-12-30")
    w = WalkForwardWindow(
        label="W03_201101_201112",
        form_start=pd.Timestamp("2011-01-01"),
        form_end=pd.Timestamp("2011-12-31"),
        trade_start=pd.Timestamp("2012-01-01"),
        trade_end=pd.Timestamp("2012-06-30"),
    )

    entities = {
        "XOM": EntityRecord(
            "XOM",
            "XOM",
            "0000034088",
            "ExxonMobil",
            "Energy",
            "XOM",
            False,
            "1994-01-01",
            "2010-01-06",
            "2021-12-20",
            "",
        ),
        "MPC": EntityRecord(
            "MPC",
            "MPC",
            "0001510295",
            "Marathon Petroleum",
            "Energy",
            "MPC",
            False,
            "2011-06-24",
            "2011-07-01",
            "2021-12-20",
            "",
        ),
        "AEP": EntityRecord(
            "AEP",
            "AEP",
            "0000004904",
            "AEP",
            "Utilities",
            "AEP",
            False,
            "1994-01-01",
            "2010-01-06",
            "2021-12-20",
            "",
        ),
        "GAS__0001004155": EntityRecord(
            "GAS__0001004155",
            "GAS",
            "0001004155",
            "AGL",
            "Utilities",
            "",
            False,
            "1996-01-01",
            "2011-12-13",
            "2016-06-27",
            "2016-07-01",
        ),
    }

    close_df = pd.DataFrame(index=cal)
    close_df["XOM"] = 80.0
    close_df["AEP"] = 35.0
    close_df["MPC"] = pd.Series(20.0, index=cal[cal >= pd.Timestamp("2011-06-24")]).reindex(cal)
    is_ff = pd.DataFrame(False, index=cal, columns=close_df.columns)

    win_df, sum_df = compute_formation_coverage(
        [w],
        snap,
        entities,
        close_df,
        is_ff,
        cal,
        active_sectors=["Utilities", "Energy"],
        max_missing_days=5,
    )

    en_row = win_df[win_df["sector"] == "Energy"].iloc[0]
    ut_row = win_df[win_df["sector"] == "Utilities"].iloc[0]

    assert en_row["members_on_form_end"] == 2
    assert en_row["insufficient_history_ipo"] == 1
    assert en_row["eligible_base"] == 1
    assert en_row["missing_entirely_in_window"] == 0
    assert en_row["ticker_missing_rate_pct"] == 0.0

    assert ut_row["members_on_form_end"] == 2
    assert ut_row["found_eligible"] == 1
    assert ut_row["missing_entirely_in_window"] == 1
    assert ut_row["ticker_missing_rate_pct"] == 50.0
    assert ut_row["total_candidate_pairs"] == 1
    assert ut_row["missing_pairs"] == 1
    assert ut_row["pair_missing_rate_pct"] == 100.0
    assert bool(sum_df[sum_df["sector"] == "Utilities"].iloc[0]["exceeds_30pct_drop_rule"]) is True

    u18 = build_formation_universe("2018-06-30", snap, entities, active_sectors=["Utilities"])
    assert [r.entity_id for r in u18["Utilities"]] == ["AEP"]


@pytest.mark.skipif(
    not (REPO_ROOT / "data" / "processed" / "close_prices_dev.parquet").exists(),
    reason="Local processed dev Parquet files not present in headless CI",
)
def test_compute_formation_coverage_reproduces_post_step_a_baseline_within_0_1_pp() -> None:
    baseline_path = REPO_ROOT / "docs" / "p2_2_post_step_a_coverage_baseline.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    expected = {
        row["sector"]: float(row["mean_formation_window_ticker_missing_pct"])
        for row in baseline["sector_summary"]
    }

    proc = REPO_ROOT / "data" / "processed"
    spy_cal = pd.DatetimeIndex(pd.read_parquet(proc / "spy_calendar.parquet")["date"])
    pit_dev = load_pit_snapshots(proc / "pit_snapshots_dev.parquet", allow_heldout=False)
    close_df = pd.read_parquet(proc / "close_prices_dev.parquet")
    is_ff = pd.read_parquet(proc / "is_ffilled_dev.parquet")
    entities = load_entity_table_from_audit(REPO_ROOT / "docs" / "p2_2_clean_audit_tickers.csv")
    windows = generate_walkforward_windows("2010-01-01", "2021-12-31", allow_heldout=False)

    _win_df, sum_df = compute_formation_coverage(
        windows=windows,
        snapshots=pit_dev,
        entity_table=entities,
        close_df=close_df,
        is_ffilled_df=is_ff,
        spy_calendar=spy_cal,
        active_sectors=list(expected.keys()),
        max_missing_days=5,
    )
    for _, row in sum_df.iterrows():
        sec = str(row["sector"])
        got = float(row["mean_formation_window_ticker_missing_pct"])
        assert abs(got - expected[sec]) <= 0.1


def test_active_entity_table_has_no_non_target_or_active_sic_leaks() -> None:
    """Regression guard: no non-removed SIC fallback entries and no non-target GICS tickers."""
    audit_path = REPO_ROOT / "docs" / "p2_2_clean_audit_tickers.csv"
    df = pd.read_csv(audit_path, dtype=str).fillna("")
    active = set(load_active_sectors())
    active_df = df[df["sector"].isin(active)]

    # SIC fallback is strictly for removed tickers with no archived GICS record
    bad_sic = active_df[
        (active_df["classification_source"] == "sec_sic_removed")
        & (active_df["removed_in_dev"] != "yes")
    ]
    assert bad_sic.empty, (
        f"Active non-removed SIC fallback leaks found: {bad_sic['ticker'].tolist()}"
    )

    # Explicit exclusion check for Materials, Discretionary, and non-bank Financials
    forbidden = {"ECL", "DPZ", "COF", "AXP", "DFS", "SYF", "SCHW", "STT", "BK", "NTRS", "BLK"}
    present = set(active_df["ticker"].str.upper()) & forbidden
    assert not present, f"Forbidden non-target tickers found in active sectors: {sorted(present)}"


def test_dg_dltr_tgt_march_2023_gics_reclassification_cutoff() -> None:
    """DG, DLTR, TGT enter Consumer_Staples strictly on/after 2023-03-20 (not 2022-01-01)."""
    for tk in ("DG", "DLTR", "TGT"):
        # Strictly excluded in dev AND throughout 2022 through 2023-03-17 (pre-close)
        for pre_dt in ("2015-06-30", "2021-12-31", "2022-01-03", "2022-12-31", "2023-03-17"):
            assert resolve_pit_sector(tk, pre_dt, static_sector="Consumer_Staples") is None
        # Included in Consumer_Staples on and after effective trading date 2023-03-20
        for post_dt in ("2023-03-20", "2023-06-30", "2026-06-30"):
            assert (
                resolve_pit_sector(tk, post_dt, static_sector="Consumer_Staples")
                == "Consumer_Staples"
            )
