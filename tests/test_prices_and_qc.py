"""Tests for price QC, interior-only ffill, Stooq merge gate, truncation, and manifest."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from whenpairs.data.prices import (
    align_and_forward_fill,
    detect_truncated_exits,
    load_manual_stooq_csv,
    merge_manual_stooq_with_gate,
    validate_and_flag_prices,
    verify_stooq_vs_yfinance_adjustment,
    write_data_manifest,
)


def test_validate_logs_non_positive_cells_and_flags_large_moves_without_removing() -> None:
    idx = pd.bdate_range("2019-01-10", periods=5)
    # Synthetic PCG-like -55% crash day must be flagged, NEVER auto-removed;
    # isolated <= 0 cell on day 3 must be set to NaN and logged without crashing the run.
    open_df = pd.DataFrame({"PCG": [24.0, 23.5, 11.0, -0.5, 10.5]}, index=idx)
    close_df = pd.DataFrame({"PCG": [24.0, 10.0, 10.5, 0.0, 11.0]}, index=idx)

    o_out, c_out, flags, rejected = validate_and_flag_prices(
        open_df, close_df, jump_threshold_pct=50.0
    )
    assert len(flags) == 1
    assert flags.iloc[0]["ticker"] == "PCG"
    assert flags.iloc[0]["pct_change"] < -50.0
    # Crash day preserved intact
    assert c_out.loc[idx[1], "PCG"] == 10.0
    # Isolated non-positive cells rejected to NaN and logged
    assert len(rejected) == 2
    assert np.isnan(o_out.loc[idx[3], "PCG"])
    assert np.isnan(c_out.loc[idx[3], "PCG"])
    assert c_out.loc[idx[4], "PCG"] == 11.0


def test_align_whole_gap_rule_halt5_halt8_and_delisted_trailing_nan() -> None:
    cal = pd.bdate_range("2020-01-02", periods=20)
    # DELIST: trades days 2..6, then delists (days 7..19 MUST remain NaN, NOT forward-filled)
    # HALT5:  trades days 1..2, halts exactly 5 days (days 3..7), resumes days 8..19
    #   -> ALL 5 gap days forward-filled and flagged is_ffilled=True!
    # HALT8:  trades days 1..2, halts 8 days (days 3..10), resumes days 11..19
    #   -> ALL 8 gap days stay strictly NaN (NO partial fill) and is_ffilled=False!
    delist_days = cal[2:7]
    halt5_days = cal[1:3].append(cal[8:])
    halt8_days = cal[1:3].append(cal[11:])

    open_df = pd.DataFrame(index=cal)
    close_df = pd.DataFrame(index=cal)
    open_df.loc[delist_days, "DELIST"] = 50.0
    close_df.loc[delist_days, "DELIST"] = 51.0
    open_df.loc[halt5_days, "HALT5"] = 80.0
    close_df.loc[halt5_days, "HALT5"] = 81.0
    open_df.loc[halt8_days, "HALT8"] = 100.0
    close_df.loc[halt8_days, "HALT8"] = 101.0

    o_al, c_al, is_ff = align_and_forward_fill(open_df, close_df, cal, max_ffill_days=5)

    # Leading days before first real price remain NaN (never backfilled)
    assert c_al.loc[cal[:2], "DELIST"].isna().all()
    assert not is_ff.loc[cal[:2], "DELIST"].any()

    # Post-delisting days strictly NaN and is_ffilled=False so delisting exit rule triggers
    assert c_al.loc[cal[7:], "DELIST"].isna().all()
    assert o_al.loc[cal[7:], "DELIST"].isna().all()
    assert not is_ff.loc[cal[7:], "DELIST"].any()

    # Interior 5-day halt: all 5 gap days fully forward-filled and flagged is_ffilled=True
    assert (c_al.loc[cal[3:8], "HALT5"] == 81.0).all()
    assert (o_al.loc[cal[3:8], "HALT5"] == 80.0).all()
    assert is_ff.loc[cal[3:8], "HALT5"].all()
    assert not is_ff.loc[cal[8:], "HALT5"].any()

    # Interior 8-day halt: ALL 8 days strictly NaN (zero partial fill) and NONE flagged is_ffilled
    assert c_al.loc[cal[3:11], "HALT8"].isna().all()
    assert o_al.loc[cal[3:11], "HALT8"].isna().all()
    assert not is_ff.loc[cal[3:11], "HALT8"].any()
    assert not is_ff.loc[cal[11:], "HALT8"].any()


def test_stooq_merge_gate_and_source_provenance(tmp_path: Path) -> None:
    cal = pd.bdate_range("2015-01-02", periods=300)
    rng = np.random.default_rng(42)
    rets = rng.normal(0.0003, 0.01, size=len(cal))
    aep_c = 60.0 * np.cumprod(1.0 + rets)
    pxd_c = 120.0 * np.cumprod(1.0 + rng.normal(0.0002, 0.015, size=len(cal)))

    yf_open = pd.DataFrame(
        {"AEP": aep_c * 0.999, "TFC": aep_c * 0.5, "DINO": aep_c * 0.4}, index=cal
    )
    yf_close = pd.DataFrame({"AEP": aep_c, "TFC": aep_c * 0.501, "DINO": aep_c * 0.401}, index=cal)

    stooq_dir = tmp_path / "manual_prices"
    stooq_dir.mkdir()
    pd.DataFrame({"Date": cal, "Open": pxd_c * 0.998, "Close": pxd_c}).to_csv(
        stooq_dir / "PXD.csv", index=False
    )

    # 1) Refuses merge when AEP.csv overlap file is missing
    with pytest.raises(ValueError, match="overlap check file"):
        merge_manual_stooq_with_gate(
            yf_open, yf_close, ["AEP", "PXD", "TFC", "DINO", "SIVB"], stooq_dir
        )

    # 2) Refuses merge when AEP.csv fails dividend-adjustment compatibility (split-only drag)
    drag = np.power(1.0 - 0.04, np.arange(len(cal)) / 252.0)
    pd.DataFrame({"Date": cal, "Open": aep_c * 0.999 * drag, "Close": aep_c * drag}).to_csv(
        stooq_dir / "AEP.csv", index=False
    )
    with pytest.raises(ValueError, match="failed adjustment-basis"):
        merge_manual_stooq_with_gate(
            yf_open, yf_close, ["AEP", "PXD", "TFC", "DINO", "SIVB"], stooq_dir
        )

    # 3) Compatible AEP.csv allows merge and records per-series source provenance
    pd.DataFrame({"Date": cal, "Open": aep_c * 0.999, "Close": aep_c}).to_csv(
        stooq_dir / "AEP.csv", index=False
    )
    o_m, c_m, src_df, rep, _rej = merge_manual_stooq_with_gate(
        yf_open, yf_close, ["AEP", "PXD", "TFC", "DINO", "SIVB"], stooq_dir
    )
    assert rep is not None and rep["compatible_adjustment_basis"] is True
    assert "PXD" in c_m.columns and len(c_m["PXD"].dropna()) == 300
    assert "PXD" in o_m.columns
    src_map = dict(zip(src_df["ticker"], src_df["source"], strict=True))
    assert src_map == {
        "AEP": "yfinance",
        "PXD": "stooq",
        "TFC": "cik_mapped",
        "DINO": "successor_mapped",
        "SIVB": "missing",
    }


def test_verify_stooq_vs_yfinance_adjustment_detects_dividend_mismatch() -> None:
    cal = pd.bdate_range("2015-01-02", periods=500)
    rng = np.random.default_rng(42)
    rets = rng.normal(0.0004, 0.01, size=len(cal))
    yf_close = 100.0 * np.cumprod(1.0 + rets)
    yf_df = pd.DataFrame({"Open": yf_close * 0.999, "Close": yf_close}, index=cal)

    res_ok = verify_stooq_vs_yfinance_adjustment(yf_df.copy(), yf_df)
    assert res_ok["compatible_adjustment_basis"] is True

    div_drag = np.power(1.0 - 0.04, np.arange(len(cal)) / 252.0)
    stooq_nodiv = pd.DataFrame(
        {"Open": yf_df["Open"] * div_drag, "Close": yf_df["Close"] * div_drag},
        index=cal,
    )
    res_bad = verify_stooq_vs_yfinance_adjustment(stooq_nodiv, yf_df)
    assert res_bad["compatible_adjustment_basis"] is False
    assert res_bad["annualized_drift_gap"] > 0.03


def test_synthetic_truncated_exit_detection() -> None:
    cal = pd.bdate_range("2019-01-02", periods=120)
    open_df = pd.DataFrame(index=cal)
    close_df = pd.DataFrame(index=cal)
    open_df["AEP"] = 80.0
    close_df["AEP"] = 80.5
    open_df.loc[cal[:40], "DELIST"] = 50.0
    close_df.loc[cal[:40], "DELIST"] = 50.5

    _o, c_al, is_ff = align_and_forward_fill(open_df, close_df, cal, max_ffill_days=5)
    # Post-delisting days are NaN (never forward-filled)
    assert c_al.loc[cal[40:], "DELIST"].isna().all()
    trunc = detect_truncated_exits(
        c_al,
        is_ff,
        expected_ends={"AEP": cal[-1], "DELIST": cal[-1]},
    )
    assert len(trunc) == 1
    assert trunc.iloc[0]["ticker"] == "DELIST"
    assert trunc.iloc[0]["last_observed_date"] == cal[39].date().isoformat()


def test_manual_stooq_logs_bad_cell_and_manifest_hashes_raw_and_processed(tmp_path: Path) -> None:
    # Single bad cell logged without failing when other rows are valid
    mixed_csv = tmp_path / "MIX.csv"
    pd.DataFrame(
        {"Date": ["2020-01-02", "2020-01-03"], "Open": [-1.0, 10.0], "Close": [10.0, 10.5]}
    ).to_csv(mixed_csv, index=False)
    df_m, rej_m = load_manual_stooq_csv(mixed_csv, end_date="2021-12-31")
    assert len(rej_m) == 1
    assert np.isnan(df_m.loc[pd.Timestamp("2020-01-02"), "Open"])
    assert df_m.loc[pd.Timestamp("2020-01-03"), "Close"] == 10.5

    # All-invalid CSV still raises
    bad_csv = tmp_path / "BAD.csv"
    pd.DataFrame({"Date": ["2020-01-02"], "Open": [-1.0], "Close": [0.0]}).to_csv(
        bad_csv, index=False
    )
    with pytest.raises(ValueError, match="no valid positive"):
        load_manual_stooq_csv(bad_csv, end_date="2021-12-31")

    raw_dir = tmp_path / "raw"
    pq_dir = tmp_path / "processed"
    raw_dir.mkdir()
    pq_dir.mkdir()
    raw_pit = raw_dir / "fja05680_sp500_historical.csv"
    pd.DataFrame({"date": ["2020-01-02"], "tickers": ["AEP,JPM"]}).to_csv(raw_pit, index=False)
    pd.DataFrame(
        {"AEP": [1.0, 2.0]}, index=pd.to_datetime(["2020-01-02", "2020-01-03"])
    ).to_parquet(pq_dir / "close_prices_dev.parquet")

    manifest = write_data_manifest(
        pq_dir,
        tmp_path / "MANIFEST.sha256",
        extra_files=[raw_pit],
        tbill_source="fred_DTB3",
    )
    text = manifest.read_text(encoding="utf-8")
    assert "close_prices_dev.parquet" in text
    assert "raw/fja05680_sp500_historical.csv" in text
    assert "# tbill_source: fred_DTB3" in text

    # Refuses to freeze if T-bill came from Yahoo ^IRX fallback
    with pytest.raises(ValueError, match="Refusing to freeze MANIFEST.sha256"):
        write_data_manifest(
            pq_dir,
            tmp_path / "MANIFEST_BAD.sha256",
            extra_files=[raw_pit],
            tbill_source="yahoo_IRX",
        )

    # Allows authentic manual FRED DTB3 CSV
    m_manual = write_data_manifest(
        pq_dir,
        tmp_path / "MANIFEST_MANUAL.sha256",
        extra_files=[raw_pit],
        tbill_source="fred_DTB3_manual",
    )
    assert "# tbill_source: fred_DTB3_manual" in m_manual.read_text(encoding="utf-8")
