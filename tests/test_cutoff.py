"""Tests enforcing strict development cut-off (2021-12-31) across all Module 1 loaders."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from whenpairs.data.calendar import extract_spy_calendar, generate_walkforward_windows
from whenpairs.data.prices import download_dev_prices, download_dev_tbill, load_manual_stooq_csv
from whenpairs.data.universe import load_pit_snapshots


def test_spy_calendar_blocks_heldout() -> None:
    df = pd.DataFrame(
        {"Close": [470.0, 475.0]},
        index=pd.to_datetime(["2021-12-31", "2022-01-03"]),
    )
    with pytest.raises(ValueError, match="exceeds development cut-off"):
        extract_spy_calendar(df, allow_heldout=False)

    cal = extract_spy_calendar(df, allow_heldout=True)
    assert len(cal) == 2


def test_walkforward_windows_block_heldout() -> None:
    with pytest.raises(ValueError, match="exceeds development cut-off"):
        generate_walkforward_windows(start="2010-01-01", end="2022-06-30", allow_heldout=False)


def test_pit_snapshots_blocks_heldout(tmp_path: Path) -> None:
    csv_p = tmp_path / "pit.csv"
    pd.DataFrame(
        {"date": ["2021-12-20", "2022-01-05"], "tickers": ["AEP,JPM", "AEP,JPM,CEG"]}
    ).to_csv(csv_p, index=False)

    with pytest.raises(ValueError, match="exceeds development cut-off"):
        load_pit_snapshots(csv_p, end_date="2022-01-05", allow_heldout=False)

    dev_df = load_pit_snapshots(csv_p, end_date="2021-12-31", allow_heldout=False)
    assert len(dev_df) == 1
    assert dev_df["date"].max() <= pd.Timestamp("2021-12-31")


def test_stooq_loader_blocks_heldout(tmp_path: Path) -> None:
    csv_p = tmp_path / "PXD.csv"
    pd.DataFrame(
        {
            "Date": ["2021-12-30", "2021-12-31", "2022-01-03"],
            "Open": [180.0, 181.0, 182.0],
            "Close": [181.0, 182.0, 185.0],
        }
    ).to_csv(csv_p, index=False)

    with pytest.raises(ValueError, match="exceeds development cut-off"):
        load_manual_stooq_csv(csv_p, end_date="2022-01-03", allow_heldout=False)

    df, rej = load_manual_stooq_csv(csv_p, end_date="2021-12-31", allow_heldout=False)
    assert rej.empty
    assert df.index.max() == pd.Timestamp("2021-12-31")
    assert len(df) == 2
    assert df.loc[pd.Timestamp("2021-12-31"), "Close"] == 182.0


def test_download_helpers_block_heldout_before_network() -> None:
    cal = pd.DatetimeIndex(pd.to_datetime(["2021-12-30", "2021-12-31"]))
    with pytest.raises(ValueError, match="exceeds development cut-off"):
        download_dev_prices(["AEP"], start="2021-01-01", end="2022-01-03", allow_heldout=False)

    with pytest.raises(ValueError, match="exceeds development cut-off"):
        download_dev_tbill(cal, start="2021-01-01", end="2022-01-03", allow_heldout=False)
