"""Run Module 2 pair formation across all 22 frozen development windows (2010-2021).

Outputs:
- data/processed/pairs_formation_dev.parquet (git-ignored): full table of every tested pair
  across all 22 windows (t-stat, p, p_BH, p_BY, selected flags, beta, half-life, filter flags,
  1..K ranks).
- docs/module_2_window_counts.csv (git-tracked): 22-row per-window summary with pooled and
  per-sector counts (m, naive/BH/BY selected, post-filter surviving counts).
"""

from __future__ import annotations

import pandas as pd

from whenpairs.config import REPO_ROOT, enforce_dev_cutoff, load_yaml
from whenpairs.data.calendar import generate_walkforward_windows
from whenpairs.data.universe import (
    load_active_sectors,
    load_entity_table_from_audit,
    load_pit_snapshots,
)
from whenpairs.pairs.selection import run_window_pair_selection, summarize_window_counts


def main() -> None:
    u_cfg = load_yaml("universe.yaml")
    dev_start = str(u_cfg["periods"]["development_start"])
    dev_end = enforce_dev_cutoff(str(u_cfg["periods"]["development_end"])).isoformat()
    active_sectors = load_active_sectors()

    proc_dir = REPO_ROOT / "data" / "processed"
    spy_cal = pd.DatetimeIndex(pd.read_parquet(proc_dir / "spy_calendar.parquet")["date"])
    close_df = pd.read_parquet(proc_dir / "close_prices_dev.parquet")
    is_ff_df = pd.read_parquet(proc_dir / "is_ffilled_dev.parquet")
    snapshots = load_pit_snapshots(
        proc_dir / "pit_snapshots_dev.parquet", end_date=dev_end, allow_heldout=False
    )
    entity_table = load_entity_table_from_audit(REPO_ROOT / "docs" / "p2_2_clean_audit_tickers.csv")

    wf_cfg = u_cfg["walkforward"]
    windows = generate_walkforward_windows(
        start=dev_start,
        end=dev_end,
        formation_months=int(wf_cfg["formation_months"]),
        trading_months=int(wf_cfg["trading_months"]),
        step_months=int(wf_cfg["step_months"]),
        allow_heldout=False,
    )

    per_window_frames: list[pd.DataFrame] = []
    for w in windows:
        wdf = run_window_pair_selection(
            window=w,
            snapshots=snapshots,
            entity_table=entity_table,
            close_df=close_df,
            is_ffilled_df=is_ff_df,
            spy_calendar=spy_cal,
            active_sectors=active_sectors,
        )
        per_window_frames.append(wdf)

    all_pairs_df = pd.concat(per_window_frames, ignore_index=True)
    parquet_path = proc_dir / "pairs_formation_dev.parquet"
    all_pairs_df.to_parquet(parquet_path, index=False)

    summary_df = summarize_window_counts(
        all_pairs_df, windows=windows, active_sectors=active_sectors
    )
    csv_path = REPO_ROOT / "docs" / "module_2_window_counts.csv"
    summary_df.to_csv(csv_path, index=False)

    print(f"Saved {len(all_pairs_df):,} tested pair-windows to {parquet_path}")
    print(f"Saved {len(summary_df)} window summaries to {csv_path}\n")
    cols_short = [
        "window",
        "m_total",
        "naive_selected",
        "bh_selected",
        "by_selected",
        "naive_after_filters",
        "bh_after_filters",
        "by_after_filters",
    ]
    print(summary_df[cols_short].to_string(index=False))
    print("\nTotals across all 22 windows:")
    print(
        summary_df.drop(columns=["window", "form_start", "form_end", "trade_start", "trade_end"])
        .sum()
        .to_string()
    )


if __name__ == "__main__":
    main()
