"""Download development-period (2010-2021) data and compute authoritative coverage baseline.

- Pins fja05680/sp500 to the exact commit SHA in configs/universe.yaml and saves the raw file.
- Enforces AEP adjustment-basis gate before merging any manual Stooq CSVs.
- Saves per-series source provenance (series_sources_dev.parquet) and rejected non-positive log.
- Recomputes the post-Step-A coverage baseline via Module 1's own compute_formation_coverage.
- By default does NOT freeze data/MANIFEST.sha256 (pass --freeze-manifest only after approval).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

from whenpairs.config import REPO_ROOT, enforce_dev_cutoff, get_sec_user_agent, load_yaml
from whenpairs.data.calendar import extract_spy_calendar, generate_walkforward_windows
from whenpairs.data.prices import (
    align_and_forward_fill,
    download_dev_prices,
    download_dev_tbill,
    write_data_manifest,
)
from whenpairs.data.universe import (
    compute_formation_coverage,
    get_pinned_pit_url,
    load_active_sectors,
    load_entity_table_from_audit,
    load_pit_snapshots,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download development data (2010-2021).")
    parser.add_argument(
        "--all-four-sectors-baseline",
        action="store_true",
        help="Compute coverage baseline across all 4 sectors (Utilities/Energy/Banks/Staples).",
    )
    parser.add_argument(
        "--freeze-manifest",
        action="store_true",
        help="Write SHA-256 hashes to data/MANIFEST.sha256 (only after coverage is settled).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    u_cfg = load_yaml("universe.yaml")
    dev_start = str(u_cfg["periods"]["development_start"])
    dev_end = enforce_dev_cutoff(str(u_cfg["periods"]["development_end"])).isoformat()

    sectors_for_run = (
        ["Utilities", "Energy", "Financials_Banks", "Consumer_Staples"]
        if args.all_four_sectors_baseline
        else load_active_sectors()
    )

    raw_dir = REPO_ROOT / "data" / "raw"
    out_dir = REPO_ROOT / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    manual_dir = REPO_ROOT / str(u_cfg["p2_2_coverage"]["manual_stooq_dir"])
    overlap_tk = str(u_cfg["sources"]["stooq_overlap_check_ticker"])
    max_ffill = int(u_cfg["sources"]["price_qc"]["max_interior_ffill_days"])

    # 1) Download SPY dev calendar
    spy_raw = yf.download(
        "SPY",
        start=dev_start,
        end=(pd.Timestamp(dev_end) + pd.Timedelta(days=1)).date().isoformat(),
        auto_adjust=True,
        progress=False,
    )
    spy_cal = extract_spy_calendar(spy_raw, allow_heldout=False)
    pd.DataFrame({"date": spy_cal}).to_parquet(out_dir / "spy_calendar.parquet", index=False)

    # 2) Download pinned fja05680 PIT CSV -> save raw copy + dev-filtered parquet
    pit_url, pit_sha = get_pinned_pit_url()
    raw_pit_path = REPO_ROOT / str(u_cfg["sources"]["pit_membership"]["raw_local_path"])
    r = requests.get(pit_url, headers={"User-Agent": get_sec_user_agent()}, timeout=30)
    r.raise_for_status()
    raw_pit_path.write_text(r.text, encoding="utf-8")

    pit_dev = load_pit_snapshots(raw_pit_path, end_date=dev_end, allow_heldout=False)
    pit_dev.to_parquet(out_dir / "pit_snapshots_dev.parquet", index=False)

    # 3) Build canonical entity table incorporating Step A renames, splits, and exclusions
    audit_path = REPO_ROOT / "docs" / "p2_2_clean_audit_tickers.csv"
    entity_table = load_entity_table_from_audit(audit_path)
    query_tickers = sorted(
        {
            rec.price_query_ticker
            for rec in entity_table.values()
            if rec.sector in sectors_for_run and rec.price_query_ticker
        }
    )

    # 4) Download & validate prices (with gated Stooq merge + per-series source provenance)
    open_raw, close_raw, flags_df, rejected_df, sources_df = download_dev_prices(
        query_tickers,
        start=dev_start,
        end=dev_end,
        manual_stooq_dir=manual_dir,
        overlap_check_ticker=overlap_tk,
        allow_heldout=False,
    )
    manual_fred_csv = REPO_ROOT / str(u_cfg["sources"]["risk_free_manual_csv"])
    open_al, close_al, is_ff = align_and_forward_fill(
        open_raw, close_raw, spy_cal, max_ffill_days=max_ffill
    )
    tbill, tbill_source = download_dev_tbill(
        spy_cal,
        start=dev_start,
        end=dev_end,
        manual_fred_csv=manual_fred_csv,
        allow_heldout=False,
    )
    tbill_prov = pd.DataFrame(
        [
            {
                "ticker": "DTB3",
                "source": tbill_source,
                "mapped_from": "",
                "adjustment_verified": tbill_source in {"fred_DTB3", "fred_DTB3_manual"},
            }
        ]
    )
    sources_with_tbill = pd.concat([sources_df, tbill_prov], ignore_index=True)

    open_al.to_parquet(out_dir / "open_prices_dev.parquet")
    close_al.to_parquet(out_dir / "close_prices_dev.parquet")
    is_ff.to_parquet(out_dir / "is_ffilled_dev.parquet")
    sources_with_tbill.to_parquet(out_dir / "series_sources_dev.parquet", index=False)
    tbill.to_frame().to_parquet(out_dir / "tbill_daily_dev.parquet")
    flags_df.to_csv(REPO_ROOT / "docs" / "dev_flagged_large_moves.csv", index=False)
    rejected_df.to_csv(REPO_ROOT / "docs" / "dev_rejected_non_positive.csv", index=False)

    # 5) Recompute authoritative post-Step-A coverage baseline via compute_formation_coverage
    windows = generate_walkforward_windows(start=dev_start, end=dev_end, allow_heldout=False)
    win_df, sum_df = compute_formation_coverage(
        windows=windows,
        snapshots=pit_dev,
        entity_table=entity_table,
        close_df=close_al,
        is_ffilled_df=is_ff,
        spy_calendar=spy_cal,
        active_sectors=sectors_for_run,
        max_missing_days=max_ffill,
    )
    win_df.to_csv(REPO_ROOT / "docs" / "p2_2_post_step_a_windows.csv", index=False)
    baseline_payload = {
        "pit_commit_sha": pit_sha,
        "dev_period": f"{dev_start} to {dev_end}",
        "windows_count": len(windows),
        "sectors_evaluated": sectors_for_run,
        "tbill_source": tbill_source,
        "source_counts": sources_with_tbill["source"].value_counts().to_dict(),
        "flagged_gt50pct_moves_count": int(len(flags_df)),
        "rejected_non_positive_cells_count": int(len(rejected_df)),
        "sector_summary": sum_df.to_dict(orient="records"),
    }
    (REPO_ROOT / "docs" / "p2_2_post_step_a_coverage_baseline.json").write_text(
        json.dumps(baseline_payload, indent=2), encoding="utf-8"
    )
    print(json.dumps(baseline_payload, indent=2))

    if args.freeze_manifest:
        extra_raw = [raw_pit_path, audit_path]
        if tbill_source == "fred_DTB3_manual" and manual_fred_csv.exists():
            extra_raw.append(manual_fred_csv)
        manifest_path = write_data_manifest(
            out_dir,
            Path(REPO_ROOT / "data" / "MANIFEST.sha256"),
            extra_files=extra_raw,
            tbill_source=tbill_source,
            manifest_version="1.1",
            exclude_names={"pairs_formation_dev.parquet"},
        )
        print(f"Froze data manifest at {manifest_path}.")
    else:
        print("Manifest NOT frozen (--freeze-manifest omitted).")


if __name__ == "__main__":
    main()
