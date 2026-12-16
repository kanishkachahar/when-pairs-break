"""Stage 5A: Download & cache dev 8-Ks (<= 2021-12-31), extract sentences, export blind domain CSV.

Strict rules enforced:
- Uses SEC_USER_AGENT from git-ignored .env (never committed).
- Enforces <= 2021-12-31 cutoff via enforce_dev_cutoff (zero held-out filings).
- Maps naive-selected entities to canonical CIKs via Module 1's entity table.
- Rate-limited <= 7 req/s with backoff and persistent local cache under data/raw/edgar/.
- Outputs:
  - data/processed/edgar_8k_dev.parquet (git-ignored)
  - data/processed/edgar_sentences_dev.parquet (git-ignored)
  - docs/domain_labels/domain_8k_to_label.csv (blind: sentence_id, sentence, label; shuffled)
  - docs/domain_labels/domain_8k_key.csv (metadata + exact IPW sampling weights)
  - docs/module_5a_edgar_counts.json (per-year, per-item, per-stratum summary)
  - data/EDGAR_MANIFEST.sha256 (hashes of raw cache index + processed Parquets + domain CSVs)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from whenpairs.config import REPO_ROOT, enforce_dev_cutoff, load_yaml
from whenpairs.data.calendar import generate_walkforward_windows
from whenpairs.data.edgar import (
    RateLimitedSECSession,
    deduplicate_and_merge_same_day_filings,
    fetch_company_8k_index,
    fetch_filing_texts,
    get_naive_cik_active_windows,
    parse_item_codes,
    write_edgar_manifest,
)
from whenpairs.data.universe import load_entity_table_from_audit
from whenpairs.nlp.sentences import (
    assign_item_stratum,
    extract_eligible_sentences,
    sample_blind_domain_set,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 5A: Download dev 8-Ks, extract eligible sentences, export blind CSV."
    )
    parser.add_argument(
        "--from-cached-events",
        action="store_true",
        help=(
            "Skip SEC index/HTML fetching and regenerate edgar_sentences_dev.parquet, "
            "blind domain CSV/key, counts JSON, and EDGAR_MANIFEST.sha256 from existing "
            "data/processed/edgar_8k_dev.parquet."
        ),
    )
    args = parser.parse_args()

    u_cfg = load_yaml("universe.yaml")
    f_cfg = load_yaml("filings.yaml")
    ed_cfg = f_cfg["edgar"]

    dev_start = str(u_cfg["periods"]["development_start"])
    dev_end = enforce_dev_cutoff(str(u_cfg["periods"]["development_end"])).isoformat()

    proc_dir = REPO_ROOT / "data" / "processed"
    raw_edgar_dir = REPO_ROOT / str(ed_cfg["cache_dir"])
    filings_parquet = proc_dir / "edgar_8k_dev.parquet"
    sentences_parquet = proc_dir / "edgar_sentences_dev.parquet"
    summary_path = REPO_ROOT / "docs" / "module_5a_edgar_counts.json"

    if args.from_cached_events:
        if not filings_parquet.exists():
            raise FileNotFoundError(f"Cached events file not found: {filings_parquet}")
        events_df = pd.read_parquet(filings_parquet)
        prev_summary = (
            json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        )
        unique_ciks_queried = int(
            prev_summary.get("unique_ciks_queried", events_df["cik"].nunique())
        )
        raw_indexed_count = int(
            prev_summary.get("raw_filings_indexed_before_dedup_merge", len(events_df))
        )
        raw_ok_count = int(prev_summary.get("raw_filings_fetched_ok", len(events_df)))
        raw_failed_count = int(prev_summary.get("raw_filings_failed_http", 0))
        net_reqs = 0
        cache_hits = 0
        print(f"Loaded {len(events_df):,} cached merged dev 8-K events from {filings_parquet}")
    else:
        spy_cal = pd.DatetimeIndex(pd.read_parquet(proc_dir / "spy_calendar.parquet")["date"])
        formation_df = pd.read_parquet(proc_dir / "pairs_formation_dev.parquet")
        entity_table = load_entity_table_from_audit(
            REPO_ROOT / "docs" / "p2_2_clean_audit_tickers.csv"
        )

        wf_cfg = u_cfg["walkforward"]
        windows = generate_walkforward_windows(
            start=dev_start,
            end=dev_end,
            formation_months=int(wf_cfg["formation_months"]),
            trading_months=int(wf_cfg["trading_months"]),
            step_months=int(wf_cfg["step_months"]),
            allow_heldout=False,
        )

        lookback_d = int(ed_cfg["lookback_trading_days"])
        event_post_d = int(f_cfg["event_study"]["window_end_day"])
        cik_map = get_naive_cik_active_windows(
            formation_df=formation_df,
            windows=windows,
            entity_table=entity_table,
            spy_calendar=spy_cal,
            lookback_trading_days=lookback_d,
            event_post_trading_days=event_post_d,
            end_date=dev_end,
            allow_heldout=False,
        )

        session = RateLimitedSECSession(
            cache_dir=raw_edgar_dir,
            max_requests_per_second=float(ed_cfg["max_requests_per_second"]),
            max_retries=int(ed_cfg.get("max_retries", 5)),
            backoff_base_seconds=float(ed_cfg.get("backoff_base_seconds", 1.0)),
        )

        # 1) Fetch and filter 8-K index for all naive-selected CIKs (strictly <= 2021-12-31)
        index_parts: list[pd.DataFrame] = []
        for cik10, info in sorted(cik_map.items()):
            primary_tk = "/".join(info["tickers"])
            idx_df = fetch_company_8k_index(
                cik=cik10,
                ticker=primary_tk,
                sector=str(info["sector"]),
                session=session,
                spy_calendar=spy_cal,
                active_ranges=info["ranges"],
                start_date="2010-12-01",
                end_date=dev_end,
                eligible_items=list(ed_cfg["eligible_items"]),
                exclude_amendments_if_original=bool(
                    ed_cfg["exclude_amendments_if_original_exists"]
                ),
                allow_heldout=False,
            )
            if not idx_df.empty:
                index_parts.append(idx_df)

        raw_index_df = pd.concat(index_parts, ignore_index=True) if index_parts else pd.DataFrame()
        print(
            f"Indexed {len(raw_index_df):,} eligible 8-K filings across {len(cik_map)} CIKs "
            f"(<= {dev_end}). Fetching cached/remote body + Exhibit 99.1..."
        )

        # 2) Fetch primary 8-K HTML + Exhibit 99.1 concurrently under strict <=7 req/s global cap
        include_ex99 = bool(ed_cfg["include_exhibit_99_1"])
        raw_records = raw_index_df.to_dict(orient="records")
        total_f = len(raw_records)
        enriched_rows: list[dict] = []
        failed_rows: list[dict] = []

        def _fetch_one(rec: dict) -> tuple[dict, str | None]:
            try:
                body_txt, ex99_txt, ex99_names = fetch_filing_texts(
                    rec, session=session, include_exhibit_99_1=include_ex99
                )
                out = dict(rec)
                out["body_text"] = body_txt
                out["ex99_1_text"] = ex99_txt
                out["ex99_1_docs"] = "|".join(ex99_names)
                return out, None
            except Exception as exc:  # noqa: BLE001
                out = dict(rec)
                out["body_text"] = ""
                out["ex99_1_text"] = ""
                out["ex99_1_docs"] = ""
                return out, str(exc)

        completed = 0
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_fetch_one, rec) for rec in raw_records]
            for fut in as_completed(futs):
                rec_out, err = fut.result()
                completed += 1
                if err is not None:
                    failed_rows.append(
                        {
                            "cik": rec_out["cik"],
                            "ticker": rec_out["ticker"],
                            "accession_number": rec_out["accession_number"],
                            "filing_date": rec_out["filing_date"],
                            "error": err,
                        }
                    )
                else:
                    enriched_rows.append(rec_out)
                if completed % 500 == 0 or completed == total_f:
                    print(
                        f"  Processed {completed}/{total_f} filings "
                        f"(ok={len(enriched_rows)}, failed={len(failed_rows)}, "
                        f"net_reqs={session.network_requests_made}, "
                        f"cache_hits={session.cache_hits})"
                    )

        if failed_rows:
            pd.DataFrame(failed_rows).to_csv(
                REPO_ROOT / "docs" / "module_5a_failed_urls.csv", index=False
            )

        raw_filings_df = pd.DataFrame(enriched_rows)
        events_df = deduplicate_and_merge_same_day_filings(
            raw_filings_df,
            deduplicate_exact_hash=bool(ed_cfg["deduplicate_exact_hash"]),
            merge_same_day=bool(ed_cfg["merge_same_day_filings"]),
        )
        events_df["event_id"] = [f"EV{i + 1:05d}" for i in range(len(events_df))]
        events_df.to_parquet(filings_parquet, index=False)

        unique_ciks_queried = len(cik_map)
        raw_indexed_count = int(len(raw_index_df))
        raw_ok_count = int(len(raw_filings_df))
        raw_failed_count = int(len(failed_rows))
        net_reqs = int(session.network_requests_made)
        cache_hits = int(session.cache_hits)

    # Hard cutoff assertion on final events
    assert not events_df.empty, "No eligible dev 8-K filings retrieved."
    assert str(events_df["filing_date"].max()) <= dev_end
    assert str(events_df["usable_open_date"].max()) <= dev_end

    # 3) Extract eligible sentences (body + Exhibit 99.1) and assign item-group strata
    strata_priority = list(f_cfg["domain_sampling"]["strata_priority"])
    sent_rows: list[dict] = []
    for ev in events_df.itertuples(index=False):
        stratum = assign_item_stratum(str(ev.eligible_items), strata_priority)
        for part_name, txt in [("body", str(ev.body_text)), ("ex99_1", str(ev.ex99_1_text))]:
            sents = extract_eligible_sentences(txt)
            for s_idx, sent in enumerate(sents):
                sent_rows.append(
                    {
                        "event_id": str(ev.event_id),
                        "cik": str(ev.cik),
                        "ticker": str(ev.ticker),
                        "sector": str(ev.sector),
                        "filing_date": str(ev.filing_date),
                        "usable_open_date": str(ev.usable_open_date),
                        "accession_numbers": str(ev.accession_numbers),
                        "eligible_items": str(ev.eligible_items),
                        "stratum": stratum,
                        "source_part": part_name,
                        "sentence_idx": s_idx,
                        "sentence": sent,
                        "sentence_sha256": hashlib.sha256(
                            sent.strip().lower().encode("utf-8")
                        ).hexdigest(),
                    }
                )

    sentences_df = pd.DataFrame(sent_rows)
    sentences_df.to_parquet(sentences_parquet, index=False)

    # 4) Export shuffled blind labelling CSV + separate key CSV with exact IPW weights
    domain_dir = REPO_ROOT / "docs" / "domain_labels"
    domain_dir.mkdir(parents=True, exist_ok=True)
    blind_df, key_df = sample_blind_domain_set(sentences_df)
    blind_path = domain_dir / "domain_8k_to_label.csv"
    key_path = domain_dir / "domain_8k_key.csv"
    blind_df.to_csv(blind_path, index=False)
    key_df.to_csv(key_path, index=False)

    # 5) Write EDGAR manifest hashing all cached raw files + processed Parquets + domain CSVs
    manifest_path = write_edgar_manifest(
        raw_edgar_dir=raw_edgar_dir,
        tracked_files=[filings_parquet, sentences_parquet, blind_path, key_path],
        manifest_path=REPO_ROOT / str(ed_cfg["manifest_path"]),
        dev_cutoff=dev_end,
    )

    # 6) Compute and save per-year, per-item, and per-stratum summary counts
    events_df["filing_year"] = events_df["filing_date"].str.slice(0, 4)
    counts_by_year = events_df["filing_year"].value_counts().sort_index().to_dict()
    item_counts: dict[str, int] = {it: 0 for it in ed_cfg["eligible_items"]}
    for it_str in events_df["eligible_items"]:
        for it in parse_item_codes(it_str):
            if it in item_counts:
                item_counts[it] += 1

    stratum_summary = (
        key_df.groupby("stratum")
        .agg(
            N_stratum=("N_stratum", "first"),
            n_sampled=("n_stratum", "first"),
            ipw_weight=("ipw_weight", "first"),
        )
        .reset_index()
        .to_dict(orient="records")
    )

    summary_payload = {
        "dev_cutoff": dev_end,
        "max_filing_date_observed": str(events_df["filing_date"].max()),
        "max_usable_open_date_observed": str(events_df["usable_open_date"].max()),
        "cutoff_check_passed": bool(
            str(events_df["filing_date"].max()) <= dev_end
            and str(events_df["usable_open_date"].max()) <= dev_end
        ),
        "unique_ciks_queried": unique_ciks_queried,
        "raw_filings_indexed_before_dedup_merge": raw_indexed_count,
        "raw_filings_fetched_ok": raw_ok_count,
        "raw_filings_failed_http": raw_failed_count,
        "merged_dedup_events": int(len(events_df)),
        "events_with_ex99_1": int(events_df["has_ex99_1"].sum()),
        "total_eligible_sentences": int(len(sentences_df)),
        "unique_eligible_sentences": int(sentences_df["sentence_sha256"].nunique()),
        "domain_blind_sentences_exported": int(len(blind_df)),
        "ipw_weight_sum": float(key_df["ipw_weight"].sum()),
        "sec_network_requests": net_reqs,
        "sec_cache_hits": cache_hits,
        "events_by_year": counts_by_year,
        "events_by_item": item_counts,
        "domain_strata_summary": stratum_summary,
        "manifest_path": manifest_path.relative_to(REPO_ROOT).as_posix(),
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print("\n=== STAGE 5A EDGAR SUMMARY ===")
    print(json.dumps(summary_payload, indent=2))


if __name__ == "__main__":
    main()
