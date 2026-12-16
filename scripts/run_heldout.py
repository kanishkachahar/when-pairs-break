"""Single-shot frozen held-out runner (2022-01-01 to 2026-11-30).

Strict research-protocol guards:
1. Verifies git tag ``p2-heldout-frozen`` exists, ``HEAD`` matches the frozen tag commit,
   and ``src/``, ``configs/``, ``scripts/`` have no uncommitted edits.
2. Refuses to run if ``docs/heldout/heldout_summary.json`` already exists (one-shot only,
   even if ``--resume-after-crash`` is supplied).
3. Writes ``docs/heldout/heldout_attempts.json`` immediately after the guard passes (before
   any held-out download). If a prior attempt exists without ``heldout_summary.json``,
   refuses to run unless ``--resume-after-crash "<reason>"`` is explicitly passed.
4. Fails loudly if the Wikipedia S&P 500 membership-gap patch (2026-08-18 -> 2026-11-30)
   cannot be fetched or parsed (never silently carries the last snapshot forward).
5. Classifies every held-out-period S&P 500 entrant (and any recycled ticker re-entering
   under a new SEC CIK, such as CEG 2022) via metadata-only PIT GICS/SIC rules before
   downloading prices, and logs them to ``docs/heldout/heldout_entrants.csv``.
6. Keeps the 3 active sectors fixed from dev (Utilities, Financials_Banks, Consumer_Staples)
   regardless of held-out coverage, while measuring and disclosing held-out per-sector
   missing-entirely rates (explicitly tracking 2023 bank failures SIVB, SBNY, FRC).
7. Enforces FRED DTB3 for the risk-free rate (no silent ^IRX fallback) and uses strictly
   frozen parameters + frozen M2 checkpoint + ``min_cell_pool_size = 5`` matched placebo.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import subprocess
import time
from collections.abc import Callable
from io import StringIO
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import requests
import torch
import yfinance as yf
from scipy.stats import kurtosis, skew
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from whenpairs.backtest.engine import BacktestConfig
from whenpairs.backtest.walkforward import run_walkforward_backtest
from whenpairs.config import CONFIGS_DIR, REPO_ROOT, get_sec_user_agent, load_yaml
from whenpairs.data.calendar import generate_walkforward_windows
from whenpairs.data.edgar import (
    SEC_SUBMISSIONS_BASE,
    RateLimitedSECSession,
    deduplicate_and_merge_same_day_filings,
    fetch_company_8k_index,
    fetch_filing_texts,
    get_naive_cik_active_windows,
    write_edgar_manifest,
)
from whenpairs.data.prices import (
    align_and_forward_fill,
    download_dev_tbill,
)
from whenpairs.data.universe import (
    TARGET_BANK_SUBS,
    EntityRecord,
    classify_sic_to_sector,
    compute_formation_coverage,
    load_entity_table_from_audit,
    normalize_ticker,
)
from whenpairs.eval.bootstrap import (
    paired_block_bootstrap_sharpe_diff,
    stationary_block_bootstrap_sharpe,
)
from whenpairs.eval.deflated_sharpe import expected_max_sharpe_sr0, probabilistic_sharpe_ratio
from whenpairs.eval.metrics import classify_three_way_outcome, compute_strategy_metrics
from whenpairs.events.event_study import (
    bootstrap_event_study,
    build_event_study_panel,
    save_event_study_plot,
)
from whenpairs.events.stopout_model import build_rq4_trade_features, run_walkforward_rq4
from whenpairs.nlp.bert_ft import BertSentimentModel, resolve_torch_device
from whenpairs.nlp.score import score_edgar_corpus
from whenpairs.nlp.sentences import extract_eligible_sentences
from whenpairs.pairs.selection import run_window_pair_selection, summarize_window_counts
from whenpairs.veto.placebo import (
    UNDERPOWERED_DIAGNOSTIC_LABEL,
    default_placebo_workers,
    run_matched_placebo,
    save_placebo_distribution_plot,
)
from whenpairs.veto.veto import FilingVetoIndex, build_filing_veto_fn

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

REQUIRED_FREEZE_TAG = "p2-heldout-frozen"
KNOWN_2023_BANK_FAILURES = ("SIVB", "SBNY", "FRC")
WIKIPEDIA_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
WIKIPEDIA_SP500_CHANGES_URL = "https://en.wikipedia.org/wiki/Historical_components_of_the_S%26P_500"
SEC_COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"


# ---------------------------------------------------------------------------
# Freeze guard & attempt audit logging (A4 + HEAD==tag check)
# ---------------------------------------------------------------------------


def verify_freeze_tag_and_one_shot(
    repo_root: Path = REPO_ROOT,
    tag_name: str = REQUIRED_FREEZE_TAG,
    heldout_summary_path: Path | None = None,
    attempts_log_path: Path | None = None,
    resume_after_crash_reason: str | None = None,
) -> dict[str, Any]:
    """Enforce freeze tag, clean tree, HEAD==tag, one-shot summary, and attempt log."""
    out_summary = (
        heldout_summary_path
        if heldout_summary_path is not None
        else repo_root / "docs" / "heldout" / "heldout_summary.json"
    )
    attempts_path = (
        attempts_log_path
        if attempts_log_path is not None
        else out_summary.parent / "heldout_attempts.json"
    )

    if out_summary.exists():
        raise RuntimeError(
            f"Held-out evaluation already exists at {out_summary}. "
            "Per the research protocol, held-out runs strictly ONCE."
        )

    tag_proc = subprocess.run(
        ["git", "rev-parse", "--verify", f"refs/tags/{tag_name}"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if tag_proc.returncode != 0:
        raise RuntimeError(
            f"Freeze tag '{tag_name}' does not exist. Create the annotated freeze tag "
            "before running scripts/run_heldout.py."
        )
    tag_commit = subprocess.run(
        ["git", "rev-list", "-n", "1", tag_name],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    head_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if tag_commit != head_commit:
        raise RuntimeError(
            f"HEAD ({head_commit[:10]}) does not match freeze tag '{tag_name}' "
            f"({tag_commit[:10]}). Checkout the frozen tag commit before running held-out."
        )

    dirty_proc = subprocess.run(
        ["git", "status", "--porcelain", "--", "src", "configs", "scripts"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    if dirty_proc.stdout.strip():
        raise RuntimeError(
            "Uncommitted changes detected in src/, configs/, or scripts/. "
            "Commit and freeze before running held-out evaluation."
        )

    # Attempt audit log check (A4)
    prior_attempts: list[dict[str, Any]] = []
    if attempts_path.exists():
        prior_payload = json.loads(attempts_path.read_text(encoding="utf-8"))
        prior_attempts = list(prior_payload.get("attempts", []))
        if not resume_after_crash_reason or not resume_after_crash_reason.strip():
            raise RuntimeError(
                f"Prior held-out attempt record exists at {attempts_path} without "
                f"{out_summary.name}. Refusing to re-run silently. If the prior run crashed, "
                'pass --resume-after-crash "<reason>" and disclose the crash/resume in README.md.'
            )

    attempt_id = len(prior_attempts) + 1
    entry: dict[str, Any] = {
        "attempt_id": attempt_id,
        "started_utc": dt.datetime.now(dt.UTC).isoformat(),
        "freeze_tag": tag_name,
        "tag_commit": tag_commit,
        "head_commit": head_commit,
        "is_resume_after_crash": bool(len(prior_attempts) > 0),
        "resume_reason": resume_after_crash_reason.strip() if resume_after_crash_reason else None,
        "status": "started",
    }
    prior_attempts.append(entry)
    attempts_path.parent.mkdir(parents=True, exist_ok=True)
    attempts_path.write_text(
        json.dumps({"attempts": prior_attempts}, indent=2) + "\n",
        encoding="utf-8",
    )

    return {
        "freeze_tag": tag_name,
        "tag_commit": tag_commit,
        "head_commit": head_commit,
        "attempt_id": attempt_id,
        "attempts_log_path": str(attempts_path),
        "is_resume_after_crash": entry["is_resume_after_crash"],
    }


def _update_attempt_status(
    attempts_path: Path,
    attempt_id: int,
    status: str,
    error_detail: str | None = None,
) -> None:
    if not attempts_path.exists():
        return
    payload = json.loads(attempts_path.read_text(encoding="utf-8"))
    for att in payload.get("attempts", []):
        if int(att.get("attempt_id", -1)) == attempt_id:
            att["status"] = status
            att["finished_utc"] = dt.datetime.now(dt.UTC).isoformat()
            if error_detail is not None:
                att["error_detail"] = error_detail
    attempts_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Wikipedia membership-gap patcher (A3: fail loudly) & GICS metadata table
# ---------------------------------------------------------------------------


def _build_wikipedia_user_agent() -> str:
    """Build a Wikimedia-compliant User-Agent using SEC_USER_AGENT contact info (safe fallback)."""
    try:
        contact = get_sec_user_agent().strip()
    except (ValueError, RuntimeError):
        contact = ""
    if contact:
        return f"when-pairs-break-research/1.0 ({contact})"
    return "when-pairs-break-research/1.0"


def _fetch_wikipedia_sp500_html(
    url: str = WIKIPEDIA_SP500_URL,
    max_retries: int = 3,
    backoff_base: float = 1.0,
    http_get: Callable[..., Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> str:
    getter = http_get if http_get is not None else requests.get
    headers = {"User-Agent": _build_wikipedia_user_agent()}
    last_err = ""
    for attempt in range(1, max_retries + 1):
        try:
            resp = getter(url, headers=headers, timeout=30)
            resp.raise_for_status()
            text = str(resp.text)
            if text and len(text) >= 500:
                return text
            last_err = "response unexpectedly empty"
        except requests.RequestException as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        if attempt < max_retries:
            sleep_fn(backoff_base * (2.0 ** (attempt - 1)))
    raise RuntimeError(
        f"Failed to fetch Wikipedia S&P 500 membership page ({url}) after "
        f"{max_retries} attempts: {last_err}"
    )


def _flatten_html_columns(df: pd.DataFrame) -> list[str]:
    return [
        "_".join(str(part).strip() for part in col if str(part).strip()).lower()
        if isinstance(col, tuple)
        else str(col).strip().lower()
        for col in df.columns
    ]


def _is_constituents_columns(cols: list[str]) -> bool:
    has_sym = any("symbol" in c or "ticker" in c for c in cols)
    has_sec = any("gics sector" in c or c == "sector" for c in cols)
    return has_sym and has_sec


def _is_changes_columns(cols: list[str]) -> bool:
    has_date = any("date" in c for c in cols)
    has_add = any("added" in c and "ticker" in c for c in cols)
    has_rem = any("removed" in c and "ticker" in c for c in cols)
    return has_date and has_add and has_rem


def _select_wikipedia_table(
    html_text: str,
    table_id: str,
    matcher: Callable[[list[str]], bool],
    label: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Select a Wikipedia HTML table by ``id`` first, else scan all tables by flattened columns."""
    try:
        id_tables = pd.read_html(StringIO(html_text), attrs={"id": table_id}, flavor="lxml")
    except ValueError:
        id_tables = []
    except Exception as exc:
        raise RuntimeError(
            f"Failed to parse HTML tables from Wikipedia S&P 500 page: {exc}"
        ) from exc

    for tbl in id_tables:
        if tbl.empty:
            continue
        cols = _flatten_html_columns(tbl)
        if matcher(cols):
            out = tbl.copy()
            out.columns = pd.Index(cols)
            return out, cols

    try:
        all_tables = pd.read_html(StringIO(html_text), flavor="lxml")
    except Exception as exc:
        raise RuntimeError(
            f"Failed to parse HTML tables from Wikipedia S&P 500 page: {exc}"
        ) from exc

    for tbl in all_tables:
        if tbl.empty:
            continue
        cols = _flatten_html_columns(tbl)
        if matcher(cols):
            out = tbl.copy()
            out.columns = pd.Index(cols)
            return out, cols

    raise RuntimeError(
        f"Wikipedia S&P 500 page missing expected {label} table "
        f"(checked id='{table_id}' and {len(all_tables)} total HTML table(s))."
    )


def parse_wikipedia_gics_map(html_text: str) -> dict[str, dict[str, str]]:
    """Parse current S&P 500 constituents table (Symbol, Security, GICS Sector/Sub-Industry)."""
    const_tbl, cols = _select_wikipedia_table(
        html_text=html_text,
        table_id="constituents",
        matcher=_is_constituents_columns,
        label="Constituents",
    )

    sym_col = next((c for c in cols if "symbol" in c or "ticker" in c), None)
    sec_col = next((c for c in cols if "gics sector" in c or c == "sector"), None)
    sub_col = next((c for c in cols if "sub-industry" in c or "sub industry" in c), None)
    name_col = next((c for c in cols if "security" in c or "company" in c), None)
    if sym_col is None or sec_col is None:
        raise RuntimeError(
            f"Wikipedia S&P 500 constituents table missing Symbol/GICS Sector columns: {cols}"
        )

    out: dict[str, dict[str, str]] = {}
    for _, row in const_tbl.iterrows():
        tk = normalize_ticker(row[sym_col])
        if not tk:
            continue
        out[tk] = {
            "company_name": str(row[name_col]).strip() if name_col else tk,
            "gics_sector": str(row[sec_col]).strip(),
            "gics_sub_industry": str(row[sub_col]).strip() if sub_col else "",
        }
    return out


def patch_membership_gap_from_wikipedia(
    raw_hist_csv: Path,
    heldout_end: str,
    patch_log_path: Path,
    html_text: str | None = None,
    changes_html_text: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """Extend fja05680 S&P 500 snapshots to ``heldout_end`` (fails loudly on fetch/parse error)."""
    hist_df = pd.read_csv(raw_hist_csv)
    hist_df["date"] = pd.to_datetime(hist_df["date"])
    hist_df = hist_df.sort_values("date").reset_index(drop=True)
    last_snap_date = pd.Timestamp(hist_df["date"].max())
    target_end = pd.Timestamp(heldout_end)

    applied_changes: list[dict[str, str]] = []
    constituents_html = (
        html_text if html_text is not None else _fetch_wikipedia_sp500_html(WIKIPEDIA_SP500_URL)
    )
    fetch_status = "not_needed"

    if last_snap_date < target_end:
        if changes_html_text is not None:
            raw_changes_html = changes_html_text
        elif html_text is not None:
            raw_changes_html = html_text
        else:
            raw_changes_html = _fetch_wikipedia_sp500_html(WIKIPEDIA_SP500_CHANGES_URL)

        changes_tbl, cols = _select_wikipedia_table(
            html_text=raw_changes_html,
            table_id="changes",
            matcher=_is_changes_columns,
            label="Changes",
        )
        date_col = next((c for c in cols if "date" in c), None)
        add_col = next((c for c in cols if "added" in c and "ticker" in c), None)
        rem_col = next((c for c in cols if "removed" in c and "ticker" in c), None)
        if date_col is None or add_col is None or rem_col is None:
            raise RuntimeError(
                f"Wikipedia Changes table missing required Date/Added Ticker/Removed Ticker "
                f"columns; found: {cols}"
            )

        changes_tbl["_dt"] = pd.to_datetime(changes_tbl[date_col], errors="coerce")
        if int(changes_tbl["_dt"].notna().sum()) == 0:
            raise RuntimeError("Wikipedia Changes table has zero parseable dates.")

        fetch_status = "fetched_wikipedia_changes_table"
        gap_ch = changes_tbl[
            (changes_tbl["_dt"] > last_snap_date) & (changes_tbl["_dt"] <= target_end)
        ].sort_values("_dt")

        cur_members = {
            normalize_ticker(t)
            for t in str(hist_df.iloc[-1]["tickers"]).split(",")
            if normalize_ticker(t)
        }
        new_rows: list[dict[str, Any]] = []
        for dt_val, grp in gap_ch.groupby("_dt", sort=True):
            for _, row in grp.iterrows():
                add_tk = normalize_ticker(row[add_col])
                rem_tk = normalize_ticker(row[rem_col])
                if rem_tk and rem_tk in cur_members:
                    cur_members.remove(rem_tk)
                if add_tk:
                    cur_members.add(add_tk)
                applied_changes.append(
                    {
                        "date": pd.Timestamp(dt_val).date().isoformat(),
                        "added": add_tk,
                        "removed": rem_tk,
                    }
                )
            new_rows.append(
                {
                    "date": pd.Timestamp(dt_val),
                    "tickers": ",".join(sorted(cur_members)),
                }
            )
        if new_rows:
            hist_df = pd.concat([hist_df, pd.DataFrame(new_rows)], ignore_index=True)

    patch_log_path.parent.mkdir(parents=True, exist_ok=True)
    last_snap_iso = last_snap_date.date().isoformat()
    lines = [
        "# Held-Out S&P 500 Membership Gap Patch Log",
        "",
        f"- **Base file:** `{raw_hist_csv.name}` (last snapshot `{last_snap_iso}`)",
        f"- **Target held-out end:** `{target_end.date().isoformat()}`",
        f"- **Constituents source:** {WIKIPEDIA_SP500_URL}",
        f"- **Changes source:** {WIKIPEDIA_SP500_CHANGES_URL}",
        f"- **Status:** `{fetch_status}`",
        f"- **Applied changes in gap:** `{len(applied_changes)}`",
        "",
    ]
    if applied_changes:
        lines.append("| Date | Added | Removed |")
        lines.append("|---|---|---|")
        for ch in applied_changes:
            lines.append(f"| {ch['date']} | {ch['added']} | {ch['removed']} |")
    patch_log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return hist_df.sort_values("date").reset_index(drop=True), constituents_html


# ---------------------------------------------------------------------------
# Held-out entrants metadata classifier (A1 — metadata only, zero prices)
# ---------------------------------------------------------------------------


def _map_gics_to_project_sector(gics_sector: str, gics_sub_industry: str) -> str | None:
    sec = gics_sector.strip()
    sub = gics_sub_industry.strip()
    if sec == "Utilities":
        return "Utilities"
    if sec == "Consumer Staples":
        return "Consumer_Staples"
    if sec == "Financials" and sub in TARGET_BANK_SUBS:
        return "Financials_Banks"
    if sec == "Energy":
        return "Energy"
    return None


def fetch_sec_company_tickers_map(session: RateLimitedSECSession) -> dict[str, dict[str, str]]:
    """Fetch SEC ticker->CIK mapping (metadata only) via the rate-limited SEC session."""
    raw = session.fetch_json(SEC_COMPANY_TICKERS_URL, "company_tickers.json")
    out: dict[str, dict[str, str]] = {}
    for item in raw.values():
        if not isinstance(item, dict):
            continue
        tk = normalize_ticker(item.get("ticker", ""))
        if not tk:
            continue
        cik_str = str(int(item["cik_str"])).zfill(10)
        out[tk] = {"cik": cik_str, "company_name": str(item.get("title", "")).strip()}
    return out


def _extract_earliest_edgar_filing(sub_json: dict[str, Any]) -> str:
    dates: list[str] = []
    recent = sub_json.get("filings", {}).get("recent", {})
    if isinstance(recent, dict):
        dates.extend(str(d) for d in recent.get("filingDate", []) if str(d).strip())
    for arch in sub_json.get("filings", {}).get("files", []):
        f_from = str(arch.get("filingFrom", "")).strip()
        if f_from:
            dates.append(f_from)
    return min(dates) if dates else ""


def classify_heldout_entrants(
    pit_snapshots: pd.DataFrame,
    dev_entity_table: dict[str, EntityRecord],
    heldout_start: str,
    heldout_end: str,
    active_sectors: list[str],
    wiki_gics_map: dict[str, dict[str, str]],
    sec_cik_map: dict[str, dict[str, str]],
    sec_submissions_fetcher: Callable[[str], dict[str, Any]] | None = None,
    entrants_log_path: Path | None = None,
    configs_dir: Path = CONFIGS_DIR,
) -> tuple[dict[str, EntityRecord], pd.DataFrame]:
    """Classify every 2022-2026 S&P 500 entrant not in ``dev_entity_table`` (metadata only).

    Also detects recycled historical tickers re-entering in 2022-2026 under a NEW SEC CIK
    (e.g., Constellation Energy ``CEG``: old CIK 0001004440 acquired 2012 vs. spin-off CIK
    0001868275 added Feb 2022). Uses the exact same PIT GICS -> SEC SIC fallback hierarchy
    as Module 1, never inspecting any prices or returns.
    """
    cfg = load_yaml("universe.yaml", configs_dir=configs_dir)
    multi_splits = set(cfg.get("pit_sector_rules", {}).get("multi_entity_splits", {}).keys())

    ho_snaps = pit_snapshots[
        (pit_snapshots["date"] >= pd.Timestamp(heldout_start))
        & (pit_snapshots["date"] <= pd.Timestamp(heldout_end))
    ].sort_values("date")

    first_seen: dict[str, str] = {}
    last_seen: dict[str, str] = {}
    for _, row in ho_snaps.iterrows():
        dt_iso = pd.Timestamp(row["date"]).date().isoformat()
        for raw_tk in str(row["tickers"]).split(","):
            tk = normalize_ticker(raw_tk)
            if not tk or tk in multi_splits:
                continue
            if tk not in first_seen:
                first_seen[tk] = dt_iso
            last_seen[tk] = dt_iso

    merged_table = dict(dev_entity_table)
    log_rows: list[dict[str, Any]] = []

    for tk in sorted(first_seen.keys()):
        existing = dev_entity_table.get(tk)
        entrant_type = "new_heldout_entrant"
        if existing is not None:
            # Check for recycled historical ticker re-entering under a new active CIK (e.g. CEG)
            sec_meta = sec_cik_map.get(tk)
            old_cik = str(existing.cik).split(".")[0].zfill(10) if existing.cik else ""
            new_cik = str(sec_meta["cik"]).zfill(10) if sec_meta else ""
            is_dead_old = (
                existing.is_recycled
                or (not existing.price_query_ticker)
                or (bool(existing.removal_date) and existing.removal_date < heldout_start)
            )
            if is_dead_old and new_cik and new_cik != old_cik:
                entrant_type = "recycled_ticker_new_cik"
            else:
                continue

        # 1) Primary classification: Wikipedia GICS table
        w_info = wiki_gics_map.get(tk)
        sec_info = sec_cik_map.get(tk, {})
        cik10 = str(sec_info.get("cik", "")).zfill(10) if sec_info.get("cik") else ""
        comp_name = (
            w_info["company_name"]
            if w_info and w_info.get("company_name")
            else str(sec_info.get("company_name", tk))
        )

        sector_assigned: str | None = None
        cls_source = "unclassified"
        gics_sec_raw = ""
        gics_sub_raw = ""
        sic_val: int | None = None
        earliest_filing = ""

        if w_info is not None:
            gics_sec_raw = w_info.get("gics_sector", "")
            gics_sub_raw = w_info.get("gics_sub_industry", "")
            sector_assigned = _map_gics_to_project_sector(gics_sec_raw, gics_sub_raw)
            cls_source = "wikipedia_gics"

        # Fetch SEC submissions metadata if needed for SIC fallback OR earliest_edgar_filing
        need_sub = (w_info is None or sector_assigned in active_sectors) and (
            bool(cik10) and sec_submissions_fetcher is not None
        )
        if need_sub and sec_submissions_fetcher is not None:
            try:
                sub_json = sec_submissions_fetcher(cik10)
                earliest_filing = _extract_earliest_edgar_filing(sub_json)
                if not comp_name or comp_name == tk:
                    comp_name = str(sub_json.get("name", comp_name))
                raw_sic = str(sub_json.get("sic", "")).strip()
                if raw_sic.isdigit():
                    sic_val = int(raw_sic)
                if w_info is None and sic_val is not None:
                    sector_assigned = classify_sic_to_sector(
                        sic_val, company_name=comp_name, configs_dir=configs_dir
                    )
                    cls_source = "sec_sic_fallback"
            except Exception:  # noqa: BLE001
                pass

        in_active = bool(sector_assigned in active_sectors)
        if in_active and sector_assigned is not None:
            merged_table[tk] = EntityRecord(
                entity_id=tk,
                ticker=tk,
                cik=cik10,
                company_name=comp_name,
                sector=sector_assigned,
                price_query_ticker=tk,
                is_recycled=False,
                earliest_edgar_filing=earliest_filing,
                first_dev_snap=first_seen[tk],
                last_dev_snap=last_seen[tk],
                removal_date="",
            )

        log_rows.append(
            {
                "ticker": tk,
                "entrant_type": entrant_type,
                "cik": cik10,
                "company_name": comp_name,
                "classification_source": cls_source,
                "gics_sector": gics_sec_raw,
                "gics_sub_industry": gics_sub_raw,
                "sic_code": "" if sic_val is None else str(sic_val),
                "assigned_sector": sector_assigned or "",
                "included_in_active_3_sectors": in_active,
                "earliest_edgar_filing": earliest_filing,
                "first_heldout_snap": first_seen[tk],
                "last_heldout_snap": last_seen[tk],
            }
        )

    entrants_df = pd.DataFrame(
        log_rows,
        columns=[
            "ticker",
            "entrant_type",
            "cik",
            "company_name",
            "classification_source",
            "gics_sector",
            "gics_sub_industry",
            "sic_code",
            "assigned_sector",
            "included_in_active_3_sectors",
            "earliest_edgar_filing",
            "first_heldout_snap",
            "last_heldout_snap",
        ],
    )
    if entrants_log_path is not None:
        entrants_log_path.parent.mkdir(parents=True, exist_ok=True)
        entrants_df.to_csv(entrants_log_path, index=False)

    return merged_table, entrants_df


# ---------------------------------------------------------------------------
# Held-out price download, DSR helper, and M2 model loader
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_model_checkpoint_hash(
    ckpt_path: Path,
    manifest_path: Path = REPO_ROOT / "data" / "NLP_MANIFEST.sha256",
) -> str:
    """Verify ``ckpt_path`` matches its frozen SHA-256 entry in ``NLP_MANIFEST.sha256``."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Frozen model checkpoint not found: {ckpt_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Required NLP manifest not found: {manifest_path}")

    expected_sha: str | None = None
    for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        if Path(parts[1]).name == ckpt_path.name:
            expected_sha = parts[0]
            break

    if expected_sha is None:
        raise ValueError(
            f"Checkpoint '{ckpt_path.name}' is not listed in {manifest_path}. "
            "Freeze its SHA-256 in data/NLP_MANIFEST.sha256 before loading."
        )

    actual_sha = _sha256_file(ckpt_path)
    if actual_sha != expected_sha:
        raise ValueError(
            f"SHA-256 mismatch for {ckpt_path.name}: "
            f"expected {expected_sha[:12]}, got {actual_sha[:12]}"
        )
    return actual_sha


def _compute_expected_missing_tickers(
    audit_df: pd.DataFrame,
    entrants_df: pd.DataFrame,
) -> set[str]:
    """Build expected-missing ticker set, excluding live recycled-ticker re-entrants (e.g. CEG)."""
    dev_missing_tks = {
        normalize_ticker(t)
        for t in audit_df.loc[audit_df["status"] == "missing_entirely", "ticker"]
        if normalize_ticker(t)
    }
    recycled_reentrants: set[str] = set()
    if not entrants_df.empty and {"entrant_type", "ticker"}.issubset(entrants_df.columns):
        recycled_reentrants = {
            normalize_ticker(t)
            for t in entrants_df.loc[
                entrants_df["entrant_type"] == "recycled_ticker_new_cik", "ticker"
            ]
            if normalize_ticker(t)
        }
    return (dev_missing_tks - recycled_reentrants) | set(KNOWN_2023_BANK_FAILURES)


def _select_heldout_query_tickers(
    entity_table: dict[str, EntityRecord],
    pit_snapshots: pd.DataFrame,
    active_sectors: list[str],
    heldout_start: str,
    heldout_end: str,
) -> list[str]:
    """Return sorted Yahoo query tickers strictly for active-sector members present in held-out.

    Excludes entities removed from the S&P 500 prior to the first held-out formation-end
    snapshot (``heldout_start - 1 day``), preventing wasted Yahoo retries on dead dev-only tickers.
    """
    first_form_end = pd.Timestamp(heldout_start) - pd.Timedelta(days=1)
    snaps = pit_snapshots.sort_values("date")
    pre_snaps = snaps[snaps["date"] <= first_form_end]
    start_bound = pre_snaps["date"].iloc[-1] if not pre_snaps.empty else first_form_end
    ho_snaps = snaps[(snaps["date"] >= start_bound) & (snaps["date"] <= pd.Timestamp(heldout_end))]

    ho_member_tickers: set[str] = set()
    for raw_list in ho_snaps["tickers"]:
        for raw_tk in str(raw_list).split(","):
            tk = normalize_ticker(raw_tk)
            if tk:
                ho_member_tickers.add(tk)

    query_tickers: set[str] = set()
    for rec in entity_table.values():
        if rec.sector not in active_sectors or rec.is_recycled:
            continue
        if normalize_ticker(rec.ticker) not in ho_member_tickers:
            continue
        if rec.price_query_ticker:
            query_tickers.add(rec.price_query_ticker)
    return sorted(query_tickers)


def _download_heldout_prices_and_calendar(
    tickers: list[str],
    start_date: str,
    end_date: str,
    expected_missing_tickers: set[str] | None = None,
    download_log_path: Path | None = None,
    max_retries: int = 3,
    backoff_base: float = 1.0,
    second_pass_pause_seconds: float = 60.0,
    max_unexpected_empty_frac: float = 0.25,
    yf_downloader: Callable[[str, str, str], pd.DataFrame] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[pd.DatetimeIndex, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Download SPY calendar & Yahoo OHLCV with retries (incl. empty) and 60s second pass."""
    end_plus = (pd.Timestamp(end_date) + pd.Timedelta(days=5)).date().isoformat()
    exp_missing = (
        set(expected_missing_tickers)
        if expected_missing_tickers is not None
        else set(KNOWN_2023_BANK_FAILURES)
    )

    def _default_dl(sym: str, st: str, en: str) -> pd.DataFrame:
        res = yf.download(sym, start=st, end=en, auto_adjust=True, progress=False)
        return res if isinstance(res, pd.DataFrame) else pd.DataFrame()

    dl = yf_downloader if yf_downloader is not None else _default_dl

    def _fetch_with_retries(sym: str) -> tuple[pd.DataFrame | None, int, str]:
        last_err = ""
        for attempt in range(1, max_retries + 1):
            try:
                df = dl(sym, start_date, end_plus)
                if df is not None and not df.empty:
                    return df, attempt, ""
                last_err = ""
            except Exception as exc:  # noqa: BLE001
                last_err = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                sleep_fn(backoff_base * (2.0 ** (attempt - 1)))
        if last_err:
            return None, max_retries, last_err
        return pd.DataFrame(), max_retries, ""

    spy_raw, _spy_att, spy_err = _fetch_with_retries("SPY")
    if spy_raw is None or spy_raw.empty:
        raise RuntimeError(
            f"Failed to download SPY calendar after {max_retries} attempts: {spy_err or 'empty'}"
        )
    spy_cal = pd.DatetimeIndex(spy_raw.index).tz_localize(None).normalize()
    spy_cal = spy_cal[(spy_cal >= pd.Timestamp(start_date)) & (spy_cal <= pd.Timestamp(end_date))]

    open_cols: dict[str, pd.Series] = {}
    close_cols: dict[str, pd.Series] = {}

    def _classify_and_store(tk: str, df: pd.DataFrame | None) -> tuple[str, int]:
        if df is None:
            return "error", 0
        if df.empty:
            return "empty", 0
        frame = df.copy()
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = frame.columns.get_level_values(0)
        frame.index = pd.DatetimeIndex(frame.index).tz_localize(None).normalize()
        o_s = pd.to_numeric(frame["Open"], errors="coerce").where(lambda s: s > 0.0)
        c_s = pd.to_numeric(frame["Close"], errors="coerce").where(lambda s: s > 0.0)
        n_obs = int(c_s.notna().sum())
        if n_obs >= 20:
            open_cols[tk] = o_s
            close_cols[tk] = c_s
            return "ok", n_obs
        return "lt_20_obs", n_obs

    rows_by_tk: dict[str, dict[str, Any]] = {}
    expected_present_count = 0

    for tk in sorted(set(tickers)):
        is_exp_missing = tk in exp_missing
        if not is_exp_missing:
            expected_present_count += 1
        df, n_att, err_msg = _fetch_with_retries(tk)
        status, n_obs = _classify_and_store(tk, df)
        rows_by_tk[tk] = {
            "ticker": tk,
            "expected_missing": is_exp_missing,
            "status": status,
            "n_valid_close_obs": n_obs,
            "attempts": n_att,
            "error_message": err_msg,
        }

    # Second pass after 60s pause for any unexpected tickers still returning empty
    retry_empty_tks = [
        tk
        for tk, row in rows_by_tk.items()
        if row["status"] == "empty" and not row["expected_missing"]
    ]
    if retry_empty_tks:
        sleep_fn(second_pass_pause_seconds)
        for tk in retry_empty_tks:
            df2, n_att2, err_msg2 = _fetch_with_retries(tk)
            status2, n_obs2 = _classify_and_store(tk, df2)
            rows_by_tk[tk]["status"] = status2
            rows_by_tk[tk]["n_valid_close_obs"] = n_obs2
            rows_by_tk[tk]["attempts"] = int(rows_by_tk[tk]["attempts"]) + n_att2
            rows_by_tk[tk]["error_message"] = err_msg2

    log_rows = [rows_by_tk[tk] for tk in sorted(rows_by_tk.keys())]
    unexpected_errors = [
        f"{r['ticker']} ({r['error_message']})"
        for r in log_rows
        if r["status"] == "error" and not r["expected_missing"]
    ]
    unexpected_empties = [
        str(r["ticker"]) for r in log_rows if r["status"] == "empty" and not r["expected_missing"]
    ]

    log_df = pd.DataFrame(
        log_rows,
        columns=[
            "ticker",
            "expected_missing",
            "status",
            "n_valid_close_obs",
            "attempts",
            "error_message",
        ],
    )
    if download_log_path is not None:
        download_log_path.parent.mkdir(parents=True, exist_ok=True)
        log_df.to_csv(download_log_path, index=False)

    if unexpected_errors:
        raise RuntimeError(
            f"Technical download errors on {len(unexpected_errors)} expected-present ticker(s): "
            f"{', '.join(unexpected_errors[:10])}. Retry cleanly via --resume-after-crash."
        )
    if (
        expected_present_count >= 10
        and (len(unexpected_empties) / expected_present_count) > max_unexpected_empty_frac
    ):
        raise RuntimeError(
            f"Anomalous empty Yahoo responses on {len(unexpected_empties)}/{expected_present_count}"
            " expected-present tickers (possible global rate limit). "
            "Retry cleanly via --resume-after-crash."
        )

    raw_open = pd.DataFrame(open_cols)
    raw_close = pd.DataFrame(close_cols)
    open_al, close_al, is_ff = align_and_forward_fill(
        open_df=raw_open, close_df=raw_close, calendar=spy_cal, max_ffill_days=5
    )
    return spy_cal, open_al, close_al, is_ff, log_df


def _fetch_heldout_filing_texts_with_retries(
    raw_idx_df: pd.DataFrame,
    session: RateLimitedSECSession | None,
    failed_log_path: Path | None = None,
    max_retries: int = 3,
    backoff_base: float = 1.0,
    max_fail_rate: float = 0.01,
    text_fetcher: Callable[[dict[str, Any]], tuple[str, str, list[str]]] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Fetch 8-K body + Ex 99.1 with retries; log failures and raise if >1% fail."""

    def _default_fetch(rec: dict[str, Any]) -> tuple[str, str, list[str]]:
        assert session is not None
        return fetch_filing_texts(rec, session=session, include_exhibit_99_1=True)

    fetcher = text_fetcher if text_fetcher is not None else _default_fetch
    enriched: list[dict[str, Any]] = []
    failed_rows: list[dict[str, Any]] = []

    records = raw_idx_df.to_dict(orient="records") if not raw_idx_df.empty else []
    for rec in records:
        last_err = ""
        ok = False
        for attempt in range(1, max_retries + 1):
            try:
                b_txt, ex_txt, ex_names = fetcher(rec)
                out_r = dict(rec)
                out_r["body_text"] = b_txt
                out_r["ex99_1_text"] = ex_txt
                out_r["ex99_1_docs"] = "|".join(ex_names)
                enriched.append(out_r)
                ok = True
                break
            except Exception as exc:  # noqa: BLE001
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < max_retries:
                    sleep_fn(backoff_base * (2.0 ** (attempt - 1)))
        if not ok:
            failed_rows.append(
                {
                    "cik": str(rec.get("cik", "")),
                    "ticker": str(rec.get("ticker", "")),
                    "accession_number": str(rec.get("accession_number", "")),
                    "filing_date": str(rec.get("filing_date", "")),
                    "attempts": max_retries,
                    "error": last_err,
                }
            )

    failed_df = pd.DataFrame(
        failed_rows,
        columns=["cik", "ticker", "accession_number", "filing_date", "attempts", "error"],
    )
    if failed_log_path is not None:
        failed_log_path.parent.mkdir(parents=True, exist_ok=True)
        failed_df.to_csv(failed_log_path, index=False)

    total_idx = len(records)
    if total_idx > 0 and (len(failed_rows) / total_idx) > max_fail_rate:
        raise RuntimeError(
            f"SEC 8-K text download failure rate exceeded {max_fail_rate:.1%}: "
            f"{len(failed_rows)}/{total_idx} filings failed after {max_retries} attempts. "
            "Inspect docs/heldout/heldout_edgar_failed.csv and retry via --resume-after-crash."
        )
    return enriched, failed_df


def _compute_heldout_dsr_from_frozen_dev_trials(
    excess_returns: np.ndarray,
    n_trials_raw: int,
    n_trials_eff: float,
    trial_daily_sr_var: float,
    ann_factor: int = 252,
) -> dict[str, float]:
    """Evaluate DSR on held-out daily excess returns using frozen dev trial-count benchmark."""
    arr = np.asarray(excess_returns, dtype=float)
    arr = arr[np.isfinite(arr)]
    n_obs = int(len(arr))
    std = float(np.std(arr, ddof=1)) if n_obs > 1 else 0.0
    daily_sr = float(np.mean(arr) / std) if std > 0.0 else 0.0
    ann_sr = daily_sr * math.sqrt(float(ann_factor))
    gamma3 = float(skew(arr, bias=False)) if std > 0.0 else 0.0
    gamma4 = float(kurtosis(arr, fisher=False, bias=False)) if std > 0.0 else 3.0

    sr0_raw = expected_max_sharpe_sr0(trial_daily_sr_var, float(n_trials_raw))
    sr0_eff = expected_max_sharpe_sr0(trial_daily_sr_var, float(n_trials_eff))
    dsr_raw = probabilistic_sharpe_ratio(daily_sr, sr0_raw, n_obs, gamma3, gamma4)
    dsr_eff = probabilistic_sharpe_ratio(daily_sr, sr0_eff, n_obs, gamma3, gamma4)
    return {
        "daily_sharpe": daily_sr,
        "ann_sharpe": ann_sr,
        "skewness": gamma3,
        "pearson_kurtosis": gamma4,
        "sr0_raw_daily": sr0_raw,
        "sr0_eff_daily": sr0_eff,
        "dsr_raw_72": dsr_raw,
        "dsr_effective": dsr_eff,
    }


def _load_frozen_m2_model(
    ckpt_path: Path,
    manifest_path: Path = REPO_ROOT / "data" / "NLP_MANIFEST.sha256",
) -> BertSentimentModel:
    verify_model_checkpoint_hash(ckpt_path=ckpt_path, manifest_path=manifest_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    device = resolve_torch_device()
    tok = AutoTokenizer.from_pretrained(str(ckpt["model_name"]))
    mdl = AutoModelForSequenceClassification.from_pretrained(str(ckpt["model_name"]), num_labels=3)
    mdl.load_state_dict(ckpt["state_dict"])
    mdl.to(device)
    mdl.eval()
    return BertSentimentModel(
        model=mdl,
        tokenizer=tok,
        device=device,
        model_name=str(ckpt["model_name"]),
        max_length=int(ckpt["max_length"]),
        temperature=float(ckpt["temperature"]),
        best_epoch=int(ckpt["best_epoch"]),
        best_val_loss=float(ckpt["best_val_loss"]),
        val_macro_f1=float(ckpt["val_macro_f1"]),
        val_nll_before_ts=0.0,
        val_nll_after_ts=0.0,
        epoch_history=[],
        train_seconds=0.0,
        seed=int(ckpt.get("seed", 42)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-shot frozen held-out runner (2022-2026).")
    parser.add_argument(
        "--resume-after-crash",
        type=str,
        default=None,
        help=(
            "Explicit reason for resuming after an incomplete/crashed prior attempt. "
            "Recorded in docs/heldout/heldout_attempts.json and MUST be disclosed in README.md."
        ),
    )
    args = parser.parse_args()

    # 1) Strict pre-flight freeze tag + HEAD==tag + clean-tree + attempt log guard
    freeze_info = verify_freeze_tag_and_one_shot(
        resume_after_crash_reason=args.resume_after_crash,
    )
    attempts_path = Path(str(freeze_info["attempts_log_path"]))
    attempt_id = int(freeze_info["attempt_id"])
    print(f"Freeze guard & attempt log passed: {freeze_info}")
    if freeze_info["is_resume_after_crash"]:
        print(
            "WARNING: Resuming after prior incomplete attempt. "
            "You MUST disclose this crash/resume reason in README.md."
        )

    try:
        _run_heldout_pipeline(freeze_info)
        _update_attempt_status(attempts_path, attempt_id, status="completed")
    except Exception as exc:
        _update_attempt_status(
            attempts_path,
            attempt_id,
            status="failed",
            error_detail=f"{type(exc).__name__}: {exc}",
        )
        raise


def _run_heldout_pipeline(
    freeze_info: dict[str, Any],
    repo_root: Path = REPO_ROOT,
    n_bootstrap_override: int | None = None,
    n_placebo_reps_override: int | None = None,
) -> None:
    u_cfg = load_yaml("universe.yaml")
    s_cfg = load_yaml("strategy.yaml")
    f_cfg = load_yaml("filings.yaml")

    held_start = str(u_cfg["periods"]["heldout_start"])
    held_end = str(u_cfg["periods"]["heldout_end"])
    form_buffer_start = (pd.Timestamp(held_start) - pd.DateOffset(months=12)).date().isoformat()
    active_sectors = list(u_cfg["sectors"]["active"])

    n_boot = int(n_bootstrap_override) if n_bootstrap_override is not None else 10000
    n_pl_reps = (
        int(n_placebo_reps_override)
        if n_placebo_reps_override is not None
        else int(s_cfg["veto"]["placebo_repetitions"])
    )

    out_docs = repo_root / "docs" / "heldout"
    out_figs = out_docs / "figures"
    out_proc = repo_root / "data" / "processed" / "heldout"
    raw_edgar_ho = repo_root / "data" / "raw" / "edgar_heldout"
    for d in (out_docs, out_figs, out_proc, raw_edgar_ho):
        d.mkdir(parents=True, exist_ok=True)

    # 2) Patch 2026-08-18 -> 2026-11-30 S&P 500 membership gap (fails loudly on error)
    pit_snaps, wiki_html = patch_membership_gap_from_wikipedia(
        raw_hist_csv=repo_root / "data" / "raw" / "fja05680_sp500_historical.csv",
        heldout_end=held_end,
        patch_log_path=out_docs / "membership_gap_patch.md",
    )
    wiki_gics_map = parse_wikipedia_gics_map(wiki_html)

    # 3) Classify 2022-2026 held-out entrants (metadata only, before any prices)
    ed_cfg = f_cfg["edgar"]
    session = RateLimitedSECSession(
        cache_dir=raw_edgar_ho,
        max_requests_per_second=float(ed_cfg["max_requests_per_second"]),
    )
    sec_cik_map = fetch_sec_company_tickers_map(session)

    def _fetch_sec_sub(cik10: str) -> dict[str, Any]:
        return session.fetch_json(
            f"{SEC_SUBMISSIONS_BASE}/CIK{cik10}.json", f"submissions/CIK{cik10}.json"
        )

    dev_entity_table = load_entity_table_from_audit(
        repo_root / "docs" / "p2_2_clean_audit_tickers.csv"
    )
    entity_table, entrants_df = classify_heldout_entrants(
        pit_snapshots=pit_snaps,
        dev_entity_table=dev_entity_table,
        heldout_start=held_start,
        heldout_end=held_end,
        active_sectors=active_sectors,
        wiki_gics_map=wiki_gics_map,
        sec_cik_map=sec_cik_map,
        sec_submissions_fetcher=_fetch_sec_sub,
        entrants_log_path=out_docs / "heldout_entrants.csv",
    )
    active_entrants_n = int(entrants_df["included_in_active_3_sectors"].sum())
    print(
        f"Classified {len(entrants_df)} held-out entrants "
        f"({active_entrants_n} added to active 3 sectors)."
    )

    query_tickers = _select_heldout_query_tickers(
        entity_table=entity_table,
        pit_snapshots=pit_snaps,
        active_sectors=active_sectors,
        heldout_start=held_start,
        heldout_end=held_end,
    )

    # 4) Download held-out prices (2021-01-01 buffer through 2026-11-30) + FRED DTB3 (strict)
    audit_df = pd.read_csv(repo_root / "docs" / "p2_2_clean_audit_tickers.csv", dtype=str).fillna(
        ""
    )
    expected_missing_tks = _compute_expected_missing_tickers(audit_df, entrants_df)
    spy_cal, open_df, close_df, is_ff_df, _dl_log_df = _download_heldout_prices_and_calendar(
        tickers=query_tickers,
        start_date=form_buffer_start,
        end_date=held_end,
        expected_missing_tickers=expected_missing_tks,
        download_log_path=out_docs / "heldout_price_download_log.csv",
    )
    tbill_s, tbill_src = download_dev_tbill(
        calendar=spy_cal,
        start=form_buffer_start,
        end=held_end,
        manual_fred_csv=repo_root / "data" / "raw" / "fred_DTB3_heldout.csv",
        allow_heldout=True,
    )
    allowed_tbill = set(u_cfg["sources"]["risk_free_allowed_freeze_sources"])
    if tbill_src not in allowed_tbill:
        raise RuntimeError(
            f"Held-out requires FRED DTB3 ({sorted(allowed_tbill)}); got '{tbill_src}'."
        )
    max_obs_date = spy_cal.max().date().isoformat()

    open_df.to_parquet(out_proc / "open_prices_heldout.parquet")
    close_df.to_parquet(out_proc / "close_prices_heldout.parquet")
    is_ff_df.to_parquet(out_proc / "is_ffilled_heldout.parquet")
    tbill_s.to_frame().to_parquet(out_proc / "tbill_daily_heldout.parquet")
    pd.DataFrame({"date": spy_cal}).to_parquet(
        out_proc / "spy_calendar_heldout.parquet", index=False
    )

    # 5) Held-out walk-forward windows (10 windows: 2022-01-01 through 2026-11-30 incl. partial W10)
    windows = generate_walkforward_windows(
        start=form_buffer_start,
        end=max_obs_date,
        formation_months=int(u_cfg["walkforward"]["formation_months"]),
        trading_months=int(u_cfg["walkforward"]["trading_months"]),
        step_months=int(u_cfg["walkforward"]["step_months"]),
        allow_heldout=True,
        include_trailing_partial=True,
    )
    windows = [w for w in windows if w.trade_start >= pd.Timestamp(held_start)]

    # Measure held-out per-sector coverage (do NOT alter active_sectors!)
    cov_win_df, cov_sum_df = compute_formation_coverage(
        windows=windows,
        snapshots=pit_snaps,
        entity_table=entity_table,
        close_df=close_df,
        is_ffilled_df=is_ff_df,
        spy_calendar=spy_cal,
        active_sectors=active_sectors,
        max_missing_days=5,
    )
    cov_summary_records = cov_sum_df.to_dict(orient="records")
    cov_win_df.to_csv(out_docs / "heldout_sector_coverage_windows.csv", index=False)
    (out_docs / "heldout_sector_coverage_summary.json").write_text(
        json.dumps(cov_summary_records, indent=2), encoding="utf-8"
    )
    bank_failures_status = {
        tk: ("present_in_prices" if tk in close_df.columns else "missing_entirely")
        for tk in KNOWN_2023_BANK_FAILURES
    }

    # 6) Pair formation on held-out windows using canonical Module 2 function
    per_win_frames = [
        run_window_pair_selection(
            window=w,
            snapshots=pit_snaps,
            entity_table=entity_table,
            close_df=close_df,
            is_ffilled_df=is_ff_df,
            spy_calendar=spy_cal,
            active_sectors=active_sectors,
        )
        for w in windows
    ]
    form_df = pd.concat(per_win_frames, ignore_index=True) if per_win_frames else pd.DataFrame()
    form_df.to_parquet(out_proc / "pairs_formation_heldout.parquet", index=False)
    win_counts_df = summarize_window_counts(form_df, windows=windows, active_sectors=active_sectors)
    win_counts_df.to_csv(out_docs / "heldout_window_counts.csv", index=False)

    # 7) Frozen backtests (bh, by, naive at frozen 1.5/0.5/3.0) + cost & delisting sensitivity
    fixed_set = s_cfg["rq4_rq5_trade_set"]["fixed_grid_setting_from_bh"]
    cfg_frozen = BacktestConfig(
        z_in=float(fixed_set["z_in"]),
        z_out=float(fixed_set["z_out"]),
        z_stop=float(fixed_set["z_stop"]),
        time_stop_mult=float(s_cfg["grid"]["time_stop_half_life_mult"]),
        max_open_pairs=int(s_cfg["sizing"]["max_open_pairs"]),
        slot_weight=float(s_cfg["sizing"]["slot_weight"]),
        cost_bps_per_side=float(s_cfg["execution"]["primary_cost_bps_per_side"]),
        borrow_annual_rate=float(s_cfg["execution"]["borrow_annual_rate"]),
        delisting_scenario="last_price",
        enable_time_stop_reset=True,
        enable_veto_episode_disarm=True,
    )

    res_by_rule: dict[str, Any] = {}
    for rule in ("bh", "by", "naive"):
        res_r = run_walkforward_backtest(
            form_df, windows, rule, open_df, close_df, is_ff_df, tbill_s, spy_cal, cfg_frozen
        )
        res_by_rule[rule] = res_r
        res_r.daily_df.to_parquet(out_proc / f"daily_{rule}_heldout.parquet", index=False)
        res_r.trades_df.to_parquet(out_proc / f"trades_{rule}_heldout.parquet", index=False)

    cost_rows = []
    for bps in s_cfg["execution"]["cost_sensitivity_bps_per_side"]:
        c_cfg = BacktestConfig(**{**cfg_frozen.__dict__, "cost_bps_per_side": float(bps)})
        r_c = run_walkforward_backtest(
            form_df, windows, "bh", open_df, close_df, is_ff_df, tbill_s, spy_cal, c_cfg
        )
        summary_flat = {k: v for k, v in r_c.summary.items() if k != "window_summaries"}
        cost_rows.append({"cost_bps_per_side": float(bps), **summary_flat})
    pd.DataFrame(cost_rows).to_csv(out_docs / "heldout_cost_sensitivity.csv", index=False)

    delist_rows = []
    for scen in s_cfg["execution"]["delisting_scenarios"]:
        d_cfg = BacktestConfig(**{**cfg_frozen.__dict__, "delisting_scenario": str(scen)})
        r_d = run_walkforward_backtest(
            form_df, windows, "bh", open_df, close_df, is_ff_df, tbill_s, spy_cal, d_cfg
        )
        summary_flat = {k: v for k, v in r_d.summary.items() if k != "window_summaries"}
        delist_rows.append({"delisting_scenario": str(scen), **summary_flat})
    pd.DataFrame(delist_rows).to_csv(out_docs / "heldout_delisting_sensitivity.csv", index=False)

    # 8) Held-out RQ1 & RQ2 evaluation (using frozen dev N_raw=72 & N_eff from trial_matrix_audit)
    dev_eval = json.loads((repo_root / "docs" / "module_4_eval_dev.json").read_text("utf-8"))
    t_audit = dev_eval["trial_matrix_audit"]
    n_raw_dsr = int(t_audit["n_trials_raw"])
    n_eff_dsr = float(t_audit["n_trials_effective"])
    sr_var_trials = float(t_audit["trial_daily_sr_variance"])

    rq1_rows: list[dict[str, Any]] = []
    for rule in ("bh", "naive", "by"):
        ddf = res_by_rule[rule].daily_df
        tdf = res_by_rule[rule].trades_df
        exc = ddf["excess_return"].to_numpy(dtype=float)
        m = compute_strategy_metrics(ddf, tdf)
        boot = stationary_block_bootstrap_sharpe(exc, block_len=20.0, n_resamples=n_boot, seed=42)
        dsr_m = _compute_heldout_dsr_from_frozen_dev_trials(
            exc,
            n_trials_raw=n_raw_dsr,
            n_trials_eff=n_eff_dsr,
            trial_daily_sr_var=sr_var_trials,
        )
        v_raw = classify_three_way_outcome(
            ci_low=boot.ci_low,
            ci_high=boot.ci_high,
            dsr=dsr_m["dsr_raw_72"],
            dsr_threshold=0.95,
            require_dsr=True,
        )
        v_eff = classify_three_way_outcome(
            ci_low=boot.ci_low,
            ci_high=boot.ci_high,
            dsr=dsr_m["dsr_effective"],
            dsr_threshold=0.95,
            require_dsr=True,
        )
        rq1_rows.append(
            {
                "dataset_split": "heldout_2022_2026",
                "comparison": f"RQ1_{rule}",
                "rule": rule,
                "n_trades": int(m["n_trades"]),
                "n_stop_outs": int(m["n_stop_outs"]),
                "cagr": m["cagr"],
                "ann_vol": m["ann_vol"],
                "ann_sortino": m["ann_sortino"],
                "max_drawdown": m["max_drawdown"],
                "ann_turnover": m["ann_turnover"],
                "ann_cost_drag": m["ann_cost_drag"],
                "daily_sharpe": dsr_m["daily_sharpe"],
                "point_ann_sharpe": boot.point_estimate,
                "ci_low_95": boot.ci_low,
                "ci_high_95": boot.ci_high,
                "boot_se": boot.std_error,
                "boot_p_two_sided": boot.p_value_two_sided,
                "skewness": dsr_m["skewness"],
                "pearson_kurtosis": dsr_m["pearson_kurtosis"],
                "n_trials_raw": n_raw_dsr,
                "n_trials_effective": n_eff_dsr,
                "sr0_raw_daily": dsr_m["sr0_raw_daily"],
                "sr0_eff_daily": dsr_m["sr0_eff_daily"],
                "dsr_raw_72": dsr_m["dsr_raw_72"],
                "dsr_effective": dsr_m["dsr_effective"],
                "verdict_primary_raw_gate": v_raw,
                "verdict_eff_gate": v_eff,
            }
        )
    pd.DataFrame(rq1_rows).to_csv(out_docs / "heldout_rq1.csv", index=False)

    rq2_rows: list[dict[str, Any]] = []
    for label, r_a, r_b in [
        ("BH - naive", "bh", "naive"),
        ("BY - naive", "by", "naive"),
        ("BH - BY", "bh", "by"),
    ]:
        ex_a = res_by_rule[r_a].daily_df["excess_return"].to_numpy(dtype=float)
        ex_b = res_by_rule[r_b].daily_df["excess_return"].to_numpy(dtype=float)
        pb = paired_block_bootstrap_sharpe_diff(
            ex_a, ex_b, block_len=20.0, n_resamples=n_boot, seed=42
        )
        v2 = classify_three_way_outcome(ci_low=pb.ci_low, ci_high=pb.ci_high, require_dsr=False)
        rq2_rows.append(
            {
                "dataset_split": "heldout_2022_2026",
                "comparison": f"RQ2_{label.replace(' ', '')}",
                "pair_diff": label,
                "point_ann_sharpe_diff": pb.point_estimate,
                "ci_low_95": pb.ci_low,
                "ci_high_95": pb.ci_high,
                "boot_se": pb.std_error,
                "boot_p_two_sided": pb.p_value_two_sided,
                "verdict": v2,
            }
        )
    pd.DataFrame(rq2_rows).to_csv(out_docs / "heldout_rq2.csv", index=False)

    # 9) Held-out SEC 8-K ingestion & scoring with frozen M2 checkpoint
    cik_map = get_naive_cik_active_windows(
        formation_df=form_df,
        windows=windows,
        entity_table=entity_table,
        spy_calendar=spy_cal,
        lookback_trading_days=int(ed_cfg["lookback_trading_days"]),
        event_post_trading_days=int(f_cfg["event_study"]["window_end_day"]),
        end_date=max_obs_date,
        allow_heldout=True,
    )
    idx_parts = []
    for cik10, info in sorted(cik_map.items()):
        idx_df = fetch_company_8k_index(
            cik=cik10,
            ticker="/".join(info["tickers"]),
            sector=str(info["sector"]),
            session=session,
            spy_calendar=spy_cal,
            active_ranges=info["ranges"],
            start_date="2021-12-01",
            end_date=max_obs_date,
            eligible_items=list(ed_cfg["eligible_items"]),
            exclude_amendments_if_original=bool(ed_cfg["exclude_amendments_if_original_exists"]),
            allow_heldout=True,
        )
        if not idx_df.empty:
            idx_parts.append(idx_df)
    raw_idx_df = pd.concat(idx_parts, ignore_index=True) if idx_parts else pd.DataFrame()
    enriched, _edgar_failed_df = _fetch_heldout_filing_texts_with_retries(
        raw_idx_df=raw_idx_df,
        session=session,
        failed_log_path=out_docs / "heldout_edgar_failed.csv",
        max_retries=3,
        max_fail_rate=0.01,
    )
    events_ho = deduplicate_and_merge_same_day_filings(pd.DataFrame(enriched))
    events_ho["event_id"] = [f"HOEV{i + 1:05d}" for i in range(len(events_ho))]

    sent_rows = []
    for ev in events_ho.itertuples(index=False):
        for p_name, txt in (("body", str(ev.body_text)), ("ex99_1", str(ev.ex99_1_text))):
            for s_idx, sent in enumerate(extract_eligible_sentences(txt)):
                sent_rows.append(
                    {
                        "event_id": str(ev.event_id),
                        "cik": str(ev.cik),
                        "ticker": str(ev.ticker),
                        "sector": str(ev.sector),
                        "filing_date": str(ev.filing_date),
                        "usable_open_date": str(ev.usable_open_date),
                        "eligible_items": str(ev.eligible_items),
                        "stratum": "heldout",
                        "source_part": p_name,
                        "sentence_idx": s_idx,
                        "sentence": sent,
                        "sentence_sha256": hashlib.sha256(
                            sent.strip().lower().encode("utf-8")
                        ).hexdigest(),
                    }
                )
    sents_ho = pd.DataFrame(sent_rows)

    m2_frozen = _load_frozen_m2_model(
        repo_root / "data" / "models" / "m2_bert_best.pt",
        manifest_path=repo_root / "data" / "NLP_MANIFEST.sha256",
    )
    events_scored_ho, sents_scored_ho = score_edgar_corpus(
        events_ho, sents_ho, model=m2_frozen, model_id="M2_bert_calibrated_frozen"
    )
    events_scored_ho.to_parquet(out_proc / "edgar_scored_heldout.parquet", index=False)
    sents_scored_ho.to_parquet(out_proc / "edgar_sentence_scores_heldout.parquet", index=False)

    write_edgar_manifest(
        raw_edgar_dir=raw_edgar_ho,
        tracked_files=[
            out_proc / "open_prices_heldout.parquet",
            out_proc / "close_prices_heldout.parquet",
            out_proc / "tbill_daily_heldout.parquet",
            out_proc / "pairs_formation_heldout.parquet",
            out_proc / "edgar_scored_heldout.parquet",
        ],
        manifest_path=repo_root / "data" / "HELDOUT_MANIFEST.sha256",
        dev_cutoff=max_obs_date,
    )

    # 10) Held-out Event Study (both scopes), RQ4 (primary naive + secondary bh), RQ5
    es_obs, es_paths = build_event_study_panel(
        form_df,
        res_by_rule["naive"].trades_df,
        events_scored_ho,
        windows,
        close_df,
        is_ff_df,
        entity_table,
        spy_cal,
        rule="naive",
        z_stop=cfg_frozen.z_stop,
    )
    es_p_all, es_so_all = bootstrap_event_study(
        es_obs, es_paths, scope="all_selected", n_resamples=n_boot, seed=42
    )
    es_p_open, es_so_open = bootstrap_event_study(
        es_obs, es_paths, scope="open_at_filing", n_resamples=n_boot, seed=42
    )
    es_paths_both = pd.concat([es_p_all, es_p_open], ignore_index=True)
    es_so_both = pd.concat([es_so_all, es_so_open], ignore_index=True)
    es_paths_both.to_csv(out_docs / "heldout_event_study_paths.csv", index=False)
    es_so_both.to_csv(out_docs / "heldout_event_study_stopouts.csv", index=False)
    save_event_study_plot(
        es_paths_both,
        out_figs / "heldout_event_study.png",
        title="Held-Out Event Study [-5, +20]: Mean |z| Around Eligible 8-K Filings",
    )

    dev_form = pd.read_parquet(repo_root / "data" / "processed" / "pairs_formation_dev.parquet")
    dev_scored = pd.read_parquet(repo_root / "data" / "processed" / "edgar_scored_dev.parquet")
    dev_cal = pd.DatetimeIndex(
        pd.read_parquet(repo_root / "data" / "processed" / "spy_calendar.parquet")["date"]
    )
    ho_wins = [w.label for w in windows]

    rq4_ho_results: dict[str, Any] = {}
    for key_lbl, rule_name in (
        ("primary_naive_at_1.5_0.5_3.0", "naive"),
        ("secondary_bh_at_1.5_0.5_3.0", "bh"),
    ):
        dev_tr = pd.read_parquet(
            repo_root / "data" / "processed" / "backtest_dev" / f"trades_{rule_name}.parquet"
        )
        f_dev = build_rq4_trade_features(
            dev_tr, dev_form, dev_scored, dev_entity_table, dev_cal, lookback_trading_days=5
        )
        f_ho = build_rq4_trade_features(
            res_by_rule[rule_name].trades_df,
            form_df,
            events_scored_ho,
            entity_table,
            spy_cal,
            lookback_trading_days=5,
        )
        dev_w = sorted(f_dev["window"].unique().tolist())
        f_all = pd.concat([f_dev, f_ho], ignore_index=True)
        rq4_s, _ = run_walkforward_rq4(
            f_all,
            windows_order=dev_w + ho_wins,
            min_train_windows=len(dev_w),
            min_filing_stopouts=30,
            n_bootstrap=n_boot,
            seed=42,
        )
        rq4_s["n_heldout_trades"] = int(len(f_ho))
        rq4_ho_results[key_lbl] = rq4_s
    (out_docs / "heldout_rq4.json").write_text(json.dumps(rq4_ho_results, indent=2), "utf-8")

    frozen_tau = float(s_cfg["veto"]["selected_tau"])
    min_pool = int(s_cfg["veto"]["placebo_min_cell_pool_size"])
    v_idx_ho = FilingVetoIndex.from_dataframes(events_scored_ho, entity_table, spy_cal)
    veto_ho = run_walkforward_backtest(
        form_df,
        windows,
        "naive",
        open_df,
        close_df,
        is_ff_df,
        tbill_s,
        spy_cal,
        cfg_frozen,
        entry_veto_fn=build_filing_veto_fn(v_idx_ho, tau=frozen_tau, lookback_trading_days=5),
    )
    veto_ho.daily_df.to_parquet(out_proc / "daily_veto_naive_heldout.parquet", index=False)
    veto_ho.trades_df.to_parquet(out_proc / "trades_veto_naive_heldout.parquet", index=False)
    veto_ho.vetoed_signals_df.to_parquet(
        out_proc / "vetoed_episodes_naive_heldout.parquet", index=False
    )

    underpowered_ho = int(veto_ho.summary["n_vetoed_episodes"]) < int(
        s_cfg["veto"]["min_vetoed_trades"]
    )
    placebo_ho_sum, placebo_ho_df = run_matched_placebo(
        base_result=res_by_rule["naive"],
        veto_result=veto_ho,
        formation_df=form_df,
        windows=windows,
        rule="naive",
        open_df=open_df,
        close_df=close_df,
        is_ffilled_df=is_ff_df,
        tbill_daily=tbill_s,
        spy_calendar=spy_cal,
        config=cfg_frozen,
        n_reps=n_pl_reps,
        bootstrap_resamples=n_boot,
        bootstrap_block_len=20,
        seed=42,
        underpowered_below_20_gate=underpowered_ho,
        n_workers=1 if n_pl_reps <= 20 else default_placebo_workers(),
        min_cell_pool_size=min_pool,
    )
    (out_docs / "heldout_placebo.json").write_text(json.dumps(placebo_ho_sum, indent=2), "utf-8")
    placebo_ho_df.to_csv(out_docs / "heldout_placebo_reps.csv", index=False)
    if not placebo_ho_df.empty:
        save_placebo_distribution_plot(
            placebo_ho_df,
            placebo_ho_sum,
            out_figs / "heldout_placebo_dist.png",
            title="RQ5 Matched Placebo Distribution (1,000 Repetitions, Held-Out 2022–2026)",
        )

    bh_row = next(r for r in rq1_rows if r["rule"] == "bh")
    rq2_bh = next(r for r in rq2_rows if r["pair_diff"] == "BH - naive")
    master = {
        "run_timestamp_utc": dt.datetime.now(dt.UTC).isoformat(),
        "freeze_info": freeze_info,
        "heldout_window": {
            "start": held_start,
            "target_end": held_end,
            "max_observed_date": max_obs_date,
        },
        "tbill_source": tbill_src,
        "active_sectors_frozen": active_sectors,
        "heldout_entrants_added_to_active_3": active_entrants_n,
        "bank_failures_2023_status": bank_failures_status,
        "heldout_coverage_summary": cov_summary_records,
        "rq1_table": rq1_rows,
        "rq2_table": rq2_rows,
        "rq1_bh": {
            "ann_sharpe": float(bh_row["point_ann_sharpe"]),
            "ci_95": [float(bh_row["ci_low_95"]), float(bh_row["ci_high_95"])],
            "dsr_n_raw_72": float(bh_row["dsr_raw_72"]),
            "dsr_n_eff": float(bh_row["dsr_effective"]),
            "verdict": str(bh_row["verdict_primary_raw_gate"]),
        },
        "rq2_bh_minus_naive": {
            "diff": float(rq2_bh["point_ann_sharpe_diff"]),
            "ci_95": [float(rq2_bh["ci_low_95"]), float(rq2_bh["ci_high_95"])],
            "p_value": float(rq2_bh["boot_p_two_sided"]),
            "verdict": str(rq2_bh["verdict"]),
        },
        "rq4_stopout": rq4_ho_results,
        "rq5_veto_naive": placebo_ho_sum,
        "underpowered_label_if_applicable": (
            UNDERPOWERED_DIAGNOSTIC_LABEL if underpowered_ho else None
        ),
    }
    (out_docs / "heldout_summary.json").write_text(json.dumps(master, indent=2), encoding="utf-8")

    mlruns_db = (repo_root / "mlruns" / "mlflow.db").resolve()
    mlruns_db.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{mlruns_db.as_posix()}")
    mlflow.set_experiment("whenpairs_heldout_frozen")
    with mlflow.start_run(run_name=f"heldout_{freeze_info['freeze_tag']}"):
        mlflow.set_tags(
            {
                "stage": "heldout_frozen",
                "git_tag": freeze_info["freeze_tag"],
                "git_commit": freeze_info["tag_commit"],
            }
        )
        mlflow.log_metrics(
            {
                "rq1_bh_ann_sharpe": master["rq1_bh"]["ann_sharpe"],
                "rq1_bh_dsr_raw": master["rq1_bh"]["dsr_n_raw_72"],
                "rq2_bh_minus_naive": master["rq2_bh_minus_naive"]["diff"],
            }
        )
    print("Single held-out run completed cleanly.")


if __name__ == "__main__":
    main()
