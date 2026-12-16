"""Point-in-time S&P 500 sector universe reconstruction, CIK splits, and survivorship audit."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from whenpairs.config import CONFIGS_DIR, enforce_dev_cutoff, load_yaml
from whenpairs.data.calendar import WalkForwardWindow

TARGET_GICS_SECTORS = {"Utilities", "Energy", "Consumer Staples"}
TARGET_BANK_SUBS = {"Diversified Banks", "Regional Banks"}


@dataclass(frozen=True)
class EntityRecord:
    """Canonical security-master record tied to SEC CIK and membership window."""

    entity_id: str
    ticker: str
    cik: str
    company_name: str
    sector: str
    price_query_ticker: str
    is_recycled: bool
    earliest_edgar_filing: str
    first_dev_snap: str
    last_dev_snap: str
    removal_date: str


def normalize_ticker(raw: Any) -> str:
    """Normalize ticker string to uppercase Yahoo/NYSE dash convention (e.g. BF.B -> BF-B)."""
    s = str(raw).strip().upper()
    if s in {"", "NAN", "NONE"}:
        return ""
    return s.replace(".", "-")


def load_active_sectors(configs_dir: Path = CONFIGS_DIR) -> list[str]:
    """Read active sector list dynamically from configs/universe.yaml."""
    cfg = load_yaml("universe.yaml", configs_dir=configs_dir)
    sectors_cfg = cfg["sectors"]
    active = sectors_cfg.get("active") or sectors_cfg.get("primary")
    if not isinstance(active, list) or not active:
        raise ValueError("configs/universe.yaml must define a non-empty sectors.active list.")
    return [str(s) for s in active]


def get_pinned_pit_url(configs_dir: Path = CONFIGS_DIR) -> tuple[str, str]:
    """Return (pinned_raw_github_url, commit_sha) for the fja05680 S&P 500 membership file."""
    cfg = load_yaml("universe.yaml", configs_dir=configs_dir)
    pit_cfg = cfg["sources"]["pit_membership"]
    repo = str(pit_cfg["repo"])
    sha = str(pit_cfg["commit_sha"])
    fname = str(pit_cfg["filename"]).replace(" ", "%20").replace("&", "%26")
    return f"https://raw.githubusercontent.com/{repo}/{sha}/{fname}", sha


def load_pit_snapshots(
    path: Path,
    end_date: date | str | None = None,
    allow_heldout: bool = False,
    configs_dir: Path = CONFIGS_DIR,
) -> pd.DataFrame:
    """Load point-in-time S&P 500 membership snapshots with strict cut-off enforcement."""
    if end_date is not None:
        max_dt = enforce_dev_cutoff(end_date, allow_heldout=allow_heldout, configs_dir=configs_dir)
    else:
        cfg = load_yaml("universe.yaml", configs_dir=configs_dir)
        default_end = (
            cfg["periods"]["heldout_end"] if allow_heldout else cfg["periods"]["development_end"]
        )
        max_dt = enforce_dev_cutoff(
            default_end, allow_heldout=allow_heldout, configs_dir=configs_dir
        )

    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    if "date" not in df.columns or "tickers" not in df.columns:
        raise ValueError(f"PIT snapshots file {path} must contain 'date' and 'tickers' columns.")

    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    out = out[out["date"] <= pd.Timestamp(max_dt)].reset_index(drop=True)
    return out


def split_multi_entity_ticker(
    ticker: str,
    as_of_date: date | str | pd.Timestamp,
    configs_dir: Path = CONFIGS_DIR,
) -> str:
    """Split multi-entity tickers (e.g. GAS = Nicor until 2011-12-12, then AGL) by CIK."""
    cfg = load_yaml("universe.yaml", configs_dir=configs_dir)
    splits = cfg.get("pit_sector_rules", {}).get("multi_entity_splits", {})
    norm = normalize_ticker(ticker)
    if norm not in splits:
        return norm

    dt = pd.Timestamp(as_of_date).normalize()
    for entry in splits[norm]:
        st = pd.Timestamp(str(entry["start_date"]))
        en = pd.Timestamp(str(entry["end_date"]))
        if st <= dt <= en:
            return str(entry["entity_id"])
    return norm


def classify_sic_to_sector(
    sic_code: int | None,
    company_name: str = "",
    configs_dir: Path = CONFIGS_DIR,
) -> str | None:
    """Fallback SIC-to-sector classifier used ONLY when no archived GICS record exists."""
    if sic_code is None:
        return None
    cfg = load_yaml("universe.yaml", configs_dir=configs_dir)
    sic_map = cfg["gics_filter"]["historical_removed_sic_mapping"]

    if sic_code in sic_map.get("manual_check_codes", []):
        return "manual_check_4923"
    if sic_code in sic_map["Utilities"]["exact_codes"]:
        return "Utilities"
    if sic_code in sic_map["Energy"]["exact_codes"]:
        return "Energy"

    for lo, hi in sic_map["Financials_Banks"]["code_ranges"]:
        if lo <= sic_code <= hi:
            low = company_name.lower()
            excluded_kws = (
                "state street",
                "bank of new york",
                "bny mellon",
                "northern trust",
                "blackrock",
                "apollo",
                "invesco",
                "t. rowe",
                "franklin resources",
                "goldman sachs",
                "morgan stanley",
                "schwab",
            )
            if any(kw in low for kw in excluded_kws):
                return None
            return "Financials_Banks"

    staples_cfg = sic_map["Consumer_Staples"]
    if sic_code in staples_cfg.get("exact_codes", []):
        return "Consumer_Staples"
    for lo, hi in staples_cfg.get("code_ranges", []):
        if lo <= sic_code <= hi:
            return "Consumer_Staples"
    return None


def get_listed_gics_exceptions(configs_dir: Path = CONFIGS_DIR) -> set[str]:
    """Return every ticker explicitly listed as a GICS exception/override in universe.yaml."""
    cfg = load_yaml("universe.yaml", configs_dir=configs_dir)
    rules = cfg.get("pit_sector_rules", {})
    listed: set[str] = set()
    listed.update(normalize_ticker(t) for t in rules.get("excluded_from_staples_2010_2021", []))
    listed.update(normalize_ticker(t) for t in rules.get("reclassification_entries", {}))
    listed.update(normalize_ticker(t) for t in rules.get("reclassification_cutoffs", {}))
    listed.update(normalize_ticker(t) for t in rules.get("fixed_overrides", {}))
    listed.update(normalize_ticker(t) for t in rules.get("multi_entity_splits", {}))
    return {t for t in listed if t}


def verify_gics_invariance_across_snapshots(
    snapshots_by_ticker: dict[str, list[dict[str, str]]],
    configs_dir: Path = CONFIGS_DIR,
) -> pd.DataFrame:
    """Verify no 4-sector ticker changed GICS sector across archived snapshots without an exception.

    Raises ValueError if any unlisted GICS sector change is found among tickers that ever
    appeared in Utilities, Energy, Financials (Diversified/Regional Banks), or Consumer Staples.
    Returns a DataFrame summarizing all detected GICS sector changes and their exception status.
    """
    listed = get_listed_gics_exceptions(configs_dir=configs_dir)
    rows: list[dict[str, Any]] = []
    unlisted_violations: list[str] = []

    for raw_tk, snaps in sorted(snapshots_by_ticker.items()):
        tk = normalize_ticker(raw_tk)
        if not tk:
            continue
        touched_target = any(
            (s.get("gics_sector", "").strip() in TARGET_GICS_SECTORS)
            or (
                s.get("gics_sector", "").strip() == "Financials"
                and s.get("gics_sub_industry", "").strip() in TARGET_BANK_SUBS
            )
            for s in snaps
        )
        if not touched_target:
            continue

        ordered = sorted(snaps, key=lambda x: str(x.get("year", "")))
        sectors_seq = [s.get("gics_sector", "").strip() for s in ordered if s.get("gics_sector")]
        unique_sectors = list(dict.fromkeys(sectors_seq))
        if len(unique_sectors) > 1:
            is_listed = tk in listed
            rows.append(
                {
                    "ticker": tk,
                    "gics_sequence": " -> ".join(unique_sectors),
                    "years": ",".join(str(s.get("year", "")) for s in ordered),
                    "listed_exception": is_listed,
                }
            )
            if not is_listed:
                unlisted_violations.append(f"{tk} ({' -> '.join(unique_sectors)})")

    if unlisted_violations:
        raise ValueError(
            "Unlisted GICS sector changes detected across archived snapshots: "
            + ", ".join(unlisted_violations)
        )

    return pd.DataFrame(rows, columns=["ticker", "gics_sequence", "years", "listed_exception"])


def resolve_pit_sector(
    ticker: str,
    as_of_date: date | str | pd.Timestamp,
    static_sector: str | None = None,
    sic_code: int | None = None,
    company_name: str = "",
    configs_dir: Path = CONFIGS_DIR,
) -> str | None:
    """Resolve an entity's sector on ``as_of_date`` via static verified sector + listed exceptions.

    Mechanism (verified invariant across archived 2010-2021 Wikipedia GICS snapshots):
    - Multi-entity split entries (e.g. GAS -> Nicor / AGL) resolve by date interval.
    - Fixed overrides (OKE, EQT, QEP -> Energy; WEC -> Utilities) take precedence.
    - Reclassification entries (DG, DLTR, TGT -> Consumer_Staples on or after 2023-03-20,
      effective open after the 2023-03-17 close S&P/MSCI GICS revision; None strictly before).
    - Reclassification cut-offs (CVS -> Consumer_Staples strictly before 2018-09-24, else None).
    - Otherwise returns ``static_sector`` (from archived GICS), falling back to SIC only when
      ``static_sector`` is absent.
    """
    cfg = load_yaml("universe.yaml", configs_dir=configs_dir)
    rules = cfg.get("pit_sector_rules", {})
    norm = normalize_ticker(ticker)
    dt = pd.Timestamp(as_of_date).normalize()

    splits = rules.get("multi_entity_splits", {})
    if norm in splits:
        for entry in splits[norm]:
            if pd.Timestamp(str(entry["start_date"])) <= dt <= pd.Timestamp(str(entry["end_date"])):
                return str(entry["sector"])

    overrides = rules.get("fixed_overrides", {})
    if norm in overrides:
        return str(overrides[norm])

    entries = rules.get("reclassification_entries", {})
    if norm in entries:
        einfo = entries[norm]
        eff_dt = pd.Timestamp(str(einfo["effective_from_date"]))
        return str(einfo["to_sector"]) if dt >= eff_dt else None

    cutoffs = rules.get("reclassification_cutoffs", {})
    if norm in cutoffs:
        cinfo = cutoffs[norm]
        cut_dt = pd.Timestamp(str(cinfo["cutoff_date"]))
        return str(cinfo["from_sector"]) if dt < cut_dt else None

    excluded_staples = set(rules.get("excluded_from_staples_2010_2021", []))
    dev_end = pd.Timestamp(str(cfg["periods"]["development_end"]))

    candidate = static_sector
    if not candidate:
        candidate = classify_sic_to_sector(
            sic_code, company_name=company_name, configs_dir=configs_dir
        )

    if candidate == "Consumer_Staples" and norm in excluded_staples and dt <= dev_end:
        return None
    return candidate


def get_members_as_of(
    snapshots: pd.DataFrame,
    as_of_date: date | str | pd.Timestamp,
    configs_dir: Path = CONFIGS_DIR,
) -> list[str]:
    """Return sorted entity IDs present in the latest PIT snapshot on or before ``as_of_date``."""
    dt = pd.Timestamp(as_of_date).normalize()
    eligible = snapshots[snapshots["date"] <= dt]
    if eligible.empty:
        return []

    raw_tickers = str(eligible.iloc[-1]["tickers"]).split(",")
    entity_ids = {
        split_multi_entity_ticker(tk, dt, configs_dir=configs_dir)
        for tk in raw_tickers
        if normalize_ticker(tk)
    }
    return sorted(entity_ids)


def resolve_price_query_ticker(
    ticker: str,
    is_recycled: bool,
    configs_dir: Path = CONFIGS_DIR,
) -> str:
    """Resolve the verified price ticker for a member, blocking recycled tickers."""
    cfg = load_yaml("universe.yaml", configs_dir=configs_dir)
    renames = cfg.get("pit_sector_rules", {}).get("verified_renames_and_successors", {})
    norm = normalize_ticker(ticker)
    if norm in renames:
        return str(renames[norm]["mapped_ticker"])
    if is_recycled:
        return ""
    return norm


def load_entity_table_from_audit(
    audit_csv_path: Path,
    configs_dir: Path = CONFIGS_DIR,
) -> dict[str, EntityRecord]:
    """Build canonical EntityRecord table incorporating Step A renames, splits, and exclusions."""
    cfg = load_yaml("universe.yaml", configs_dir=configs_dir)
    rules = cfg.get("pit_sector_rules", {})
    splits = rules.get("multi_entity_splits", {})

    df = pd.read_csv(audit_csv_path, dtype={"cik": str, "sic_code": str}).fillna("")
    entities: dict[str, EntityRecord] = {}

    for _, row in df.iterrows():
        tk = normalize_ticker(row["ticker"])
        if not tk:
            continue
        # Multi-entity tickers (e.g. GAS) are expanded below from universe.yaml splits
        if tk in splits:
            continue

        is_rec = str(row["is_recycled_ticker"]).strip().lower() == "true"
        qsym = resolve_price_query_ticker(tk, is_recycled=is_rec, configs_dir=configs_dir)
        entities[tk] = EntityRecord(
            entity_id=tk,
            ticker=tk,
            cik=str(row["cik"]),
            company_name=str(row["company_name"]),
            sector=str(row["sector"]),
            price_query_ticker=qsym,
            is_recycled=is_rec,
            earliest_edgar_filing=str(row["earliest_edgar_filing"]),
            first_dev_snap=str(row["first_dev_snap"]),
            last_dev_snap=str(row["last_dev_snap"]),
            removal_date=str(row["removal_date"]),
        )

    # Add multi-entity split records explicitly by CIK (e.g. GAS__0000072020 & GAS__0001004155)
    for raw_tk, split_entries in splits.items():
        for entry in split_entries:
            eid = str(entry["entity_id"])
            entities[eid] = EntityRecord(
                entity_id=eid,
                ticker=normalize_ticker(raw_tk),
                cik=str(entry["cik"]),
                company_name=str(entry["company_name"]),
                sector=str(entry["sector"]),
                price_query_ticker="",
                is_recycled=False,
                earliest_edgar_filing="1996-01-01",
                first_dev_snap=str(entry["start_date"]),
                last_dev_snap=str(entry["end_date"]),
                removal_date=str(entry["end_date"]),
            )

    return entities


def build_formation_universe(
    as_of_date: date | str | pd.Timestamp,
    snapshots: pd.DataFrame,
    entity_table: dict[str, EntityRecord],
    active_sectors: list[str] | None = None,
    configs_dir: Path = CONFIGS_DIR,
) -> dict[str, list[EntityRecord]]:
    """Return PIT sector membership on ``as_of_date`` for the configured active sectors."""
    sectors = active_sectors if active_sectors is not None else load_active_sectors(configs_dir)
    dt = pd.Timestamp(as_of_date).normalize()
    member_ids = get_members_as_of(snapshots, dt, configs_dir=configs_dir)

    by_sector: dict[str, list[EntityRecord]] = {s: [] for s in sectors}
    for eid in member_ids:
        rec = entity_table.get(eid)
        if rec is None:
            continue
        pit_sec = resolve_pit_sector(
            rec.ticker,
            dt,
            static_sector=rec.sector,
            company_name=rec.company_name,
            configs_dir=configs_dir,
        )
        if pit_sec in by_sector:
            by_sector[pit_sec].append(rec)

    for s in sectors:
        by_sector[s].sort(key=lambda r: r.entity_id)
    return by_sector


def compute_formation_coverage(
    windows: list[WalkForwardWindow],
    snapshots: pd.DataFrame,
    entity_table: dict[str, EntityRecord],
    close_df: pd.DataFrame,
    is_ffilled_df: pd.DataFrame,
    spy_calendar: pd.DatetimeIndex,
    active_sectors: list[str] | None = None,
    max_missing_days: int = 5,
    configs_dir: Path = CONFIGS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-window and sector-summary ticker-level and pair-level coverage.

    Strict look-ahead-free formation eligibility:
    - Membership evaluated strictly at ``form_end``.
    - A "missing day" is any formation day without a real observation, including forward-filled
      days (``is_ffilled == True``) and ``NaN``/non-positive prices.
    - Requires at most ``max_missing_days`` (default 5) missing days strictly inside
      ``[form_start, form_end]``.
    - Excludes ``insufficient_history_ipo`` from missing_entirely ONLY when confirmed IPO/spin-off
      (first observed trading date > form_start + 7d AND earliest EDGAR filing > form_start - 180d).
    - Never peeks into the trading window.
    """
    sectors = active_sectors if active_sectors is not None else load_active_sectors(configs_dir)
    rows: list[dict[str, Any]] = []

    for w in windows:
        w_cal = spy_calendar[(spy_calendar >= w.form_start) & (spy_calendar <= w.form_end)]
        n_cal = len(w_cal)
        univ = build_formation_universe(
            w.form_end,
            snapshots,
            entity_table,
            active_sectors=sectors,
            configs_dir=configs_dir,
        )

        for sector in sectors:
            members = univ[sector]
            n_members = len(members)
            n_found = 0
            n_ipo = 0
            n_missing = 0

            for rec in members:
                qsym = rec.price_query_ticker
                if qsym and qsym in close_df.columns:
                    c_all = close_df[qsym]
                    ff_all = (
                        is_ffilled_df[qsym]
                        if qsym in is_ffilled_df.columns
                        else pd.Series(False, index=close_df.index)
                    )
                    observed = c_all[(~ff_all) & c_all.notna() & (c_all > 0)]
                else:
                    observed = pd.Series(dtype=float, index=pd.DatetimeIndex([]))

                obs_in_w = observed[
                    (observed.index >= w.form_start) & (observed.index <= w.form_end)
                ]
                missing_days = n_cal - len(obs_in_w.index.intersection(w_cal))
                if missing_days <= max_missing_days:
                    n_found += 1
                else:
                    yf_first = observed.index.min() if len(observed) > 0 else None
                    confirmed_ipo = bool(
                        yf_first is not None
                        and yf_first > w.form_start + pd.Timedelta(days=7)
                        and rec.earliest_edgar_filing
                        and pd.Timestamp(rec.earliest_edgar_filing)
                        > w.form_start - pd.Timedelta(days=180)
                    )
                    if confirmed_ipo:
                        n_ipo += 1
                    else:
                        n_missing += 1

            elig_base = n_members - n_ipo
            total_pairs = math.comb(elig_base, 2) if elig_base >= 2 else 0
            valid_pairs = math.comb(n_found, 2) if n_found >= 2 else 0
            missing_pairs = total_pairs - valid_pairs

            rows.append(
                {
                    "window": w.label,
                    "form_start": w.form_start.date().isoformat(),
                    "form_end": w.form_end.date().isoformat(),
                    "sector": sector,
                    "members_on_form_end": n_members,
                    "insufficient_history_ipo": n_ipo,
                    "eligible_base": elig_base,
                    "found_eligible": n_found,
                    "missing_entirely_in_window": n_missing,
                    "ticker_missing_rate_pct": round(100.0 * n_missing / elig_base, 2)
                    if elig_base > 0
                    else 0.0,
                    "total_candidate_pairs": total_pairs,
                    "valid_pairs": valid_pairs,
                    "missing_pairs": missing_pairs,
                    "pair_missing_rate_pct": round(100.0 * missing_pairs / total_pairs, 2)
                    if total_pairs > 0
                    else 0.0,
                }
            )

    window_df = pd.DataFrame(rows)

    summary_rows: list[dict[str, Any]] = []
    for sector in sectors:
        wgrp = window_df[window_df["sector"] == sector]
        mean_tk = round(float(wgrp["ticker_missing_rate_pct"].mean()), 2) if not wgrp.empty else 0.0
        mean_pr = round(float(wgrp["pair_missing_rate_pct"].mean()), 2) if not wgrp.empty else 0.0
        summary_rows.append(
            {
                "sector": sector,
                "windows": int(len(wgrp)),
                "mean_formation_window_ticker_missing_pct": mean_tk,
                "mean_formation_window_pair_missing_pct": mean_pr,
                "total_ipo_ineligible_ticker_windows": int(wgrp["insufficient_history_ipo"].sum())
                if not wgrp.empty
                else 0,
                "exceeds_30pct_drop_rule": bool(mean_tk > 30.0),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    return window_df, summary_df
