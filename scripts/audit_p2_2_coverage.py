"""Clean Phase 0 Audit (P2-2) for Utilities, Energy, Financials (Banks), and Consumer Staples.

Strict held-out discipline:
- Development period ONLY: 2010-01-01 to 2021-12-31 (enforced via enforce_dev_cutoff).
- Consumer Staples: coverage counts ONLY (zero prices or returns analysed).
- No Module 1 engine code; MANIFEST.sha256 is NOT frozen here.

Outputs saved to docs/:
- docs/p2_2_clean_audit_tickers.csv        (all 4-sector tickers with CIK, status, reasons)
- docs/p2_2_clean_audit_windows.csv        (per-sector, per-formation-window ticker & pair coverage)
- docs/p2_2_clean_audit_cik_mappings.csv   (CIK-continuity rename mappings)
- docs/p2_2_clean_audit_pit_crosscheck.csv (25-change PIT cross-check vs archived Wikipedia & EDGAR)
- docs/p2_2_clean_audit_stooq_targets.csv  (final manual Stooq target list)
- docs/p2_2_clean_audit_summary.json       (complete machine-readable summary)
"""

from __future__ import annotations

import json
import math
import random
import re
import time
from io import StringIO
from typing import Any

import pandas as pd
import requests
import yfinance as yf

from whenpairs.config import REPO_ROOT, enforce_dev_cutoff, load_yaml

DEV_START = "2010-01-01"
DEV_END = enforce_dev_cutoff("2021-12-31").isoformat()

# Archived Wikipedia revisions (verified via MediaWiki API)
WIKI_REVISIONS: list[tuple[str, int]] = [
    ("2010", 340576886),  # resolved dynamically if needed; fallback queried via API
    ("2012", 495285546),
    ("2015", 664180368),
    ("2018", 843790751),
    ("2021", 1062834329),
    ("2024", 1265285344),
]

UTILITIES_SICS = {4911, 4924, 4931, 4932, 4939, 4941, 4961, 4971}
ENERGY_SICS = {1311, 1381, 1382, 1389, 2911, 4612, 4613, 4922}
MANUAL_4923_SICS = {4923}
STAPLES_EXACT_SICS = {5331, 5411, 5912}
STAPLES_MANUAL_REVIEW_SICS = {5331, 5912}

CUSTODY_OR_ASSET_MGR_KEYWORDS = (
    "state street",
    "bank of new york",
    "bny mellon",
    "northern trust",
    "blackrock",
    "apollo",
    "invesco",
    "t. rowe",
    "franklin resources",
    "legg mason",
    "janus",
    "affiliated managers",
    "ameriprise",
    "schwab",
    "e*trade",
    "e-trade",
    "td ameritrade",
    "goldman sachs",
    "morgan stanley",
    "raymond james",
)

# Target-side merger / delisting forms ONLY (NO S-4)
TARGET_MERGER_FORMS = {
    "25",
    "25-NSE",
    "15",
    "15-12B",
    "15-12G",
    "15-15D",
    "DEFM14A",
    "DEFM14C",
    "SC TO-T",
    "SC TO-C",
}


def _norm_ticker(raw: Any) -> str:
    s = str(raw).strip().upper()
    if s in {"", "NAN", "NONE"}:
        return ""
    return s.replace(".", "-")


def _norm_name(s: str) -> str:
    s = re.sub(r"[^a-z0-9 ]+", " ", s.lower())
    stop = {"inc", "corp", "corporation", "co", "company", "ltd", "plc", "group", "holdings", "the"}
    toks = [t for t in s.split() if t and t not in stop]
    return " ".join(toks)


def _name_tokens_match(name_a: str, name_b: str) -> bool:
    ta = set(_norm_name(name_a).split())
    tb = set(_norm_name(name_b).split())
    if not ta or not tb:
        return False
    if ta & tb:
        overlap = len(ta & tb) / min(len(ta), len(tb))
        return overlap >= 0.5
    return False


def _parse_items(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    if isinstance(raw, str):
        return [p.strip() for p in raw.split(",") if p.strip()]
    return []


def _classify_gics(sector: str, sub: str) -> str | None:
    s = sector.strip()
    su = sub.strip()
    if s == "Utilities":
        return "Utilities"
    if s == "Energy":
        return "Energy"
    if s == "Consumer Staples":
        return "Consumer_Staples"
    if s == "Financials" and su in {"Diversified Banks", "Regional Banks"}:
        return "Financials_Banks"
    return None


def _classify_sic(sic: int | None, name: str) -> tuple[str | None, bool]:
    """Return (sector_or_manual, manual_review_flag)."""
    if sic is None:
        return None, False
    if sic in MANUAL_4923_SICS:
        return "manual_check_4923", True
    if sic in UTILITIES_SICS:
        return "Utilities", False
    if sic in ENERGY_SICS:
        return "Energy", False
    if 6020 <= sic <= 6036:
        low = name.lower()
        if any(kw in low for kw in CUSTODY_OR_ASSET_MGR_KEYWORDS):
            return None, False
        return "Financials_Banks", False
    if (
        (2000 <= sic <= 2099)
        or (2100 <= sic <= 2199)
        or (2840 <= sic <= 2844)
        or (5140 <= sic <= 5149)
        or (sic in STAPLES_EXACT_SICS)
    ):
        return "Consumer_Staples", sic in STAPLES_MANUAL_REVIEW_SICS
    return None, False


def _fetch_wiki_rev_id(session: requests.Session, ts_iso: str) -> int:
    r = session.get(
        "https://en.wikipedia.org/w/api.php",
        params={
            "action": "query",
            "prop": "revisions",
            "titles": "List of S&P 500 companies",
            "rvstart": ts_iso,
            "rvlimit": 1,
            "rvprop": "ids|timestamp",
            "format": "json",
        },
        timeout=20,
    )
    r.raise_for_status()
    page = next(iter(r.json()["query"]["pages"].values()))
    return int(page["revisions"][0]["revid"])


def _load_wiki_archives(
    session: requests.Session,
) -> tuple[dict[str, list[dict[str, str]]], pd.DataFrame, dict[str, dict[str, str]]]:
    """Load archived Wikipedia constituent snapshots (2010-2024) + 2024 changes table + current."""
    # Resolve 2010 revision dynamically, use verified IDs for 2012..2024
    rev_2010 = _fetch_wiki_rev_id(session, "2010-06-01T00:00:00Z")
    revs = [
        ("2010", rev_2010),
        ("2012", 495285546),
        ("2015", 664180368),
        ("2018", 843790751),
        ("2021", 1062834329),
        ("2024", 1265285344),
    ]

    snapshots_by_ticker: dict[str, list[dict[str, str]]] = {}
    changes_df = pd.DataFrame()

    for yr, oldid in revs:
        r = session.get(
            f"https://en.wikipedia.org/w/index.php?title=List_of_S%26P_500_companies&oldid={oldid}",
            timeout=25,
        )
        r.raise_for_status()
        tbls = pd.read_html(StringIO(r.text))
        t0 = tbls[0]
        cols = {str(c).lower(): c for c in t0.columns}
        sym_col = next(c for k, c in cols.items() if "symbol" in k or "ticker" in k)
        name_col = next(c for k, c in cols.items() if "security" in k or "company" in k)
        sec_col = next((c for k, c in cols.items() if "gics sector" in k), None)
        sub_col = next((c for k, c in cols.items() if "sub" in k and "industry" in k), None)
        cik_col = next((c for k, c in cols.items() if k == "cik"), None)

        for _, row in t0.iterrows():
            sym = _norm_ticker(row[sym_col])
            if not sym:
                continue
            cik_raw = str(row[cik_col]).strip() if cik_col is not None else ""
            cik10 = cik_raw.split(".")[0].zfill(10) if cik_raw.split(".")[0].isdigit() else ""
            snapshots_by_ticker.setdefault(sym, []).append(
                {
                    "year": yr,
                    "name": str(row[name_col]).strip(),
                    "gics_sector": str(row[sec_col]).strip() if sec_col is not None else "",
                    "gics_sub_industry": str(row[sub_col]).strip() if sub_col is not None else "",
                    "cik": cik10,
                }
            )

        if yr == "2024" and len(tbls) > 1:
            t1 = tbls[1].copy()
            if isinstance(t1.columns, pd.MultiIndex):
                t1.columns = [
                    "_".join([str(x).strip() for x in col if str(x) != "nan"]) for col in t1.columns
                ]
            # Standardize columns: date, added/removed ticker & security, reason
            rename_map = {}
            for c in t1.columns:
                cl = c.lower()
                if "date" in cl:
                    rename_map[c] = "date"
                elif "added" in cl and "ticker" in cl:
                    rename_map[c] = "added_ticker"
                elif "added" in cl and "security" in cl:
                    rename_map[c] = "added_security"
                elif "removed" in cl and "ticker" in cl:
                    rename_map[c] = "removed_ticker"
                elif "removed" in cl and "security" in cl:
                    rename_map[c] = "removed_security"
                elif "reason" in cl:
                    rename_map[c] = "reason"
            t1 = t1.rename(columns=rename_map)
            t1["date"] = pd.to_datetime(t1["date"], errors="coerce")
            for col in ("added_ticker", "removed_ticker"):
                if col in t1.columns:
                    t1[col] = t1[col].map(_norm_ticker)
            changes_df = t1.dropna(subset=["date"]).copy()

    # Also fetch live Wikipedia current table for latest CIK/GICS (2026)
    rc = session.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", timeout=20)
    rc.raise_for_status()
    curr_tbl = pd.read_html(StringIO(rc.text))[0]
    curr_map: dict[str, dict[str, str]] = {}
    for _, row in curr_tbl.iterrows():
        sym = _norm_ticker(row["Symbol"])
        if not sym:
            continue
        cik_raw = str(row.get("CIK", "")).strip().split(".")[0]
        curr_map[sym] = {
            "name": str(row["Security"]).strip(),
            "gics_sector": str(row["GICS Sector"]).strip(),
            "gics_sub_industry": str(row["GICS Sub-Industry"]).strip(),
            "cik": cik_raw.zfill(10) if cik_raw.isdigit() else "",
        }
    return snapshots_by_ticker, changes_df, curr_map


def _load_pit_snapshots(
    session: requests.Session,
) -> tuple[pd.DataFrame, dict[str, dict[str, str]]]:
    """Load fja05680 PIT snapshots (strictly filtered <= DEV_END) and ticker span metadata."""
    url = (
        "https://raw.githubusercontent.com/fja05680/sp500/master/"
        "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv"
    )
    r = session.get(url, timeout=25)
    r.raise_for_status()
    df = pd.read_csv(StringIO(r.text))
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date")
    dev_df = df[(df["date"] >= DEV_START) & (df["date"] <= DEV_END)].copy()

    se_map: dict[str, list[tuple[str, str]]] = {}
    sr = session.get(
        "https://raw.githubusercontent.com/fja05680/sp500/master/sp500_ticker_start_end.csv",
        timeout=20,
    )
    if sr.ok:
        sdf = pd.read_csv(StringIO(sr.text))
        for _, row in sdf.iterrows():
            sym = _norm_ticker(row["ticker"])
            st = str(row["start_date"]).strip() if pd.notna(row["start_date"]) else ""
            en = str(row["end_date"]).strip() if pd.notna(row["end_date"]) else ""
            if sym:
                se_map.setdefault(sym, []).append((st, en))

    first_seen: dict[str, pd.Timestamp] = {}
    last_seen: dict[str, pd.Timestamp] = {}
    last_dev_snap = dev_df["date"].max()

    for _, row in dev_df.iterrows():
        dt = row["date"]
        for raw_tk in str(row["tickers"]).split(","):
            sym = _norm_ticker(raw_tk)
            if not sym:
                continue
            if sym not in first_seen:
                first_seen[sym] = dt
            last_seen[sym] = dt

    spans: dict[str, dict[str, str]] = {}
    for sym in sorted(first_seen.keys()):
        ls = last_seen[sym]
        removed_in_dev = ls < last_dev_snap
        rem_date = ls.date().isoformat() if removed_in_dev else ""
        if removed_in_dev and sym in se_map:
            for _st, en in se_map[sym]:
                if en and DEV_START <= en <= DEV_END:
                    rem_date = en
                    break
        spans[sym] = {
            "first_dev_snap": first_seen[sym].date().isoformat(),
            "last_dev_snap": ls.date().isoformat(),
            "removed_in_dev": "yes" if removed_in_dev else "no",
            "removal_date": rem_date,
        }
    return dev_df, spans


class SecClient:
    """Rate-limited SEC EDGAR client with in-memory submission caching."""

    def __init__(self, session: requests.Session) -> None:
        self.session = session
        self.sub_cache: dict[str, dict[str, Any] | None] = {}
        self.archive_cache: dict[str, dict[str, Any] | None] = {}
        self.active_ticker_to_cik: dict[str, tuple[str, str]] = {}
        self._load_active_tickers()

    def _load_active_tickers(self) -> None:
        r = self.session.get("https://www.sec.gov/files/company_tickers.json", timeout=20)
        r.raise_for_status()
        for item in r.json().values():
            tk = _norm_ticker(item["ticker"])
            if tk:
                self.active_ticker_to_cik[tk] = (str(item["cik_str"]).zfill(10), str(item["title"]))

    def get_submission(self, cik10: str) -> dict[str, Any] | None:
        if not cik10:
            return None
        if cik10 in self.sub_cache:
            return self.sub_cache[cik10]
        try:
            time.sleep(0.13)
            r = self.session.get(f"https://data.sec.gov/submissions/CIK{cik10}.json", timeout=20)
            if r.ok:
                data = r.json()
                self.sub_cache[cik10] = data
                return data
        except Exception:
            pass
        self.sub_cache[cik10] = None
        return None

    def get_archive_file(self, fname: str) -> dict[str, Any] | None:
        if fname in self.archive_cache:
            return self.archive_cache[fname]
        try:
            time.sleep(0.13)
            r = self.session.get(f"https://data.sec.gov/submissions/{fname}", timeout=20)
            if r.ok:
                data = r.json()
                self.archive_cache[fname] = data
                return data
        except Exception:
            pass
        self.archive_cache[fname] = None
        return None

    def get_all_filing_buckets(
        self, cik10: str, min_date: str = "2008-01-01", max_date: str = "2023-06-01"
    ) -> list[dict[str, Any]]:
        sub = self.get_submission(cik10)
        if not sub:
            return []
        buckets: list[dict[str, Any]] = [sub.get("filings", {}).get("recent", {})]
        for fmeta in sub.get("filings", {}).get("files", []):
            ff = str(fmeta.get("filingFrom", ""))
            ft = str(fmeta.get("filingTo", ""))
            if ff and ft and ft >= min_date and ff <= max_date:
                ab = self.get_archive_file(str(fmeta["name"]))
                if ab:
                    buckets.append(ab)
        return buckets

    def get_earliest_filing_date(self, cik10: str) -> str:
        """Return earliest filing date recorded in SEC submissions for this CIK."""
        sub = self.get_submission(cik10)
        if not sub:
            return ""
        dates: list[str] = []
        rec_dates = sub.get("filings", {}).get("recent", {}).get("filingDate", [])
        if rec_dates:
            dates.append(min(str(d) for d in rec_dates if d))
        for fmeta in sub.get("filings", {}).get("files", []):
            ff = str(fmeta.get("filingFrom", ""))
            if ff:
                dates.append(ff)
        return min(dates) if dates else ""

    def cik_overlaps_window(self, cik10: str, start_date: str, end_date: str) -> bool:
        """Check whether CIK has SEC filings overlapping [start_date - 180d, end_date + 180d]."""
        sub = self.get_submission(cik10)
        if not sub:
            return False
        w_start = (pd.Timestamp(start_date) - pd.Timedelta(days=180)).date().isoformat()
        w_end = (pd.Timestamp(end_date) + pd.Timedelta(days=180)).date().isoformat()

        rec_dates = [
            str(d) for d in sub.get("filings", {}).get("recent", {}).get("filingDate", []) if d
        ]
        if rec_dates and min(rec_dates) <= w_end and max(rec_dates) >= w_start:
            return True
        for fmeta in sub.get("filings", {}).get("files", []):
            ff = str(fmeta.get("filingFrom", ""))
            ft = str(fmeta.get("filingTo", ""))
            if ff and ft and ff <= w_end and ft >= w_start:
                return True
        return False

    def search_cik_by_name_efts(
        self, company_name: str, start_date: str, end_date: str
    ) -> tuple[str, str, int | None]:
        """Search SEC EFTS for a historical company's 10-K/10-Q/8-K inside its membership window."""
        if not company_name:
            return "", "", None
        clean_q = re.sub(r"[^A-Za-z0-9 &.-]+", " ", company_name).strip()
        w_start = (pd.Timestamp(start_date) - pd.Timedelta(days=365)).date().isoformat()
        w_end = (pd.Timestamp(end_date) + pd.Timedelta(days=180)).date().isoformat()
        try:
            time.sleep(0.14)
            r = self.session.get(
                "https://efts.sec.gov/LATEST/search-index",
                params={
                    "entityName": clean_q,
                    "forms": "10-K,10-Q,8-K",
                    "dateRange": "custom",
                    "startdt": w_start,
                    "enddt": w_end,
                },
                timeout=15,
            )
            if r.ok:
                hits = r.json().get("hits", {}).get("hits", [])
                for h in hits[:5]:
                    src = h.get("_source", {})
                    ciks = src.get("ciks", [])
                    dnames = src.get("display_names", [])
                    if ciks:
                        cik10 = str(ciks[0]).zfill(10)
                        dname = str(dnames[0]) if dnames else ""
                        if _name_tokens_match(company_name, dname):
                            sub = self.get_submission(cik10)
                            sic_str = str(sub.get("sic", "")).strip() if sub else ""
                            sic_int = int(sic_str) if sic_str.isdigit() else None
                            cname = str(sub.get("name", dname)) if sub else dname
                            return cik10, cname, sic_int
        except Exception:
            pass
        return "", "", None

    def infer_removal_reason(self, cik10: str, removal_date: str) -> tuple[str, str]:
        """Infer removal reason strictly from EDGAR around removal_date (NO S-4).

        Priority:
          1. 8-K item 1.03 -> bankrupt_or_failed
          2. Target-side forms (25, 15, DEFM14A, SC TO-T, 8-K item 3.01) -> acquired_or_merged
          3. Still-active CIK (10-K/10-Q > 180d after removal) -> demotion_or_other
          4. Otherwise -> unknown
        """
        if not cik10 or not removal_date:
            return "unknown", "missing_cik_or_removal_date"

        rem_dt = pd.Timestamp(removal_date)
        win_start = (rem_dt - pd.Timedelta(days=180)).date().isoformat()
        win_end = (rem_dt + pd.Timedelta(days=90)).date().isoformat()
        post_active_cut = (rem_dt + pd.Timedelta(days=180)).date().isoformat()

        buckets = self.get_all_filing_buckets(cik10, min_date=win_start, max_date="2023-06-01")
        if not buckets:
            return "unknown", "no_sec_submissions"

        has_bankruptcy = False
        has_target_merger = False
        has_active_post = False
        ev: list[str] = []

        for bkt in buckets:
            for form, fdate, items in zip(
                bkt.get("form", []),
                bkt.get("filingDate", []),
                bkt.get("items", []),
                strict=False,
            ):
                fstr = str(form).strip()
                dstr = str(fdate).strip()
                if not dstr:
                    continue
                if win_start <= dstr <= win_end:
                    parsed = _parse_items(items)
                    if fstr == "8-K" and "1.03" in parsed:
                        has_bankruptcy = True
                        ev.append(f"8-K(1.03)@{dstr}")
                    if fstr in TARGET_MERGER_FORMS:
                        has_target_merger = True
                        ev.append(f"{fstr}@{dstr}")
                    if fstr == "8-K" and "3.01" in parsed:
                        has_target_merger = True
                        ev.append(f"8-K(3.01)@{dstr}")
                if dstr > post_active_cut and fstr in {"10-K", "10-Q"}:
                    has_active_post = True

        ev_str = "; ".join(ev[:4])
        if has_bankruptcy:
            return "bankrupt_or_failed", ev_str
        if has_target_merger:
            return "acquired_or_merged", ev_str
        if has_active_post:
            return "demotion_or_other", f"10-K/10-Q continued after {post_active_cut}"
        return "unknown", "no_matching_edgar_signal_in_window"


def _build_dev_formation_windows() -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    """Return all 22 12-month formation windows whose 6m trading window ends <= 2021-12-31."""
    windows: list[tuple[str, pd.Timestamp, pd.Timestamp]] = []
    start = pd.Timestamp("2010-01-01")
    idx = 1
    while True:
        form_end = start + pd.DateOffset(months=12) - pd.Timedelta(days=1)
        trade_end = form_end + pd.DateOffset(months=6)
        if trade_end > pd.Timestamp("2021-12-31"):
            break
        label = f"W{idx:02d}_{start.strftime('%Y%m')}_{form_end.strftime('%Y%m')}"
        windows.append((label, start, form_end))
        start = start + pd.DateOffset(months=6)
        idx += 1
    return windows


def _run_pit_crosscheck(
    pit_dev: pd.DataFrame,
    wiki_changes: pd.DataFrame,
    sec: SecClient,
    cik_by_ticker: dict[str, str],
) -> list[dict[str, Any]]:
    """Cross-check 25 PIT membership changes from fja05680 against archived Wikipedia & EDGAR."""
    # Reconstruct add/remove events from consecutive fja05680 snapshots
    events: list[dict[str, str]] = []
    prev_set: set[str] | None = None
    for _, row in pit_dev.iterrows():
        dt = row["date"].date().isoformat()
        curr_set = {_norm_ticker(t) for t in str(row["tickers"]).split(",") if _norm_ticker(t)}
        if prev_set is not None:
            added = sorted(curr_set - prev_set)
            removed = sorted(prev_set - curr_set)
            for tk in removed:
                events.append({"date": dt, "action": "removed", "ticker": tk})
            for tk in added:
                events.append({"date": dt, "action": "added", "ticker": tk})
        prev_set = curr_set

    rng = random.Random(42)
    sample = rng.sample(events, min(25, len(events)))
    sample.sort(key=lambda x: (x["date"], x["ticker"]))

    results: list[dict[str, Any]] = []
    for ev in sample:
        dt = pd.Timestamp(ev["date"])
        tk = ev["ticker"]
        act = ev["action"]
        col = "removed_ticker" if act == "removed" else "added_ticker"
        wiki_matches = wiki_changes[wiki_changes[col] == tk]
        wiki_status = "not_in_wiki_table"
        wiki_date_str = ""
        day_diff = None
        if not wiki_matches.empty:
            diffs = (wiki_matches["date"] - dt).abs()
            best_idx = diffs.idxmin()
            best_dt = wiki_matches.loc[best_idx, "date"]
            day_diff = int((best_dt - dt).days)
            wiki_date_str = best_dt.date().isoformat()
            wiki_status = "agree_within_10d" if abs(day_diff) <= 10 else f"date_diff_{day_diff}d"

        # Optional EDGAR corroboration for removed tickers if we have CIK
        edgar_note = ""
        cik = cik_by_ticker.get(tk, "")
        if act == "removed" and cik:
            r_reason, r_ev = sec.infer_removal_reason(cik, ev["date"])
            edgar_note = f"{r_reason} ({r_ev})" if r_ev else r_reason

        results.append(
            {
                "fja_date": ev["date"],
                "action": act,
                "ticker": tk,
                "wiki_match_date": wiki_date_str,
                "day_diff": day_diff,
                "wiki_agreement": wiki_status,
                "edgar_check": edgar_note,
            }
        )
    return results


def main() -> None:
    filings_cfg = load_yaml("filings.yaml")
    headers = {
        "User-Agent": str(filings_cfg["edgar"]["user_agent"]),
        "Accept-Encoding": "gzip, deflate",
    }
    session = requests.Session()
    session.headers.update(headers)
    sec = SecClient(session)

    print(
        "1/6 Loading archived Wikipedia snapshots (2010-2024), changes table, and fja05680 PIT...",
        flush=True,
    )
    wiki_snaps, wiki_changes, wiki_curr = _load_wiki_archives(session)
    pit_dev, pit_spans = _load_pit_snapshots(session)
    print(
        f"    fja05680 dev tickers: {len(pit_spans)}; wiki changes rows: {len(wiki_changes)}",
        flush=True,
    )

    # Build lookup of historical removed security names from archived Wikipedia changes table
    wiki_removed_names: dict[str, str] = {}
    wiki_added_names: dict[str, str] = {}
    for _, row in wiki_changes.iterrows():
        rt = str(row.get("removed_ticker", ""))
        rn = str(row.get("removed_security", "")).strip()
        if rt and rn and rn.lower() != "nan":
            wiki_removed_names[rt] = rn
        at = str(row.get("added_ticker", ""))
        an = str(row.get("added_security", "")).strip()
        if at and an and an.lower() != "nan":
            wiki_added_names[at] = an

    print(
        "2/6 Resolving identity (CIK), historical GICS/SIC, and sector changers for 4 sectors...",
        flush=True,
    )
    target_records: list[dict[str, Any]] = []
    gics_changers_flagged: list[dict[str, str]] = []
    unresolved_tickers: list[str] = []
    cik_by_ticker_all: dict[str, str] = {}

    # Current S&P 500 CIK -> current ticker map (for CIK-continuity rename mapping!)
    curr_cik_to_ticker: dict[str, str] = {}
    for sym, info in wiki_curr.items():
        if info["cik"]:
            curr_cik_to_ticker[info["cik"]] = sym

    # Pre-filter candidates using archived Wikipedia GICS + current GICS + SIC on removed tickers
    for sym, span in pit_spans.items():
        snaps = wiki_snaps.get(sym, [])
        # Collect distinct GICS sectors observed during 2010-2021 snapshots
        dev_snaps = [s for s in snaps if s["year"] in {"2010", "2012", "2015", "2018", "2021"}]
        dev_gics_sectors = sorted({s["gics_sector"] for s in dev_snaps if s["gics_sector"]})
        dev_gics_subs = sorted(
            {s["gics_sub_industry"] for s in dev_snaps if s["gics_sub_industry"]}
        )

        # True historical company name (never trust live 2026 wiki if removed in dev)
        hist_name = ""
        hist_cik = ""
        if dev_snaps:
            hist_name = dev_snaps[-1]["name"]
            for s in reversed(dev_snaps):
                if s["cik"]:
                    hist_cik = s["cik"]
                    break
        elif sym in wiki_removed_names:
            hist_name = wiki_removed_names[sym]
        elif sym in wiki_added_names:
            hist_name = wiki_added_names[sym]
        elif span["removed_in_dev"] == "no" and sym in wiki_curr:
            hist_name = wiki_curr[sym]["name"]
            hist_cik = wiki_curr[sym]["cik"]

        # Check if ticker was EVER in one of our 4 candidate GICS sectors during 2010-2021
        gics_target: str | None = None
        gics_changer = False
        if len(dev_gics_sectors) > 1:
            gics_changer = True

        # Exact GICS match from 2010-2021 archived snapshots (prefer sub-industry if present)
        for s in reversed(dev_snaps):
            sec_val = s["gics_sector"]
            sub_val = s["gics_sub_industry"]
            if sec_val == "Utilities":
                gics_target = "Utilities"
                break
            if sec_val == "Energy":
                gics_target = "Energy"
                break
            if sec_val == "Consumer Staples":
                gics_target = "Consumer_Staples"
                break
            if sec_val == "Financials" and sub_val in {"Diversified Banks", "Regional Banks"}:
                gics_target = "Financials_Banks"
                break

        # If Financials in 2010/2012 only (no sub-industry column in 2010/2012 wiki), check via SIC!
        needs_sic_check = (
            (gics_target is None and not dev_snaps)
            or (gics_target is None and "Financials" in dev_gics_sectors and not dev_gics_subs)
            or (gics_target is None and span["removed_in_dev"] == "no" and sym in wiki_curr)
        )

        # If active through 2021 and in live wiki_curr (no dev removal), check live GICS too
        if gics_target is None and span["removed_in_dev"] == "no" and sym in wiki_curr:
            gics_target = _classify_gics(
                wiki_curr[sym]["gics_sector"], wiki_curr[sym]["gics_sub_industry"]
            )
            if not hist_cik:
                hist_cik = wiki_curr[sym]["cik"]
            if not hist_name:
                hist_name = wiki_curr[sym]["name"]
            if dev_gics_sectors and wiki_curr[sym]["gics_sector"] not in dev_gics_sectors:
                gics_changer = True

        if gics_target is None and not needs_sic_check:
            continue

        # Verify / resolve SEC CIK strictly inside [first_dev_snap, last_dev_snap]
        verified_cik = ""
        verified_sec_name = ""
        sic_int: int | None = None
        id_method = ""

        # Candidate 1: historical Wikipedia CIK (or live CIK if active through 2021)
        cand_cik = hist_cik
        if not cand_cik and span["removed_in_dev"] == "no" and sym in wiki_curr:
            cand_cik = wiki_curr[sym]["cik"]
        if cand_cik and sec.cik_overlaps_window(
            cand_cik, span["first_dev_snap"], span["last_dev_snap"]
        ):
            sub = sec.get_submission(cand_cik)
            if sub:
                verified_cik = cand_cik
                verified_sec_name = str(sub.get("name", hist_name))
                sic_s = str(sub.get("sic", "")).strip()
                sic_int = int(sic_s) if sic_s.isdigit() else None
                id_method = "wiki_cik_verified"

        # Candidate 2: active SEC ticker map only if name matches & filings overlap window
        if not verified_cik and sym in sec.active_ticker_to_cik:
            acik, atitle = sec.active_ticker_to_cik[sym]
            if (not hist_name or _name_tokens_match(hist_name, atitle)) and sec.cik_overlaps_window(
                acik, span["first_dev_snap"], span["last_dev_snap"]
            ):
                sub = sec.get_submission(acik)
                if sub:
                    verified_cik = acik
                    verified_sec_name = str(sub.get("name", atitle))
                    sic_s = str(sub.get("sic", "")).strip()
                    sic_int = int(sic_s) if sic_s.isdigit() else None
                    id_method = "sec_active_verified"

        # Candidate 3: SEC EFTS company-name search inside membership window
        if not verified_cik and hist_name:
            ecik, ename, esic = sec.search_cik_by_name_efts(
                hist_name, span["first_dev_snap"], span["last_dev_snap"]
            )
            if ecik and sec.cik_overlaps_window(
                ecik, span["first_dev_snap"], span["last_dev_snap"]
            ):
                verified_cik = ecik
                verified_sec_name = ename
                sic_int = esic
                id_method = "sec_efts_name_verified"

        if verified_cik:
            cik_by_ticker_all[sym] = verified_cik

        # Classify via SIC if not already classified by archived GICS
        manual_review_flag = False
        manual_review_note = ""
        final_sector = gics_target
        cls_source = "archived_wiki_gics" if gics_target else ""

        if final_sector is None:
            # Never override a known archived or current GICS record with SIC fallback
            if dev_gics_sectors or sym in wiki_curr:
                continue
            if not verified_cik and not hist_name:
                unresolved_tickers.append(sym)
                continue
            sic_sector, sic_flag = _classify_sic(sic_int, verified_sec_name or hist_name)
            if sic_sector is None:
                if not verified_cik:
                    unresolved_tickers.append(sym)
                continue
            final_sector = sic_sector
            cls_source = "sec_sic_removed"
            if sic_flag:
                manual_review_flag = True
                manual_review_note = f"SIC {sic_int} manual check"

        if gics_changer:
            manual_review_flag = True
            sectors_seen = " -> ".join(dev_gics_sectors)
            if sym in wiki_curr and wiki_curr[sym]["gics_sector"] not in dev_gics_sectors:
                sectors_seen += f" -> {wiki_curr[sym]['gics_sector']}"
            manual_review_note = (
                f"{manual_review_note}; " if manual_review_note else ""
            ) + f"GICS changed ({sectors_seen})"
            gics_changers_flagged.append(
                {
                    "ticker": sym,
                    "company_name": hist_name or verified_sec_name,
                    "assigned_sector": final_sector,
                    "gics_history": sectors_seen,
                }
            )

        # Also flag SIC 5331/5912 even if classified via GICS for Staples transparency
        if final_sector == "Consumer_Staples" and sic_int in STAPLES_MANUAL_REVIEW_SICS:
            manual_review_flag = True
            if "SIC" not in manual_review_note:
                manual_review_note = (
                    f"{manual_review_note}; " if manual_review_note else ""
                ) + f"SIC {sic_int} retail/drugstore check"

        # Check CIK-continuity rename mapping & ticker recycling!
        # A holding-company CIK reorganization for a continuously active company (e.g. XOM, APA)
        # is NOT ticker recycling; flag recycling when removed in dev or company names diverge.
        active_cik_for_sym, active_title_for_sym = sec.active_ticker_to_cik.get(sym, ("", ""))
        is_recycled = bool(
            verified_cik
            and active_cik_for_sym
            and verified_cik != active_cik_for_sym
            and (
                span["removed_in_dev"] == "yes"
                or not _name_tokens_match(hist_name or verified_sec_name, active_title_for_sym)
            )
        )

        # Does this verified CIK map to a DIFFERENT surviving current ticker?
        cik_mapped_ticker = ""
        if (
            verified_cik
            and verified_cik in curr_cik_to_ticker
            and curr_cik_to_ticker[verified_cik] != sym
        ):
            cik_mapped_ticker = curr_cik_to_ticker[verified_cik]
        elif verified_cik:
            # Also check active SEC ticker map for any surviving ticker with exact same CIK
            for act_tk, (act_cik, _act_title) in sec.active_ticker_to_cik.items():
                if act_cik == verified_cik and act_tk != sym:
                    # Prefer tickers that appear in pit_spans or wiki_curr
                    if act_tk in pit_spans or act_tk in wiki_curr:
                        cik_mapped_ticker = act_tk
                        break

        # Price query ticker:
        # - If CIK continuity maps to a surviving ticker -> query that surviving ticker
        # - Else if ticker is recycled -> DO NOT download wrong company's yfinance prices!
        # - Else -> query sym
        price_query_ticker = ""
        if cik_mapped_ticker:
            price_query_ticker = cik_mapped_ticker
        elif not is_recycled:
            price_query_ticker = sym

        earliest_edgar = sec.get_earliest_filing_date(verified_cik) if verified_cik else ""

        target_records.append(
            {
                "ticker": sym,
                "sector": final_sector,
                "classification_source": cls_source,
                "sic_code": str(sic_int or ""),
                "company_name": hist_name or verified_sec_name,
                "sec_name": verified_sec_name,
                "cik": verified_cik,
                "id_method": id_method,
                "is_recycled_ticker": is_recycled,
                "cik_mapped_ticker": cik_mapped_ticker,
                "price_query_ticker": price_query_ticker,
                "earliest_edgar_filing": earliest_edgar,
                "manual_review_flag": manual_review_flag,
                "manual_review_note": manual_review_note,
                **span,
            }
        )

    print(
        f"    Classified {len(target_records)} tickers across 4 sectors "
        f"(unresolved non-classified tickers: {len(unresolved_tickers)}).",
        flush=True,
    )

    print(
        "3/6 Downloading SPY dev calendar and yfinance dev prices (2010-2021 ONLY)...", flush=True
    )
    spy_df = yf.download("SPY", start=DEV_START, end="2022-01-01", auto_adjust=True, progress=False)
    spy_cal = pd.DatetimeIndex(spy_df.index).tz_localize(None).sort_values()
    print(
        f"    SPY dev calendar days: {len(spy_cal)} ({spy_cal[0].date()} to {spy_cal[-1].date()})",
        flush=True,
    )

    query_syms = sorted(
        {r["price_query_ticker"] for r in target_records if r["price_query_ticker"]}
    )
    yf_raw = yf.download(
        query_syms,
        start=DEV_START,
        end="2022-01-01",
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    close_df = yf_raw["Close"] if isinstance(yf_raw.columns, pd.MultiIndex) else yf_raw[["Close"]]
    close_df.index = pd.DatetimeIndex(close_df.index).tz_localize(None)

    print(
        "4/6 Computing in-window coverage, IPO check, retroactive survivorship, and EDGAR...",
        flush=True,
    )
    for rec in target_records:
        qsym = rec["price_query_ticker"]
        if qsym and qsym in close_df.columns:
            s_all = close_df[qsym].dropna()
            s_all = s_all[s_all > 0]
        else:
            s_all = pd.Series(dtype=float, index=pd.DatetimeIndex([]))

        m_start = pd.Timestamp(rec["first_dev_snap"])
        m_end = pd.Timestamp(rec["removal_date"] or DEV_END)
        s_in_win = s_all[(s_all.index >= m_start) & (s_all.index <= m_end)]
        cal_in_win = spy_cal[(spy_cal >= m_start) & (spy_cal <= m_end)]

        rec["yf_in_window_rows"] = int(len(s_in_win))
        rec["expected_in_window_days"] = int(len(cal_in_win))
        rec["yf_first_date"] = s_all.index.min().date().isoformat() if len(s_all) > 0 else ""
        rec["yf_last_date"] = s_all.index.max().date().isoformat() if len(s_all) > 0 else ""

        # Pooled membership-window status
        if len(s_in_win) < 20:
            rec["status"] = "missing_entirely"
        else:
            last_in = s_in_win.index.max()
            if last_in < m_end - pd.Timedelta(days=10):
                rec["status"] = "truncated"
            else:
                rec["status"] = "found"

        # Retroactive survivorship: active through 2021-12-31, yet missing_entirely now on yfinance
        rec["retroactive_survivorship"] = bool(
            rec["removed_in_dev"] == "no" and rec["status"] == "missing_entirely"
        )

        # Removal reason (strictly target-side forms, NO S-4, [removal - 180d, removal + 90d])
        if rec["removed_in_dev"] == "yes":
            reason, detail = sec.infer_removal_reason(rec["cik"], rec["removal_date"])
            rec["removal_reason"] = reason
            rec["reason_detail"] = detail
        else:
            rec["removal_reason"] = (
                "retroactive_post2021_delist"
                if rec["retroactive_survivorship"]
                else "active_through_2021"
            )
            rec["reason_detail"] = ""

    # 5/6 Per-formation-window ticker-level & pair-level coverage
    print(
        "5/6 Computing per-sector, per-formation-window ticker & pair coverage (22 windows)...",
        flush=True,
    )
    rec_by_ticker = {r["ticker"]: r for r in target_records}
    windows = _build_dev_formation_windows()
    window_rows: list[dict[str, Any]] = []

    for w_label, f_start, f_end in windows:
        # PIT membership strictly on or immediately before f_end
        snaps_le = pit_dev[pit_dev["date"] <= f_end]
        if snaps_le.empty:
            continue
        members_at_end = {
            _norm_ticker(t) for t in str(snaps_le.iloc[-1]["tickers"]).split(",") if _norm_ticker(t)
        }
        w_cal = spy_cal[(spy_cal >= f_start) & (spy_cal <= f_end)]
        n_cal = len(w_cal)

        for sector in ["Utilities", "Energy", "Financials_Banks", "Consumer_Staples"]:
            sec_members = sorted(
                t
                for t in members_at_end
                if t in rec_by_ticker and rec_by_ticker[t]["sector"] == sector
            )
            n_members = len(sec_members)
            n_found = 0
            n_ipo = 0
            n_missing = 0

            for tk in sec_members:
                r = rec_by_ticker[tk]
                qsym = r["price_query_ticker"]
                if qsym and qsym in close_df.columns:
                    s_all = close_df[qsym].dropna()
                    s_all = s_all[s_all > 0]
                else:
                    s_all = pd.Series(dtype=float, index=pd.DatetimeIndex([]))

                s_w = s_all[(s_all.index >= f_start) & (s_all.index <= f_end)]
                # Formation eligibility: <= 5 missing days vs SPY calendar in [f_start, f_end]
                missing_days = n_cal - len(s_w.index.intersection(w_cal))
                if missing_days <= 5:
                    n_found += 1
                else:
                    # Safeguard: insufficient_history_ipo only if confirmed IPO > f_start
                    earliest_edgar = r["earliest_edgar_filing"]
                    yf_first = r["yf_first_date"]
                    confirmed_late_ipo = bool(
                        yf_first
                        and pd.Timestamp(yf_first) > f_start + pd.Timedelta(days=7)
                        and earliest_edgar
                        and pd.Timestamp(earliest_edgar) > f_start - pd.Timedelta(days=180)
                    )
                    if confirmed_late_ipo:
                        n_ipo += 1
                    else:
                        n_missing += 1

            elig_base = n_members - n_ipo
            ticker_miss_rate = (n_missing / elig_base) if elig_base > 0 else 0.0
            total_pairs = math.comb(elig_base, 2) if elig_base >= 2 else 0
            valid_pairs = math.comb(n_found, 2) if n_found >= 2 else 0
            missing_pairs = total_pairs - valid_pairs
            pair_miss_rate = (missing_pairs / total_pairs) if total_pairs > 0 else 0.0

            window_rows.append(
                {
                    "window": w_label,
                    "form_start": f_start.date().isoformat(),
                    "form_end": f_end.date().isoformat(),
                    "sector": sector,
                    "members_on_form_end": n_members,
                    "insufficient_history_ipo": n_ipo,
                    "eligible_base": elig_base,
                    "found_eligible": n_found,
                    "missing_entirely_in_window": n_missing,
                    "ticker_missing_rate_pct": round(100.0 * ticker_miss_rate, 2),
                    "total_candidate_pairs": total_pairs,
                    "valid_pairs": valid_pairs,
                    "missing_pairs": missing_pairs,
                    "pair_missing_rate_pct": round(100.0 * pair_miss_rate, 2),
                }
            )

    print("6/6 Running 25-change PIT cross-check against archived Wikipedia & EDGAR...", flush=True)
    pit_xcheck = _run_pit_crosscheck(pit_dev, wiki_changes, sec, cik_by_ticker_all)

    # Save CSV outputs
    out_tickers = pd.DataFrame(target_records).sort_values(["sector", "status", "ticker"])
    out_windows = pd.DataFrame(window_rows)
    out_pit = pd.DataFrame(pit_xcheck)

    cik_mappings = out_tickers[out_tickers["cik_mapped_ticker"] != ""][
        [
            "ticker",
            "cik_mapped_ticker",
            "cik",
            "company_name",
            "sector",
            "first_dev_snap",
            "last_dev_snap",
        ]
    ].copy()

    stooq_targets = out_tickers[out_tickers["status"].isin(["missing_entirely", "truncated"])][
        [
            "ticker",
            "sector",
            "company_name",
            "cik",
            "status",
            "first_dev_snap",
            "last_dev_snap",
            "removal_date",
            "removal_reason",
            "retroactive_survivorship",
            "is_recycled_ticker",
        ]
    ].copy()

    docs_dir = REPO_ROOT / "docs"
    out_tickers.to_csv(docs_dir / "p2_2_clean_audit_tickers.csv", index=False)
    out_windows.to_csv(docs_dir / "p2_2_clean_audit_windows.csv", index=False)
    cik_mappings.to_csv(docs_dir / "p2_2_clean_audit_cik_mappings.csv", index=False)
    out_pit.to_csv(docs_dir / "p2_2_clean_audit_pit_crosscheck.csv", index=False)
    stooq_targets.to_csv(docs_dir / "p2_2_clean_audit_stooq_targets.csv", index=False)

    # Build summary JSON
    sector_summaries: dict[str, Any] = {}
    for sector in [
        "Utilities",
        "Energy",
        "Financials_Banks",
        "Consumer_Staples",
        "manual_check_4923",
    ]:
        grp = out_tickers[out_tickers["sector"] == sector]
        if grp.empty:
            continue
        wgrp = out_windows[out_windows["sector"] == sector]
        total_u = int(len(grp))
        miss_u = int((grp["status"] == "missing_entirely").sum())
        trunc_u = int((grp["status"] == "truncated").sum())
        found_u = int((grp["status"] == "found").sum())
        retro_u = int(grp["retroactive_survivorship"].sum())
        recycled_u = int(grp["is_recycled_ticker"].sum())
        mean_win_ticker_miss = (
            round(float(wgrp["ticker_missing_rate_pct"].mean()), 2) if not wgrp.empty else None
        )
        mean_win_pair_miss = (
            round(float(wgrp["pair_missing_rate_pct"].mean()), 2) if not wgrp.empty else None
        )
        total_ipo_win_slots = int(wgrp["insufficient_history_ipo"].sum()) if not wgrp.empty else 0

        sector_summaries[sector] = {
            "unique_tickers_2010_2021": total_u,
            "found": found_u,
            "missing_entirely": miss_u,
            "truncated": trunc_u,
            "retroactive_survivorship_count": retro_u,
            "recycled_tickers_caught": recycled_u,
            "pooled_unique_ticker_missing_pct": round(100.0 * miss_u / total_u, 2)
            if total_u
            else 0.0,
            "mean_formation_window_ticker_missing_pct": mean_win_ticker_miss,
            "mean_formation_window_pair_missing_pct": mean_win_pair_miss,
            "total_ipo_ineligible_ticker_windows": total_ipo_win_slots,
            "exceeds_30pct_drop_rule_pre_stooq": bool(
                mean_win_ticker_miss is not None and mean_win_ticker_miss > 30.0
            ),
            "removal_reason_counts": grp["removal_reason"].value_counts().to_dict(),
            "manual_review_tickers": grp[grp["manual_review_flag"]][
                ["ticker", "company_name", "sic_code", "manual_review_note"]
            ].to_dict(orient="records"),
        }

    pit_agree = int((out_pit["wiki_agreement"] == "agree_within_10d").sum())
    summary = {
        "dev_period": f"{DEV_START} to {DEV_END}",
        "formation_windows_count": len(windows),
        "unresolved_non_classified_tickers_count": len(unresolved_tickers),
        "unresolved_non_classified_tickers": unresolved_tickers,
        "sector_summaries": sector_summaries,
        "cik_mappings": cik_mappings.to_dict(orient="records"),
        "gics_changers_flagged": gics_changers_flagged,
        "pit_crosscheck": {
            "sampled": int(len(out_pit)),
            "agree_within_10d": pit_agree,
            "not_in_wiki_table": int((out_pit["wiki_agreement"] == "not_in_wiki_table").sum()),
            "date_disagreements": out_pit[
                ~out_pit["wiki_agreement"].isin(["agree_within_10d", "not_in_wiki_table"])
            ].to_dict(orient="records"),
        },
        "stooq_target_count": int(len(stooq_targets)),
    }
    (docs_dir / "p2_2_clean_audit_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
