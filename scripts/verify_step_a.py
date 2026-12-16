"""Step A Verification: KFT->MDLZ, HFC->DINO, HNZ/MEE/RDC on EDGAR, and 4-sector PIT artifacts.

Strictly development period (2010-01-01 to 2021-12-31) for all price checks.
"""

from __future__ import annotations

import json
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


def _session() -> requests.Session:
    cfg = load_yaml("filings.yaml")
    s = requests.Session()
    s.headers.update(
        {
            "User-Agent": str(cfg["edgar"]["user_agent"]),
            "Accept-Encoding": "gzip, deflate",
        }
    )
    return s


def _get_sub(s: requests.Session, cik10: str) -> dict[str, Any] | None:
    time.sleep(0.14)
    r = s.get(f"https://data.sec.gov/submissions/CIK{cik10}.json", timeout=20)
    return r.json() if r.ok else None


def _efts_lookup(
    s: requests.Session, query: str, forms: str, startdt: str, enddt: str
) -> list[dict[str, Any]]:
    time.sleep(0.14)
    r = s.get(
        "https://efts.sec.gov/LATEST/search-index",
        params={
            "q": query,
            "forms": forms,
            "dateRange": "custom",
            "startdt": startdt,
            "enddt": enddt,
        },
        timeout=20,
    )
    if not r.ok:
        return []
    hits = r.json().get("hits", {}).get("hits", [])
    out = []
    for h in hits[:8]:
        src = h.get("_source", {})
        out.append(
            {
                "form": src.get("form"),
                "file_date": src.get("file_date"),
                "ciks": src.get("ciks"),
                "display_names": src.get("display_names"),
                "items": src.get("items"),
            }
        )
    return out


def check_cik_continuities(s: requests.Session) -> dict[str, Any]:
    """Check KFT -> MDLZ and HFC -> DINO on SEC EDGAR + yfinance continuity (dev 2010-2021)."""
    r = s.get("https://www.sec.gov/files/company_tickers.json", timeout=20)
    r.raise_for_status()
    sec_map = {
        str(v["ticker"]).upper().replace(".", "-"): (str(v["cik_str"]).zfill(10), str(v["title"]))
        for v in r.json().values()
    }

    # 1) KFT -> MDLZ
    mdlz_cik, mdlz_title = sec_map.get("MDLZ", ("", ""))
    mdlz_sub = _get_sub(s, mdlz_cik) if mdlz_cik else None
    mdlz_former = mdlz_sub.get("formerNames", []) if mdlz_sub else []
    mdlz_yf = yf.download(
        "MDLZ", start=DEV_START, end="2022-01-01", auto_adjust=True, progress=False
    )
    mdlz_close = mdlz_yf["Close"].dropna() if not mdlz_yf.empty else pd.Series(dtype=float)

    # 2) HFC -> DINO
    dino_cik, dino_title = sec_map.get("DINO", ("", ""))
    hfc_cik = "0000048039"
    dino_sub = _get_sub(s, dino_cik) if dino_cik else None
    hfc_sub = _get_sub(s, hfc_cik)
    dino_former = dino_sub.get("formerNames", []) if dino_sub else []
    # Check EDGAR reorganization filing confirming DINO as successor to HollyFrontier (March 2022)
    dino_reorg_hits = _efts_lookup(
        s,
        '"HollyFrontier" "HF Sinclair" "successor"',
        "8-K,8-K12B,S-4",
        "2021-08-01",
        "2022-06-01",
    )
    dino_yf = yf.download(
        "DINO", start=DEV_START, end="2022-01-01", auto_adjust=True, progress=False
    )
    dino_close = dino_yf["Close"].dropna() if not dino_yf.empty else pd.Series(dtype=float)

    # Check whether DINO yfinance series is continuous through 2010-2021 (dev window)
    dino_max_gap_days = None
    if len(dino_close) > 10:
        idx = pd.DatetimeIndex(dino_close.index).tz_localize(None)
        dino_max_gap_days = int(idx.to_series().diff().dt.days.max())

    return {
        "KFT_to_MDLZ": {
            "mdlz_cik": mdlz_cik,
            "mdlz_title": mdlz_title,
            "former_names": mdlz_former[:5],
            "same_cik_confirmed": any(
                "kraft" in str(fn.get("name", "")).lower() for fn in mdlz_former
            ),
            "yf_dev_rows": int(len(mdlz_close)),
            "yf_first_date": mdlz_close.index.min().date().isoformat() if len(mdlz_close) else "",
            "yf_last_date": mdlz_close.index.max().date().isoformat() if len(mdlz_close) else "",
        },
        "HFC_to_DINO": {
            "hfc_cik": hfc_cik,
            "hfc_name": hfc_sub.get("name") if hfc_sub else "",
            "dino_cik": dino_cik,
            "dino_title": dino_title,
            "same_cik": bool(hfc_cik == dino_cik),
            "dino_former_names": dino_former[:5],
            "edgar_successor_reorg_hits": dino_reorg_hits[:5],
            "yf_dev_rows": int(len(dino_close)),
            "yf_first_date": dino_close.index.min().date().isoformat() if len(dino_close) else "",
            "yf_last_date": dino_close.index.max().date().isoformat() if len(dino_close) else "",
            "yf_max_calendar_gap_days": dino_max_gap_days,
        },
    }


def verify_unknown_removals(s: requests.Session) -> dict[str, Any]:
    """Verify HNZ (2013), MEE (2011), and RDC (2014 demotion) directly on SEC EDGAR."""
    results: dict[str, Any] = {}

    # HNZ: H.J. Heinz Company (CIK 0000046640), removed 2013-06-07
    hnz_sub = _get_sub(s, "0000046640")
    hnz_hits = _efts_lookup(
        s, '"H.J. Heinz" "Berkshire"', "DEFM14A,8-K,25-NSE,15-12B", "2013-01-01", "2013-09-01"
    )
    results["HNZ"] = {
        "cik": "0000046640",
        "sec_name": hnz_sub.get("name") if hnz_sub else "",
        "sic": hnz_sub.get("sic") if hnz_sub else "",
        "sp500_removal_date": "2013-06-07",
        "edgar_hits": hnz_hits[:5],
    }

    # MEE: Massey Energy Company (CIK 0000037748), removed 2011-06-02
    mee_hits = _efts_lookup(
        s,
        '"Massey Energy" "Alpha Natural"',
        "DEFM14A,8-K,25-NSE,15-12B",
        "2011-01-01",
        "2011-09-01",
    )
    mee_cik = ""
    for h in mee_hits:
        for c, dn in zip(h.get("ciks") or [], h.get("display_names") or [], strict=False):
            if "massey" in str(dn).lower():
                mee_cik = str(c).zfill(10)
                break
        if mee_cik:
            break
    mee_sub = _get_sub(s, mee_cik) if mee_cik else None
    results["MEE"] = {
        "cik": mee_cik,
        "sec_name": mee_sub.get("name") if mee_sub else "",
        "sic": mee_sub.get("sic") if mee_sub else "",
        "sp500_removal_date": "2011-06-02",
        "edgar_hits": mee_hits[:5],
    }

    # RDC: Rowan Companies (removed 2014-08-19 -> check 2014-2018 10-Ks to confirm demotion!)
    rdc_hits = _efts_lookup(
        s, '"Rowan Companies"', "10-K,25-NSE,DEFM14A", "2014-01-01", "2019-06-01"
    )
    rdc_cik = ""
    for h in rdc_hits:
        for c, dn in zip(h.get("ciks") or [], h.get("display_names") or [], strict=False):
            if "rowan" in str(dn).lower():
                rdc_cik = str(c).zfill(10)
                break
        if rdc_cik:
            break
    rdc_sub = _get_sub(s, rdc_cik) if rdc_cik else None
    rdc_post_2014_10k: list[str] = []
    if rdc_sub:
        rec = rdc_sub.get("filings", {}).get("recent", {})
        for f, d in zip(rec.get("form", []), rec.get("filingDate", []), strict=False):
            if f == "10-K" and "2015-01-01" <= str(d) <= "2019-12-31":
                rdc_post_2014_10k.append(str(d))
    results["RDC"] = {
        "cik": rdc_cik,
        "sec_name": rdc_sub.get("name") if rdc_sub else "",
        "sic": rdc_sub.get("sic") if rdc_sub else "",
        "sp500_removal_date": "2014-08-19",
        "post_2014_10k_dates": sorted(rdc_post_2014_10k),
        "edgar_hits": rdc_hits[:6],
    }
    return results


def scan_pit_artifacts(s: requests.Session) -> dict[str, Any]:
    """Scan all 4-sector tickers for disjoint intervals, flickers, or multi-entity tickers."""
    tickers_df = pd.read_csv(REPO_ROOT / "docs" / "p2_2_clean_audit_tickers.csv").fillna("")
    target_set = set(tickers_df["ticker"].tolist())
    sector_map = dict(zip(tickers_df["ticker"], tickers_df["sector"], strict=False))

    # Load fja05680 snapshots (dev 2010-2021) + sp500_ticker_start_end.csv
    r = s.get(
        "https://raw.githubusercontent.com/fja05680/sp500/master/"
        "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv",
        timeout=25,
    )
    r.raise_for_status()
    pit = pd.read_csv(StringIO(r.text))
    pit["date"] = pd.to_datetime(pit["date"], errors="coerce")
    pit = pit.dropna(subset=["date"]).sort_values("date")
    pit_dev = pit[(pit["date"] >= DEV_START) & (pit["date"] <= DEV_END)].reset_index(drop=True)

    se_r = s.get(
        "https://raw.githubusercontent.com/fja05680/sp500/master/sp500_ticker_start_end.csv",
        timeout=20,
    )
    se_df = pd.read_csv(StringIO(se_r.text)) if se_r.ok else pd.DataFrame()

    # Track contiguous membership intervals for every 4-sector ticker
    intervals: dict[str, list[tuple[str, str]]] = {t: [] for t in target_set}
    active_start: dict[str, str] = {}
    last_date_seen: dict[str, str] = {}

    for _, row in pit_dev.iterrows():
        dt = row["date"].date().isoformat()
        present = {
            t.strip().upper().replace(".", "-") for t in str(row["tickers"]).split(",") if t.strip()
        }
        for tk in target_set:
            if tk in present:
                if tk not in active_start:
                    active_start[tk] = dt
                last_date_seen[tk] = dt
            else:
                if tk in active_start:
                    intervals[tk].append((active_start.pop(tk), last_date_seen[tk]))
    for tk, st in active_start.items():
        intervals[tk].append((st, last_date_seen[tk]))

    # Check archived Wikipedia snapshots (2010, 2012, 2015, 2018, 2021) for company-name changes
    # on the same ticker (catches Nicor -> AGL Resources on GAS, etc.)
    revs = [
        ("2010", 365529705),
        ("2012", 495285546),
        ("2015", 664180368),
        ("2018", 843790751),
        ("2021", 1062834329),
    ]
    # Dynamically resolve 2010 revid cleanly
    r2010 = s.get(
        "https://en.wikipedia.org/w/api.php",
        params={
            "action": "query",
            "prop": "revisions",
            "titles": "List of S&P 500 companies",
            "rvstart": "2010-06-01T00:00:00Z",
            "rvlimit": 1,
            "rvprop": "ids",
            "format": "json",
        },
        timeout=15,
    ).json()
    revs[0] = ("2010", int(next(iter(r2010["query"]["pages"].values()))["revisions"][0]["revid"]))

    names_by_yr: dict[str, dict[str, str]] = {t: {} for t in target_set}
    ciks_by_yr: dict[str, dict[str, str]] = {t: {} for t in target_set}
    for yr, oldid in revs:
        rp = s.get(
            f"https://en.wikipedia.org/w/index.php?title=List_of_S%26P_500_companies&oldid={oldid}",
            timeout=25,
        )
        if not rp.ok:
            continue
        t0 = pd.read_html(StringIO(rp.text))[0]
        cols = {str(c).lower(): c for c in t0.columns}
        sym_c = next(c for k, c in cols.items() if "symbol" in k or "ticker" in k)
        name_c = next(c for k, c in cols.items() if "security" in k or "company" in k)
        cik_c = next((c for k, c in cols.items() if k == "cik"), None)
        for _, row in t0.iterrows():
            tk = str(row[sym_c]).strip().upper().replace(".", "-")
            if tk in target_set:
                names_by_yr[tk][yr] = str(row[name_c]).strip()
                if cik_c is not None:
                    cv = str(row[cik_c]).strip().split(".")[0]
                    if cv.isdigit():
                        ciks_by_yr[tk][yr] = cv.zfill(10)

    disjoint_intervals: list[dict[str, Any]] = []
    start_end_mismatches: list[dict[str, Any]] = []
    name_or_cik_shifts: list[dict[str, Any]] = []

    for tk in sorted(target_set):
        ivs = intervals[tk]
        if len(ivs) > 1:
            disjoint_intervals.append({"ticker": tk, "sector": sector_map[tk], "intervals": ivs})

        # Check sp500_ticker_start_end.csv multiple rows or mismatch with snapshots
        if not se_df.empty:
            sub_se = se_df[
                se_df["ticker"].astype(str).str.upper().str.replace(".", "-", regex=False) == tk
            ]
            dev_rows = []
            for _, sr in sub_se.iterrows():
                st = str(sr["start_date"]) if pd.notna(sr["start_date"]) else ""
                en = str(sr["end_date"]) if pd.notna(sr["end_date"]) else ""
                if (not en or en >= DEV_START) and (not st or st <= DEV_END):
                    dev_rows.append((st, en))
            if len(dev_rows) > 1:
                start_end_mismatches.append(
                    {
                        "ticker": tk,
                        "sector": sector_map[tk],
                        "start_end_dev_rows": dev_rows,
                        "snapshot_intervals": ivs,
                    }
                )
            elif len(dev_rows) == 1 and dev_rows[0][1] and ivs:
                se_end = dev_rows[0][1]
                snap_end = ivs[-1][1]
                if abs((pd.Timestamp(se_end) - pd.Timestamp(snap_end)).days) > 30:
                    start_end_mismatches.append(
                        {
                            "ticker": tk,
                            "sector": sector_map[tk],
                            "start_end_dev_rows": dev_rows,
                            "snapshot_intervals": ivs,
                        }
                    )

        # Check distinct root company names or CIKs across 2010-2021 Wikipedia snapshots
        uniq_ciks = sorted(set(ciks_by_yr[tk].values()))
        norm_names = {
            yr: re.sub(r"[^a-z]+", " ", nm.lower()).strip().split()[0]
            for yr, nm in names_by_yr[tk].items()
            if nm
        }
        if len(uniq_ciks) > 1 or len(set(norm_names.values())) > 1:
            name_or_cik_shifts.append(
                {
                    "ticker": tk,
                    "sector": sector_map[tk],
                    "names_by_year": names_by_yr[tk],
                    "ciks_by_year": ciks_by_yr[tk],
                }
            )

    return {
        "disjoint_membership_intervals": disjoint_intervals,
        "start_end_table_mismatches": start_end_mismatches,
        "wiki_name_or_cik_shifts": name_or_cik_shifts,
    }


def main() -> None:
    s = _session()
    print("Step A.1: Checking KFT->MDLZ and HFC->DINO...", flush=True)
    cik_checks = check_cik_continuities(s)
    print("Step A.2: Verifying HNZ, MEE, RDC on SEC EDGAR...", flush=True)
    rem_checks = verify_unknown_removals(s)
    print("Step A.3: Scanning 4 sectors for PIT / multi-entity artifacts...", flush=True)
    artifacts = scan_pit_artifacts(s)

    out = {
        "cik_continuities": cik_checks,
        "unknown_removal_verifications": rem_checks,
        "pit_artifacts_scan": artifacts,
    }
    path = REPO_ROOT / "docs" / "step_a_verification.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
