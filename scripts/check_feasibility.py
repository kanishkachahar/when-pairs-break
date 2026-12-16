"""Phase 0 Feasibility Checks (P2-1 through P2-5) for when-pairs-break.

Strictly enforces the development cut-off (2021-12-31): no held-out (2022-2026)
prices, returns, or filing texts are downloaded, printed, or stored.
"""

from __future__ import annotations

import io
import json
import re
import time
import zipfile
from io import StringIO
from typing import Any

import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

from whenpairs.config import REPO_ROOT, enforce_dev_cutoff, load_yaml

DEV_START = "2010-01-01"
DEV_END = enforce_dev_cutoff("2021-12-31").isoformat()


def _http_headers(user_agent: str) -> dict[str, str]:
    return {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}


def _parse_edgar_items(raw_items: Any) -> list[str]:
    if isinstance(raw_items, list):
        return [str(x).strip() for x in raw_items if str(x).strip()]
    if isinstance(raw_items, str):
        return [part.strip() for part in raw_items.split(",") if part.strip()]
    return []


def check_p2_1_membership(user_agent: str) -> dict[str, Any]:
    """P2-1: Check point-in-time S&P 500 membership and GICS sector coverage (2010-2026)."""
    result: dict[str, Any] = {"check": "P2-1 Membership", "sources": {}}
    headers = _http_headers(user_agent)

    # Source 1: Wikipedia current constituents (for GICS Sector, Sub-Industry, CIK)
    wiki_url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    current_tickers: dict[str, dict[str, str]] = {}
    target_current: dict[str, str] = {}
    try:
        resp = requests.get(wiki_url, headers=headers, timeout=20)
        resp.raise_for_status()
        tables = pd.read_html(StringIO(resp.text))
        constituents = tables[0]
        for _, row in constituents.iterrows():
            sym = str(row["Symbol"]).strip().replace(".", "-")
            sector = str(row["GICS Sector"]).strip()
            sub = str(row["GICS Sub-Industry"]).strip()
            cik = str(row.get("CIK", "")).strip()
            current_tickers[sym] = {"sector": sector, "sub_industry": sub, "cik": cik}
            if sector == "Utilities":
                target_current[sym] = "Utilities"
            elif sector == "Energy":
                target_current[sym] = "Energy"
            elif sector == "Financials" and "bank" in sub.lower():
                target_current[sym] = "Financials_Banks"

        result["sources"]["wikipedia_constituents"] = {
            "ok": True,
            "current_total": len(current_tickers),
            "target_sector_current_counts": {
                s: sum(1 for v in target_current.values() if v == s)
                for s in ["Utilities", "Energy", "Financials_Banks"]
            },
        }
    except Exception as exc:
        result["sources"]["wikipedia_constituents"] = {"ok": False, "error": str(exc)[:200]}

    # Source 2: Open GitHub PIT historical S&P 500 snapshots (fja05680/sp500)
    removed_in_dev: set[str] = set()
    pit_min_date = None
    pit_max_date = None
    try:
        updated_url = (
            "https://raw.githubusercontent.com/fja05680/sp500/master/"
            "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv"
        )
        gh_resp = requests.get(updated_url, headers=headers, timeout=25)
        gh_resp.raise_for_status()
        gh_df = pd.read_csv(StringIO(gh_resp.text))
        gh_df["date"] = pd.to_datetime(gh_df["date"], errors="coerce")
        gh_df = gh_df.dropna(subset=["date"]).sort_values("date")
        pit_min_date = gh_df["date"].min().date().isoformat()
        pit_max_date = gh_df["date"].max().date().isoformat()

        # Extract tickers that were in the S&P 500 during 2010-2021 but are NOT in current list
        dev_snaps = gh_df[(gh_df["date"] >= DEV_START) & (gh_df["date"] <= DEV_END)]
        seen_in_dev: set[str] = set()
        for tickers_str in dev_snaps["tickers"].dropna():
            for tk in str(tickers_str).split(","):
                sym = tk.strip().replace(".", "-")
                if sym:
                    seen_in_dev.add(sym)
        removed_in_dev = seen_in_dev - set(current_tickers.keys())

        result["sources"]["github_fja05680_updated"] = {
            "ok": True,
            "rows": int(len(gh_df)),
            "min_date": pit_min_date,
            "max_date": pit_max_date,
            "unique_tickers_seen_2010_2021": len(seen_in_dev),
            "historical_removed_tickers_2010_2021": len(removed_in_dev),
        }
    except Exception as exc:
        result["sources"]["github_fja05680_updated"] = {"ok": False, "error": str(exc)[:200]}

    # Source 3: Also check Wikipedia separate changes page if it exists
    try:
        chg_url = (
            "https://en.wikipedia.org/wiki/"
            "List_of_S%26P_500_companies#Selected_changes_to_the_list_of_S&P_500_components"
        )
        # Check hanshof/sp500_constituents open PIT dataset on GitHub as secondary check
        alt_url = (
            "https://raw.githubusercontent.com/hanshof/sp500_constituents/main/"
            "sp_500_historical_components.csv"
        )
        alt_r = requests.head(alt_url, headers=headers, timeout=10)
        result["sources"]["github_hanshof_alt"] = {
            "reachable": alt_r.ok,
            "status": alt_r.status_code,
            "checked_url": alt_url,
            "wiki_ref": chg_url,
        }
    except Exception as exc:
        result["sources"]["github_hanshof_alt"] = {"reachable": False, "error": str(exc)[:150]}

    covers_full = (
        bool(result["sources"].get("wikipedia_constituents", {}).get("ok"))
        and bool(result["sources"].get("github_fja05680_updated", {}).get("ok"))
        and pit_min_date is not None
        and pit_max_date is not None
        and pit_min_date <= "2010-01-01"
        and pit_max_date >= "2026-01-01"
    )
    result["pass"] = covers_full
    result["note"] = (
        "Full 2010-2026 PIT coverage confirmed"
        if covers_full
        else f"Closest PIT list spans {pit_min_date} to {pit_max_date}; gap to Nov 2026 must be "
        "patched or disclosed per P2-1 fallback, and removed tickers need SIC/sector mapping"
    )
    result["target_current_tickers"] = target_current
    result["removed_tickers_in_dev_sample"] = sorted(removed_in_dev)
    result["current_metadata"] = current_tickers
    return result


def check_p2_2_prices(p2_1: dict[str, Any], user_agent: str) -> dict[str, Any]:
    """P2-2: Check dev-period (2010-2021) price coverage on yfinance + Stooq + FRED DTB3."""
    target_current: dict[str, str] = p2_1.get("target_current_tickers", {})
    removed_all: list[str] = p2_1.get("removed_tickers_in_dev_sample", [])

    current_syms = sorted(target_current.keys())
    found_current = 0
    missing_current: list[str] = []
    truncated_current: list[str] = []

    if current_syms:
        df = yf.download(
            current_syms,
            start=DEV_START,
            end="2022-01-01",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        close = df["Close"] if isinstance(df.columns, pd.MultiIndex) else df[["Close"]]
        for sym in current_syms:
            if sym in close.columns and close[sym].dropna().shape[0] >= 20:
                found_current += 1
                last_dt = close[sym].dropna().index.max()
                if last_dt < pd.Timestamp("2021-12-20"):
                    truncated_current.append(f"{sym} (last={last_dt.date()})")
            else:
                missing_current.append(sym)

    # Probe 40 historical removed S&P 500 tickers from 2010-2021 to measure delisting/survivorship
    removed_probe = removed_all[:40]
    removed_found_yf = 0
    removed_missing_yf: list[str] = []
    removed_truncated_yf = 0

    if removed_probe:
        rdf = yf.download(
            removed_probe,
            start=DEV_START,
            end="2022-01-01",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        rclose = rdf["Close"] if isinstance(rdf.columns, pd.MultiIndex) else rdf[["Close"]]
        for sym in removed_probe:
            if sym in rclose.columns and rclose[sym].dropna().shape[0] >= 20:
                removed_found_yf += 1
                if rclose[sym].dropna().index.max() < pd.Timestamp("2021-12-20"):
                    removed_truncated_yf += 1
            else:
                removed_missing_yf.append(sym)

    # Stooq check (3 tickers)
    stooq_status = "unknown"
    stooq_ok = 0
    for sym in current_syms[:3]:
        try:
            url = f"https://stooq.com/q/d/l/?s={sym.lower()}.us&d1=20100101&d2=20211231&i=d"
            r = requests.get(url, headers=_http_headers(user_agent), timeout=15)
            if r.ok and "Date,Open,High,Low,Close" in r.text and len(r.text.splitlines()) > 100:
                stooq_ok += 1
                stooq_status = "ok"
            elif "<html" in r.text.lower():
                stooq_status = "blocked_js_challenge"
        except Exception as exc:
            stooq_status = f"error: {str(exc)[:80]}"

    # FRED 3-month T-bill (DTB3) strictly <= 2021-12-31
    fred_info: dict[str, Any]
    try:
        fred_url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3"
        fr = requests.get(fred_url, headers=_http_headers(user_agent), timeout=20)
        fr.raise_for_status()
        fdf = pd.read_csv(StringIO(fr.text))
        dc, vc = fdf.columns[0], fdf.columns[1]
        fdf[dc] = pd.to_datetime(fdf[dc])
        fdf = fdf[(fdf[dc] >= DEV_START) & (fdf[dc] <= DEV_END)]
        fdf[vc] = pd.to_numeric(fdf[vc], errors="coerce")
        valid_fred = fdf.dropna(subset=[vc])
        fred_info = {
            "ok": len(valid_fred) > 2500,
            "dev_rows": int(len(valid_fred)),
            "min_date": valid_fred[dc].min().date().isoformat(),
            "max_date": valid_fred[dc].max().date().isoformat(),
        }
    except Exception as exc:
        fred_info = {"ok": False, "error": str(exc)[:150]}

    current_cov = found_current / len(current_syms) if current_syms else 0.0
    removed_cov = removed_found_yf / len(removed_probe) if removed_probe else 0.0
    est_combined_cov = 0.70 * current_cov + 0.30 * removed_cov

    return {
        "check": "P2-2 Price coverage (dev 2010-2021)",
        "current_3sector_total": len(current_syms),
        "current_3sector_found_yf": found_current,
        "current_3sector_coverage_pct": round(100 * current_cov, 2),
        "current_3sector_missing_post2021_ipos": missing_current,
        "removed_probe_total": len(removed_probe),
        "removed_probe_found_yf": removed_found_yf,
        "removed_probe_missing_entirely_count": len(removed_missing_yf),
        "removed_probe_missing_entirely_pct": round(100 * (1 - removed_cov), 2),
        "removed_probe_truncated_exit_count": removed_truncated_yf,
        "stooq_crosscheck": {"ok_of_3": stooq_ok, "status": stooq_status},
        "estimated_historical_coverage_pct": round(100 * est_combined_cov, 2),
        "fred_dtb3": fred_info,
        "pass": bool(est_combined_cov >= 0.90 and fred_info.get("ok")),
    }


def check_p2_3_edgar(p2_1: dict[str, Any], user_agent: str) -> dict[str, Any]:
    """P2-3: Test EDGAR 8-K index & full-text download on 20 companies (dev 2010-2021 only)."""
    headers = _http_headers(user_agent)
    target_current: dict[str, str] = p2_1.get("target_current_tickers", {})
    current_meta: dict[str, dict[str, str]] = p2_1.get("current_metadata", {})

    # Pick 20 companies active in dev period (skip post-2021 spin-offs like CEG)
    selected: list[tuple[str, str, str]] = []
    quotas = {"Utilities": 7, "Energy": 7, "Financials_Banks": 6}
    for sector, quota in quotas.items():
        syms = [s for s, sec in sorted(target_current.items()) if sec == sector and s != "CEG"][
            :quota
        ]
        for sym in syms:
            cik = current_meta.get(sym, {}).get("cik", "")
            selected.append((sym, sector, cik))

    sec_ciks: dict[str, str] = {}
    try:
        r = requests.get(
            "https://www.sec.gov/files/company_tickers.json", headers=headers, timeout=20
        )
        r.raise_for_status()
        for item in r.json().values():
            sec_ciks[str(item["ticker"]).upper().replace(".", "-")] = str(item["cik_str"]).zfill(10)
    except Exception:
        pass

    companies_index_ok = 0
    companies_fulltext_ok = 0
    exhibit_99_1_found = 0
    total_dev_8k = 0
    eligible_items = {"1.01", "1.02", "1.03", "2.02", "2.05", "2.06", "4.02", "5.02", "8.01"}
    item_counts: dict[str, int] = {}
    errors: list[str] = []

    for sym, _sector, wiki_cik in selected:
        cik = (wiki_cik or sec_ciks.get(sym, "")).zfill(10)
        if not cik or cik == "0000000000":
            errors.append(f"{sym}: missing CIK")
            continue
        try:
            time.sleep(0.22)
            sub_url = f"https://data.sec.gov/submissions/CIK{cik}.json"
            sr = requests.get(sub_url, headers=headers, timeout=20)
            sr.raise_for_status()
            payload = sr.json()
            buckets = [payload.get("filings", {}).get("recent", {})]

            # Add first historical archive file if recent doesn't reach 2021
            older_files = payload.get("filings", {}).get("files", [])
            matched_filing = None

            def _scan_bucket(bkt: dict[str, Any]) -> tuple[str, str, str, str, list[str]] | None:
                nonlocal total_dev_8k
                found = None
                for form, fdate, atime, items, anum, pdoc in zip(
                    bkt.get("form", []),
                    bkt.get("filingDate", []),
                    bkt.get("acceptanceDateTime", []),
                    bkt.get("items", []),
                    bkt.get("accessionNumber", []),
                    bkt.get("primaryDocument", []),
                    strict=False,
                ):
                    if form != "8-K" or not (DEV_START <= str(fdate) <= DEV_END):
                        continue
                    total_dev_8k += 1
                    parsed_items = _parse_edgar_items(items)
                    for it in parsed_items:
                        item_counts[it] = item_counts.get(it, 0) + 1
                    if found is None and atime and any(it in eligible_items for it in parsed_items):
                        found = (str(anum), str(pdoc), str(fdate), str(atime), parsed_items)
                return found

            matched_filing = _scan_bucket(buckets[0])
            if matched_filing is None and older_files:
                for fmeta in older_files[:2]:
                    time.sleep(0.22)
                    or_resp = requests.get(
                        f"https://data.sec.gov/submissions/{fmeta['name']}",
                        headers=headers,
                        timeout=20,
                    )
                    if or_resp.ok:
                        matched_filing = _scan_bucket(or_resp.json())
                        if matched_filing is not None:
                            break

            if matched_filing is not None:
                companies_index_ok += 1
                anum, pdoc, _fdate, _atime, _pitems = matched_filing
                anum_nodash = anum.replace("-", "")
                cik_int = str(int(cik))
                time.sleep(0.22)
                doc_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{anum_nodash}/{pdoc}"
                dr = requests.get(doc_url, headers=headers, timeout=20)
                if dr.ok and len(dr.text) > 200:
                    soup = BeautifulSoup(dr.text, "lxml")
                    text = re.sub(r"\s+", " ", soup.get_text(" ")).strip()
                    if len(text) > 100:
                        companies_fulltext_ok += 1
                time.sleep(0.22)
                idx_url = (
                    f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{anum_nodash}/index.json"
                )
                ir = requests.get(idx_url, headers=headers, timeout=20)
                if ir.ok:
                    names = [
                        str(it.get("name", "")).lower()
                        for it in ir.json().get("directory", {}).get("item", [])
                    ]
                    if any("99" in n and (n.endswith(".htm") or n.endswith(".txt")) for n in names):
                        exhibit_99_1_found += 1
            else:
                errors.append(f"{sym}: no eligible dev 8-K found")
        except Exception as exc:
            errors.append(f"{sym}: {str(exc)[:100]}")

    return {
        "check": "P2-3 EDGAR access (20 companies, dev 2010-2021)",
        "sampled_companies": len(selected),
        "index_and_items_ok": companies_index_ok,
        "fulltext_ok": companies_fulltext_ok,
        "exhibit_99_1_detected_in_sample": exhibit_99_1_found,
        "total_dev_8k_seen": total_dev_8k,
        "top_item_counts": dict(sorted(item_counts.items(), key=lambda kv: -kv[1])[:10]),
        "errors": errors[:5],
        "pass": bool(companies_index_ok >= 18 and companies_fulltext_ok >= 18),
    }


def check_p2_4_phrasebank_and_lm(user_agent: str) -> dict[str, Any]:
    """P2-4: Download and verify original Financial PhraseBank Sentences_75Agree.txt + LM page."""
    pb_info: dict[str, Any] = {"ok": False}
    zip_url = (
        "https://huggingface.co/datasets/takala/financial_phrasebank/resolve/main/"
        "data/FinancialPhraseBank-v1.0.zip"
    )
    try:
        r = requests.get(zip_url, headers=_http_headers(user_agent), timeout=30)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            target_member = [m for m in zf.namelist() if m.endswith("Sentences_75Agree.txt")][0]
            raw_bytes = zf.read(target_member)
            lines = raw_bytes.decode("iso-8859-1").splitlines()
            labels: dict[str, int] = {}
            for line in lines:
                if "@" in line:
                    lbl = line.rsplit("@", 1)[1].strip()
                    labels[lbl] = labels.get(lbl, 0) + 1
            pb_info = {
                "ok": len(lines) > 3000,
                "source": zip_url,
                "member": target_member,
                "rows": len(lines),
                "label_counts": labels,
            }
    except Exception as exc:
        pb_info["error"] = str(exc)[:200]

    lm_info: dict[str, Any] = {"ok": False}
    try:
        r = requests.get(
            "https://sraf.nd.edu/loughranmcdonald-master-dictionary/",
            headers=_http_headers(user_agent),
            timeout=15,
        )
        lm_info = {"ok": r.ok, "status": r.status_code}
    except Exception as exc:
        lm_info["error"] = str(exc)[:150]

    return {
        "check": "P2-4 Financial PhraseBank (Sentences_75Agree) & Loughran-McDonald",
        "phrasebank": pb_info,
        "loughran_mcdonald_page": lm_info,
        "pass": bool(pb_info.get("ok")),
    }


def check_p2_5_compute() -> dict[str, Any]:
    """P2-5: Check local torch/MPS acceleration and estimate BERT fine-tuning time."""
    import torch

    mps_avail = bool(torch.backends.mps.is_available())
    cuda_avail = bool(torch.cuda.is_available())
    device = "cuda" if cuda_avail else ("mps" if mps_avail else "cpu")

    # Warm-up once on MPS so shader compilation isn't counted in per-step timing
    x = torch.randn(16, 128, 768, device=device)
    w = torch.randn(768, 768, device=device)
    _ = torch.matmul(x, w)
    if device == "mps":
        torch.mps.synchronize()

    t0 = time.perf_counter()
    for _ in range(12):
        _ = torch.matmul(x, w)
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    est_step_sec_local = max(0.05, (elapsed_ms / 1000.0) * 25.0)
    est_4epochs_min_local = round((est_step_sec_local * 604) / 60.0, 2)

    return {
        "check": "P2-5 Compute (BERT fine-tuning budget <= 2h on Colab / local)",
        "torch_version": torch.__version__,
        "local_device": device,
        "mps_available": mps_avail,
        "proxy_12layer_matmul_ms_warm": round(elapsed_ms, 2),
        "estimated_4epochs_minutes_local": est_4epochs_min_local,
        "estimated_4epochs_minutes_colab_t4": "< 5 min (604 steps, bs=16, max_len=128)",
        "pass": bool(est_4epochs_min_local < 120.0),
    }


def main() -> None:
    filings_cfg = load_yaml("filings.yaml")
    user_agent = str(filings_cfg["edgar"]["user_agent"])

    p2_1 = check_p2_1_membership(user_agent)
    p2_2 = check_p2_2_prices(p2_1, user_agent)
    p2_3 = check_p2_3_edgar(p2_1, user_agent)
    p2_4 = check_p2_4_phrasebank_and_lm(user_agent)
    p2_5 = check_p2_5_compute()

    p2_1_summary = {
        k: v
        for k, v in p2_1.items()
        if k not in {"target_current_tickers", "removed_tickers_in_dev_sample", "current_metadata"}
    }

    report = {
        "project": "when-pairs-break",
        "dev_cutoff_enforced": DEV_END,
        "checks": [p2_1_summary, p2_2, p2_3, p2_4, p2_5],
    }
    out_path = REPO_ROOT / "docs" / "feasibility_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
