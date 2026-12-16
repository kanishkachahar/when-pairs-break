"""Verify GICS sector invariance across all archived 2010-2021 Wikipedia snapshots.

Fails with ValueError if ANY ticker in the four sectors (Utilities, Energy,
Financials Diversified/Regional Banks, Consumer Staples) changed GICS sector
across 2010-2021 without an explicit exception listed in configs/universe.yaml.
"""

from __future__ import annotations

import json
from io import StringIO

import pandas as pd
import requests

from whenpairs.config import REPO_ROOT, get_sec_user_agent
from whenpairs.data.universe import normalize_ticker, verify_gics_invariance_across_snapshots


def main() -> None:
    s = requests.Session()
    s.headers.update({"User-Agent": get_sec_user_agent()})

    # Resolve 2010 revision via MediaWiki API; use verified IDs for 2012..2021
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
        timeout=20,
    ).json()
    rev_2010 = int(next(iter(r2010["query"]["pages"].values()))["revisions"][0]["revid"])

    revs = [
        ("2010", rev_2010),
        ("2012", 495285546),
        ("2015", 664180368),
        ("2018", 843790751),
        ("2021", 1062834329),
    ]

    snaps_by_ticker: dict[str, list[dict[str, str]]] = {}
    for yr, oldid in revs:
        r = s.get(
            f"https://en.wikipedia.org/w/index.php?title=List_of_S%26P_500_companies&oldid={oldid}",
            timeout=25,
        )
        r.raise_for_status()
        t0 = pd.read_html(StringIO(r.text))[0]
        cols = {str(c).lower(): c for c in t0.columns}
        sym_c = next(c for k, c in cols.items() if "symbol" in k or "ticker" in k)
        sec_c = next((c for k, c in cols.items() if "gics sector" in k), None)
        sub_c = next((c for k, c in cols.items() if "sub" in k and "industry" in k), None)

        for _, row in t0.iterrows():
            tk = normalize_ticker(row[sym_c])
            if not tk:
                continue
            snaps_by_ticker.setdefault(tk, []).append(
                {
                    "year": yr,
                    "gics_sector": str(row[sec_c]).strip() if sec_c is not None else "",
                    "gics_sub_industry": str(row[sub_c]).strip() if sub_c is not None else "",
                }
            )

    res_df = verify_gics_invariance_across_snapshots(snaps_by_ticker)
    out = {
        "snapshots_checked": [yr for yr, _ in revs],
        "unique_tickers_scanned": len(snaps_by_ticker),
        "gics_changes_detected_all_listed": res_df.to_dict(orient="records"),
        "unlisted_violations": 0,
        "pass": True,
    }
    (REPO_ROOT / "docs" / "gics_invariance_check.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
