"""Full entity-level classification audit for the 3 active sectors.

Cross-checks every entity in Utilities, Financials_Banks, and Consumer_Staples against
archived 2010-2021 Wikipedia S&P 500 GICS tables (GICS Sector + GICS Sub-Industry) and
flags any non-target GICS sector/sub-industry or non-removed SIC-fallback entry.
"""

from __future__ import annotations

from io import StringIO

import pandas as pd
import requests

from whenpairs.config import REPO_ROOT, get_sec_user_agent
from whenpairs.data.universe import load_active_sectors, normalize_ticker


def main() -> None:
    active_sectors = load_active_sectors()
    audit_df = pd.read_csv(REPO_ROOT / "docs" / "p2_2_clean_audit_tickers.csv", dtype=str).fillna(
        ""
    )
    active_df = audit_df[audit_df["sector"].isin(active_sectors)].copy()

    s = requests.Session()
    s.headers.update({"User-Agent": get_sec_user_agent()})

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

    wiki_records: dict[str, list[tuple[str, str, str]]] = {}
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
            g_sec = str(row[sec_c]).strip() if sec_c is not None else ""
            g_sub = str(row[sub_c]).strip() if sub_c is not None else ""
            wiki_records.setdefault(tk, []).append((yr, g_sec, g_sub))

    out_rows: list[dict[str, str]] = []
    flagged: list[dict[str, str]] = []

    target_bank_subs = {"Diversified Banks", "Regional Banks"}
    for _, row in active_df.sort_values(["sector", "ticker"]).iterrows():
        tk = normalize_ticker(row["ticker"])
        sec = str(row["sector"])
        csrc = str(row["classification_source"])
        rem = str(row["removed_in_dev"])
        snaps = wiki_records.get(tk, [])
        gics_secs = sorted({x[1] for x in snaps if x[1]})
        gics_subs = sorted({x[2] for x in snaps if x[2]})
        yrs = ",".join(x[0] for x in snaps)

        flag_reasons: list[str] = []
        if csrc == "sec_sic_removed" and rem != "yes":
            flag_reasons.append("non_removed_sic_fallback")
        if sec == "Utilities" and gics_secs and "Utilities" not in gics_secs:
            flag_reasons.append(f"non_utility_gics:{gics_secs}")
        if sec == "Consumer_Staples" and gics_secs and "Consumer Staples" not in gics_secs:
            flag_reasons.append(f"non_staples_gics:{gics_secs}")
        if sec == "Financials_Banks":
            if gics_secs and "Financials" not in gics_secs:
                flag_reasons.append(f"non_financials_gics:{gics_secs}")
            if gics_subs and not (set(gics_subs) & target_bank_subs):
                flag_reasons.append(f"non_bank_sub_industry:{gics_subs}")
            elif gics_subs and (set(gics_subs) - target_bank_subs):
                flag_reasons.append(f"mixed_sub_industry:{gics_subs}")

        rec = {
            "sector": sec,
            "ticker": tk,
            "company_name": str(row["company_name"]),
            "classification_source": csrc,
            "removed_in_dev": rem,
            "sic_code": str(row["sic_code"]),
            "archived_gics_sectors": " | ".join(gics_secs) if gics_secs else "(none_in_5_snaps)",
            "archived_gics_sub_industries": " | ".join(gics_subs)
            if gics_subs
            else "(none_in_5_snaps)",
            "snapshot_years": yrs,
            "status": str(row["status"]),
            "flag": "; ".join(flag_reasons),
        }
        out_rows.append(rec)
        if flag_reasons:
            flagged.append(rec)

    out_df = pd.DataFrame(out_rows)
    out_path = REPO_ROOT / "docs" / "active_sectors_classification_audit.csv"
    out_df.to_csv(out_path, index=False)

    print(f"Audited {len(out_df)} entities across {active_sectors}.")
    print(f"Flagged {len(flagged)} entities:\n")
    if flagged:
        print(pd.DataFrame(flagged).to_string(index=False))
    print("\n--- Entities with no match in the 5 sampled Wiki snapshots (check manually) ---")
    no_snap = out_df[out_df["archived_gics_sectors"] == "(none_in_5_snaps)"]
    print(
        no_snap[
            [
                "sector",
                "ticker",
                "company_name",
                "classification_source",
                "sic_code",
                "removed_in_dev",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
