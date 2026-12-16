"""Unit tests for EDGAR item parsing, dedup/merge, sentence filter, cutoff, blind sampling."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from whenpairs.data.edgar import (
    RateLimitedSECSession,
    deduplicate_and_merge_same_day_filings,
    extract_clean_text_from_html,
    fetch_company_8k_index,
    filter_amendments_when_original_exists,
    find_exhibit_99_1_docs,
    parse_item_codes,
)
from whenpairs.nlp.sentences import (
    assign_item_stratum,
    extract_eligible_sentences,
    is_eligible_sentence,
    sample_blind_domain_set,
)


def test_parse_items_ex99_discovery_and_amendment_rule() -> None:
    """Verify comma-string item parsing, Exhibit 99.1 matching, and 8-K/A exclusion rule."""
    assert parse_item_codes("5.02, 2.02, 9.01") == ["2.02", "5.02", "9.01"]
    assert parse_item_codes(["1.03", "8.01", "1.03"]) == ["1.03", "8.01"]
    assert parse_item_codes("") == []

    idx_json = {
        "directory": {
            "item": [
                {"name": "aep-20210722.htm"},
                {"name": "ex99-1.htm"},
                {"name": "ex99-2.htm"},
                {"name": "exhibit99_1.pdf"},
                {"name": "logo.jpg"},
            ]
        }
    }
    assert find_exhibit_99_1_docs(idx_json, primary_doc="aep-20210722.htm") == ["ex99-1.htm"]

    rows = [
        {
            "accession_number": "1",
            "form": "8-K",
            "filing_date": "2020-03-10",
            "report_date": "2020-03-09",
            "eligible_items": ["5.02"],
        },
        # Amendment for same report_date & item -> MUST BE EXCLUDED
        {
            "accession_number": "2",
            "form": "8-K/A",
            "filing_date": "2020-03-15",
            "report_date": "2020-03-09",
            "eligible_items": ["5.02"],
        },
        # Orphan amendment with no original -> MUST BE KEPT
        {
            "accession_number": "3",
            "form": "8-K/A",
            "filing_date": "2020-08-01",
            "report_date": "2020-07-30",
            "eligible_items": ["2.06"],
        },
    ]
    kept = filter_amendments_when_original_exists(rows)
    assert [r["accession_number"] for r in kept] == ["1", "3"]


def test_deduplicate_and_merge_same_day_filings() -> None:
    """Exact duplicate text hashes are dropped; distinct same-day filings merge into one event."""
    df = pd.DataFrame(
        [
            {
                "cik": "0000004904",
                "ticker": "AEP",
                "sector": "Utilities",
                "accession_number": "A1",
                "form": "8-K",
                "filing_date": "2020-05-01",
                "acceptance_et": "2020-05-01T08:00:00-04:00",
                "usable_open_date": "2020-05-01",
                "eligible_items": "2.02",
                "ex99_1_docs": "ex99_1.htm",
                "body_text": "Revenue rose strongly.",
                "ex99_1_text": "Press release text.",
            },
            # Exact duplicate of A1 -> dropped
            {
                "cik": "0000004904",
                "ticker": "AEP",
                "sector": "Utilities",
                "accession_number": "A2",
                "form": "8-K",
                "filing_date": "2020-05-01",
                "acceptance_et": "2020-05-01T08:05:00-04:00",
                "usable_open_date": "2020-05-01",
                "eligible_items": "2.02",
                "ex99_1_docs": "ex99_1.htm",
                "body_text": "Revenue rose strongly.",
                "ex99_1_text": "Press release text.",
            },
            # Distinct same-day filing -> merged into single event
            {
                "cik": "0000004904",
                "ticker": "AEP",
                "sector": "Utilities",
                "accession_number": "A3",
                "form": "8-K",
                "filing_date": "2020-05-01",
                "acceptance_et": "2020-05-01T08:30:00-04:00",
                "usable_open_date": "2020-05-01",
                "eligible_items": "5.02",
                "ex99_1_docs": "",
                "body_text": "Chief Financial Officer resigned effective immediately.",
                "ex99_1_text": "",
            },
        ]
    )
    out = deduplicate_and_merge_same_day_filings(df)
    assert len(out) == 1
    row = out.iloc[0]
    assert int(row["n_filings_merged"]) == 2
    assert row["accession_numbers"] == "A1|A3"
    assert row["eligible_items"] == "2.02,5.02"
    assert "Chief Financial Officer resigned" in row["body_text"]


def test_html_cleaning_and_sentence_eligibility_rules() -> None:
    """Verify word-count bounds, table rejection, header/signature and safe-harbour exclusion."""
    raw_html = """
    <html><body>
      <script>var x = 1;</script>
      <p>FORM 8-K CURRENT REPORT</p>
      <p>Commission File Number 001-03525</p>
      <p>2020  2019  $1,234  $987  +25.0%  $4.12  $3.88</p>
      <p>Loan processing expenses 63 59 56 27.3 12.5</p>
      <p>Operating Statistics (Duke Energy Ohio - Natural Gas)</p>
      <p>Too short.</p>
      <p>On March 14, 2020, Acme Corp. recorded a $450 million pre-tax impairment
      charge on its coal generation assets following adverse regulatory rulings in Ohio.</p>
      <p>You should not place undue reliance on these statements, including the risk factors
      set forth in our most recent Annual Report on Form 10-K.</p>
      <p>This release contains forward-looking statements within the meaning of the
      Private Securities Litigation Reform Act of 1995 and actual results could differ
      materially.</p>
      <p>SIGNATURES</p>
      <p>Pursuant to the requirements of the Securities Exchange Act of 1934, the
      registrant has duly caused this report to be signed on its behalf.</p>
    </body></html>
    """
    cleaned = extract_clean_text_from_html(raw_html)
    sents = extract_eligible_sentences(cleaned)
    assert len(sents) == 1
    assert "Acme Corp. recorded a $450 million pre-tax impairment charge" in sents[0]


def test_exhibit_index_fragments_safe_harbour_and_bullet_digit_guards() -> None:
    """Verify exhibit-index, fragment, and safe-harbour rejection plus bullet/digit retention."""
    # MUST BE KEPT (leading bullet stripped; numeric prose start allowed; $ start allowed)
    kept_cases = [
        "• The Texas Utility Commission decisions regarding stranded costs were upheld.",
        "- The Board of Directors approved a 10 percent increase in the quarterly dividend.",
        "15 percent of generation capacity was retired following the environmental consent decree.",
        "3.5 percent of utility generation capacity was retired during the third quarter.",
        "$450 million in pre-tax restructuring charges will be recorded during the fourth quarter.",
        '"We remain committed to maintaining strong capital ratios throughout the economic cycle."',
    ]
    for s in kept_cases:
        assert is_eligible_sentence(s) is True, f"Should be KEPT: {s}"

    # Verify bullet is actually stripped in extract_eligible_sentences output
    extracted = extract_eligible_sentences(kept_cases[0])
    assert extracted == [
        "The Texas Utility Commission decisions regarding stranded costs were upheld."
    ]

    # MUST BE REJECTED (exhibit-index rows, standalone titles, fragments, safe-harbour)
    rejected_cases = [
        # Exhibit-index numbering & document titles
        "99.1 Press release, issued by the Company, dated January 16, 2018.",
        "4.2 Junior Subordinated Indenture, dated March 1, 2008, between the Company and Trustee.",
        (
            "4.4 Form of Global Note for the 2.375% Senior Notes due 2029 "
            "(included as Exhibit A in Exhibit 4.3)."
        ),
        (
            "Second Supplemental Indenture, dated as of January 11, 2011, among "
            "Dr Pepper Snapple Group, Inc., and Wells Fargo Bank, N.A., as trustee."
        ),
        (
            "2.900% Senior Note due 2016 (in global form), dated January 11, 2011, "
            "in the principal amount of $500 million."
        ),
        (
            "Press Release issued November 2, 2011 regarding CenterPoint Energy, "
            "Inc.’s third quarter 2011 earnings."
        ),
        (
            "8-K 1 shirleyretirement.htm ED SHIRLEY RETIREMENT ANNOUNCEMENT "
            "Document Created using EDGARizer 5.3.1.0 Copyright 1995 - 2011 Thomson Reuters."
        ),
        # Lowercase / clause-marker / unbalanced-quote / trailing-abbr fragments
        (
            "a forward sale agreement with Morgan Stanley relating to "
            "8,138,351 shares of common stock."
        ),
        "(xiii) request, directly or indirectly, any amendment or waiver of the foregoing.",
        'Reynolds") in Escambia County, and J. Brown, an Engle progeny case against R.J.',
        "Waterpik is nimble and asset light and should be an excellent fit.”",
        "Potential earnings adjusted mechanism incentives for energy efficiency of up to Yr.",
        # Extended safe-harbour & generic uncertainty boilerplate
        (
            "Edison International based these forward-looking statements on their "
            "current expectations about future events."
        ),
        (
            "The factors that could cause actual results to differ materially "
            "include regulatory rulings."
        ),
        (
            "The extent to which the coronavirus impacts our results will depend "
            "on future developments, which are highly uncertain and cannot be predicted."
        ),
    ]
    for s in rejected_cases:
        assert is_eligible_sentence(s) is False, f"Should be REJECTED: {s}"


def test_blind_domain_sampling_shuffled_exact_ipw_and_cutoff(tmp_path: Path) -> None:
    """Blind CSV has 3 columns, shuffled strata, exact IPW sum == N_pop; cutoff blocks 2022."""
    # Build synthetic 5-stratum population of 500 distinct sentences
    strata_items = [
        ("distress_restructure_nonreliance", "2.06", 40),
        ("material_agreements", "1.01", 80),
        ("officer_director_changes", "5.02", 100),
        ("earnings_results", "2.02", 130),
        ("other_events", "8.01", 150),
    ]
    rows = []
    idx = 0
    for _st_name, item, count in strata_items:
        for j in range(count):
            idx += 1
            rows.append(
                {
                    "event_id": f"EV_{idx}",
                    "ticker": f"T{j % 5}",
                    "cik": "0000000001",
                    "sector": "Utilities",
                    "filing_date": "2018-06-01",
                    "usable_open_date": "2018-06-01",
                    "accession_numbers": f"ACC_{idx}",
                    "eligible_items": item,
                    "source_part": "body",
                    "sentence": (
                        f"Company T{j % 5} announced material event number {idx} "
                        "affecting quarterly operating cash flow."
                    ),
                }
            )
    pop_df = pd.DataFrame(rows)
    assert (
        assign_item_stratum(
            "2.06,8.01",
            [
                {
                    "name": "distress_restructure_nonreliance",
                    "items": ["1.03", "2.05", "2.06", "4.02"],
                },
                {"name": "other_events", "items": ["8.01"]},
            ],
        )
        == "distress_restructure_nonreliance"
    )

    blind_df, key_df = sample_blind_domain_set(pop_df)
    assert list(blind_df.columns) == ["sentence_id", "sentence", "label"]
    assert len(blind_df) == 180
    assert (blind_df["label"] == "").all()
    assert blind_df["sentence_id"].iloc[0] == "S001"
    assert blind_df["sentence_id"].iloc[-1] == "S180"

    # Exact Horvitz-Thompson IPW sum equals total population N = 500
    assert math.isclose(float(key_df["ipw_weight"].sum()), float(len(pop_df)), rel_tol=1e-12)
    # Row order must be shuffled (first 36 rows must NOT all come from a single stratum)
    assert key_df["stratum"].iloc[:36].nunique() > 1

    # Cutoff enforcement in fetch_company_8k_index
    sess = RateLimitedSECSession(user_agent="Test User test@example.com", cache_dir=tmp_path)
    cal = pd.bdate_range("2021-01-04", "2021-12-31")
    with pytest.raises(ValueError, match="exceeds development cut-off"):
        fetch_company_8k_index(
            cik="0000004904",
            ticker="AEP",
            sector="Utilities",
            session=sess,
            spy_calendar=cal,
            end_date="2022-01-15",
            allow_heldout=False,
        )
