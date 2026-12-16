"""Unit tests for the held-out freeze guard, attempt log, Wikipedia patch, and entrants."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd
import pytest

from whenpairs.config import REPO_ROOT
from whenpairs.data.universe import EntityRecord


def _load_script_module(name: str, rel_path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _init_temp_git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    for sub in ("src", "configs", "scripts", "docs"):
        (repo / sub).mkdir()
    (repo / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "configs" / "c.yaml").write_text("k: 1\n", encoding="utf-8")
    (repo / "scripts" / "s.py").write_text("y = 2\n", encoding="utf-8")

    subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.name", "Test User"], cwd=str(repo), check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=str(repo),
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "add", "."], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "initial"], cwd=str(repo), check=True, capture_output=True
    )
    return repo


def test_verify_freeze_tag_attempt_log_and_one_shot_guards(tmp_path: Path) -> None:
    """Enforces freeze tag, HEAD==tag, clean tree, attempt log + resume flag, and one-shot."""
    ho_mod = _load_script_module("run_heldout_testmod", "scripts/run_heldout.py")
    repo = _init_temp_git_repo(tmp_path)
    summary_p = repo / "docs" / "heldout" / "heldout_summary.json"
    attempts_p = repo / "docs" / "heldout" / "heldout_attempts.json"

    # 1) Refuses when freeze tag does not exist
    with pytest.raises(RuntimeError, match="does not exist"):
        ho_mod.verify_freeze_tag_and_one_shot(
            repo_root=repo,
            tag_name="p2-heldout-frozen",
            heldout_summary_path=summary_p,
            attempts_log_path=attempts_p,
        )

    # Create annotated freeze tag on initial commit
    subprocess.run(
        ["git", "tag", "-a", "p2-heldout-frozen", "-m", "freeze"],
        cwd=str(repo),
        check=True,
        capture_output=True,
    )

    # 2) Refuses when src/ has uncommitted edits
    (repo / "src" / "a.py").write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Uncommitted changes"):
        ho_mod.verify_freeze_tag_and_one_shot(
            repo_root=repo,
            tag_name="p2-heldout-frozen",
            heldout_summary_path=summary_p,
            attempts_log_path=attempts_p,
        )
    (repo / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")

    # 3) First clean run passes and writes heldout_attempts.json immediately
    info1 = ho_mod.verify_freeze_tag_and_one_shot(
        repo_root=repo,
        tag_name="p2-heldout-frozen",
        heldout_summary_path=summary_p,
        attempts_log_path=attempts_p,
    )
    assert info1["freeze_tag"] == "p2-heldout-frozen"
    assert info1["tag_commit"] == info1["head_commit"]
    assert info1["attempt_id"] == 1
    assert info1["is_resume_after_crash"] is False
    assert attempts_p.exists()

    # 4) Second run without --resume-after-crash is REFUSED when attempts log exists
    with pytest.raises(RuntimeError, match="--resume-after-crash"):
        ho_mod.verify_freeze_tag_and_one_shot(
            repo_root=repo,
            tag_name="p2-heldout-frozen",
            heldout_summary_path=summary_p,
            attempts_log_path=attempts_p,
        )

    # 5) Explicit --resume-after-crash succeeds and appends reason to heldout_attempts.json
    info2 = ho_mod.verify_freeze_tag_and_one_shot(
        repo_root=repo,
        tag_name="p2-heldout-frozen",
        heldout_summary_path=summary_p,
        attempts_log_path=attempts_p,
        resume_after_crash_reason="SEC EDGAR socket timeout on attempt 1",
    )
    assert info2["attempt_id"] == 2
    assert info2["is_resume_after_crash"] is True
    log_data = json.loads(attempts_p.read_text(encoding="utf-8"))
    assert len(log_data["attempts"]) == 2
    assert log_data["attempts"][1]["resume_reason"] == "SEC EDGAR socket timeout on attempt 1"

    # 6) Refuses when HEAD moves past freeze tag commit
    (repo / "docs" / "note.txt").write_text("extra\n", encoding="utf-8")
    subprocess.run(["git", "add", "docs/note.txt"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "drift"], cwd=str(repo), check=True, capture_output=True)
    with pytest.raises(RuntimeError, match="does not match freeze tag"):
        ho_mod.verify_freeze_tag_and_one_shot(
            repo_root=repo,
            tag_name="p2-heldout-frozen",
            heldout_summary_path=summary_p,
            attempts_log_path=attempts_p,
            resume_after_crash_reason="should still fail on commit drift",
        )

    # 7) ALWAYS refuses when heldout_summary.json exists (even with --resume-after-crash)
    summary_p.parent.mkdir(parents=True, exist_ok=True)
    summary_p.write_text('{"done": true}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="already exists"):
        ho_mod.verify_freeze_tag_and_one_shot(
            repo_root=repo,
            tag_name="p2-heldout-frozen",
            heldout_summary_path=summary_p,
            attempts_log_path=attempts_p,
            resume_after_crash_reason="cannot override completed run",
        )


def test_patch_membership_gap_fails_loudly_and_parses_valid_html(tmp_path: Path) -> None:
    """Wikipedia gap patch fails loudly on missing/malformed HTML and applies valid changes."""
    ho_mod = _load_script_module("run_heldout_patchmod", "scripts/run_heldout.py")
    raw_csv = tmp_path / "hist.csv"
    raw_csv.write_text('date,tickers\n2026-08-18,"AEP,XOM,OLD1"\n', encoding="utf-8")
    log_md = tmp_path / "patch.md"

    # 1) Fails loudly when HTML has no second Changes table (never silently carries snapshot)
    bad_html = (
        "<html><body><table><tr><th>Symbol</th></tr><tr><td>AEP</td></tr></table></body></html>"
    )
    with pytest.raises(RuntimeError, match="Changes table"):
        ho_mod.patch_membership_gap_from_wikipedia(
            raw_hist_csv=raw_csv,
            heldout_end="2026-11-30",
            patch_log_path=log_md,
            html_text=bad_html,
        )

    # 2) Parses valid two-table HTML cleanly and applies only changes in (2026-08-18, 2026-11-30]
    good_html = """
    <html><body>
      <table>
        <thead><tr>
          <th>Symbol</th><th>Security</th><th>GICS Sector</th><th>GICS Sub-Industry</th>
        </tr></thead>
        <tbody>
          <tr>
            <td>AEP</td><td>American Electric Power</td>
            <td>Utilities</td><td>Electric Utilities</td>
          </tr>
          <tr>
            <td>NEW1</td><td>New Util Corp</td>
            <td>Utilities</td><td>Electric Utilities</td>
          </tr>
        </tbody>
      </table>
      <table>
        <thead><tr>
          <th>Date</th><th>Added Ticker</th><th>Added Security</th>
          <th>Removed Ticker</th><th>Removed Security</th>
        </tr></thead>
        <tbody>
          <tr>
            <td>September 22, 2026</td><td>NEW1</td><td>New Util Corp</td>
            <td>OLD1</td><td>Old Corp</td>
          </tr>
          <tr>
            <td>December 5, 2026</td><td>AFTER1</td><td>After Cutoff</td>
            <td>AEP</td><td>AEP</td>
          </tr>
        </tbody>
      </table>
    </body></html>
    """
    snaps, _ = ho_mod.patch_membership_gap_from_wikipedia(
        raw_hist_csv=raw_csv,
        heldout_end="2026-11-30",
        patch_log_path=log_md,
        html_text=good_html,
    )
    assert len(snaps) == 2
    latest_members = set(str(snaps.iloc[-1]["tickers"]).split(","))
    assert latest_members == {"AEP", "NEW1", "XOM"}  # OLD1 removed, NEW1 added, AFTER1 ignored
    assert "NEW1" in log_md.read_text(encoding="utf-8")


def test_wikipedia_parser_handles_navbox_before_changes_and_two_level_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fetches constituents & changes from separate URLs, skipping navboxes & 2-level headers."""
    ho_mod = _load_script_module("run_heldout_wikinav", "scripts/run_heldout.py")
    raw_csv = tmp_path / "hist.csv"
    raw_csv.write_text('date,tickers\n2026-08-18,"AEP,OLD1,XOM"\n', encoding="utf-8")

    # Separate constituents (navbox + id="constituents") and changes (navbox + id="changes") pages
    const_html_ids = """
    <html><body>
      <table>
        <tr><th>vteS&amp;P 500 companies</th><th>vteS&amp;P 500 companies</th></tr>
        <tr><td>Navbox row</td><td>Links</td></tr>
      </table>
      <table id="constituents">
        <thead><tr>
          <th>Symbol</th><th>Security</th><th>GICS Sector</th><th>GICS Sub-Industry</th>
        </tr></thead>
        <tbody>
          <tr>
            <td>AEP</td><td>American Electric Power</td>
            <td>Utilities</td><td>Electric Utilities</td>
          </tr>
          <tr><td>NEW1</td><td>New Util Corp</td><td>Utilities</td><td>Electric Utilities</td></tr>
        </tbody>
      </table>
    </body></html>
    """
    changes_html_ids = """
    <html><body>
      <table>
        <tr><th>vteS&amp;P 500 companies</th><th>vteS&amp;P 500 companies.1</th></tr>
        <tr><td>Mid-page navbox</td><td>Links</td></tr>
      </table>
      <table id="changes">
        <thead>
          <tr>
            <th rowspan="2">Effective Date</th>
            <th colspan="2">Added</th>
            <th colspan="2">Removed</th>
            <th rowspan="2">Reason</th>
          </tr>
          <tr>
            <th>Ticker</th><th>Security</th><th>Ticker</th><th>Security</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>September 22, 2026</td><td>NEW1</td><td>New Util Corp</td>
            <td>OLD1</td><td>Old Corp</td><td>Market cap change</td>
          </tr>
        </tbody>
      </table>
    </body></html>
    """

    fetched_urls: list[str] = []

    def _mock_fetch_split(url: str = ho_mod.WIKIPEDIA_SP500_URL, **_kw: Any) -> str:
        fetched_urls.append(url)
        if url == ho_mod.WIKIPEDIA_SP500_CHANGES_URL:
            return changes_html_ids
        assert url == ho_mod.WIKIPEDIA_SP500_URL
        return const_html_ids

    monkeypatch.setattr(ho_mod, "_fetch_wikipedia_sp500_html", _mock_fetch_split)
    patch_md = tmp_path / "patch_ids.md"
    snaps, const_out = ho_mod.patch_membership_gap_from_wikipedia(
        raw_hist_csv=raw_csv,
        heldout_end="2026-11-30",
        patch_log_path=patch_md,
    )
    assert fetched_urls == [ho_mod.WIKIPEDIA_SP500_URL, ho_mod.WIKIPEDIA_SP500_CHANGES_URL]
    gics_map = ho_mod.parse_wikipedia_gics_map(const_out)
    assert set(gics_map.keys()) == {"AEP", "NEW1"}
    assert gics_map["NEW1"]["gics_sector"] == "Utilities"
    assert len(snaps) == 2
    assert set(str(snaps.iloc[-1]["tickers"]).split(",")) == {"AEP", "NEW1", "XOM"}
    log_txt = patch_md.read_text(encoding="utf-8")
    assert ho_mod.WIKIPEDIA_SP500_URL in log_txt
    assert ho_mod.WIKIPEDIA_SP500_CHANGES_URL in log_txt

    # Same split pages WITHOUT id attributes -> column-header fallback still skips navboxes
    const_no_id = const_html_ids.replace(' id="constituents"', "")
    changes_no_id = changes_html_ids.replace(' id="changes"', "")
    gics_map_fb = ho_mod.parse_wikipedia_gics_map(const_no_id)
    assert set(gics_map_fb.keys()) == {"AEP", "NEW1"}
    snaps_fb, _ = ho_mod.patch_membership_gap_from_wikipedia(
        raw_hist_csv=raw_csv,
        heldout_end="2026-11-30",
        patch_log_path=tmp_path / "patch_fb.md",
        html_text=const_no_id,
        changes_html_text=changes_no_id,
    )
    assert len(snaps_fb) == 2
    assert set(str(snaps_fb.iloc[-1]["tickers"]).split(",")) == {"AEP", "NEW1", "XOM"}


def test_classify_heldout_entrants_handles_new_and_recycled_cik(tmp_path: Path) -> None:
    """Held-out entrants (KVUE, SIC fallback, recycled CEG new CIK) are classified metadata-only."""
    ho_mod = _load_script_module("run_heldout_entmod", "scripts/run_heldout.py")

    # Dev entity table contains AEP (active) and OLD CEG (acquired 2012, recycled, no query ticker)
    dev_table = {
        "AEP": EntityRecord(
            "AEP",
            "AEP",
            "0000004904",
            "American Electric Power",
            "Utilities",
            "AEP",
            False,
            "1996-01-01",
            "2010-01-01",
            "2021-12-31",
            "",
        ),
        "CEG": EntityRecord(
            "CEG",
            "CEG",
            "0001004440",
            "Constellation Energy Group (Old)",
            "Utilities",
            "",
            True,
            "1996-01-01",
            "2010-01-01",
            "2012-03-12",
            "2012-03-12",
        ),
    }

    # Held-out snapshots include AEP, new CEG (2022), KVUE (2023), UTILX (SIC), PLTR (IT)
    pit_snaps = pd.DataFrame(
        [
            {"date": pd.Timestamp("2022-02-02"), "tickers": "AEP,CEG,UTILX"},
            {"date": pd.Timestamp("2023-08-25"), "tickers": "AEP,CEG,KVUE,PLTR"},
        ]
    )
    wiki_gics = {
        "CEG": {
            "company_name": "Constellation Energy",
            "gics_sector": "Utilities",
            "gics_sub_industry": "Electric Utilities",
        },
        "KVUE": {
            "company_name": "Kenvue",
            "gics_sector": "Consumer Staples",
            "gics_sub_industry": "Personal Care Products",
        },
        "PLTR": {
            "company_name": "Palantir Technologies",
            "gics_sector": "Information Technology",
            "gics_sub_industry": "Application Software",
        },
    }
    sec_ciks = {
        "CEG": {"cik": "0001868275", "company_name": "Constellation Energy Corp"},
        "KVUE": {"cik": "0001944048", "company_name": "Kenvue Inc."},
        "UTILX": {"cik": "0001999999", "company_name": "Regional Power Co"},
        "PLTR": {"cik": "0001321655", "company_name": "Palantir Technologies Inc."},
    }

    def _fake_sub(cik10: str) -> dict[str, Any]:
        subs: dict[str, dict[str, Any]] = {
            "0001868275": {
                "name": "Constellation Energy Corp",
                "sic": "4911",
                "filings": {"recent": {"filingDate": ["2022-01-18", "2022-02-02"]}},
            },
            "0001944048": {
                "name": "Kenvue Inc.",
                "sic": "2844",
                "filings": {"recent": {"filingDate": ["2023-05-04", "2023-08-25"]}},
            },
            "0001999999": {
                "name": "Regional Power Co",
                "sic": "4911",
                "filings": {"recent": {"filingDate": ["2015-01-01"]}},
            },
        }
        return subs[cik10]

    log_csv = tmp_path / "heldout_entrants.csv"
    merged, entrants_df = ho_mod.classify_heldout_entrants(
        pit_snapshots=pit_snaps,
        dev_entity_table=dev_table,
        heldout_start="2022-01-01",
        heldout_end="2026-11-30",
        active_sectors=["Utilities", "Financials_Banks", "Consumer_Staples"],
        wiki_gics_map=wiki_gics,
        sec_cik_map=sec_ciks,
        sec_submissions_fetcher=_fake_sub,
        entrants_log_path=log_csv,
    )

    assert log_csv.exists()
    # CEG updated to new spin-off CIK & active query ticker
    assert merged["CEG"].cik == "0001868275"
    assert merged["CEG"].price_query_ticker == "CEG"
    assert merged["CEG"].is_recycled is False
    assert merged["CEG"].earliest_edgar_filing == "2022-01-18"
    # KVUE added via Wikipedia GICS
    assert merged["KVUE"].sector == "Consumer_Staples"
    assert merged["KVUE"].earliest_edgar_filing == "2023-05-04"
    # UTILX added via SEC SIC fallback (4911 -> Utilities)
    assert merged["UTILX"].sector == "Utilities"
    # PLTR classified as IT and NOT added to active entity table
    assert "PLTR" not in merged

    by_tk = entrants_df.set_index("ticker")
    assert by_tk.loc["CEG", "entrant_type"] == "recycled_ticker_new_cik"
    assert bool(by_tk.loc["CEG", "included_in_active_3_sectors"]) is True
    assert bool(by_tk.loc["KVUE", "included_in_active_3_sectors"]) is True
    assert by_tk.loc["UTILX", "classification_source"] == "sec_sic_fallback"
    assert bool(by_tk.loc["PLTR", "included_in_active_3_sectors"]) is False


def test_verify_manifest_hashes_passes_and_detects_tampering(tmp_path: Path) -> None:
    """run_dev.verify_manifest_hashes verifies valid hashes and raises on any byte change."""
    dev_mod = _load_script_module("run_dev_testmod", "scripts/run_dev.py")
    data_f = tmp_path / "data" / "sample.csv"
    data_f.parent.mkdir(parents=True)
    content = b"a,b\n1,2\n"
    data_f.write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()

    mf = tmp_path / "data" / "TEST_MANIFEST.sha256"
    mf.write_text(f"# header\n{digest}  data/sample.csv  1\n", encoding="utf-8")

    assert dev_mod.verify_manifest_hashes(mf, repo_root=tmp_path) == 1

    data_f.write_bytes(b"a,b\n1,3\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        dev_mod.verify_manifest_hashes(mf, repo_root=tmp_path)


def test_verify_model_checkpoint_hash_passes_and_blocks_tamper(tmp_path: Path) -> None:
    """verify_model_checkpoint_hash passes on frozen hash and raises on any byte tamper."""
    ho_mod = _load_script_module("run_heldout_ckptmod", "scripts/run_heldout.py")
    ckpt = tmp_path / "m2_bert_best.pt"
    ckpt.write_bytes(b"frozen_weights_payload_v1")
    digest = hashlib.sha256(b"frozen_weights_payload_v1").hexdigest()

    mf = tmp_path / "NLP_MANIFEST.sha256"
    mf.write_text(f"# header\n{digest}  data/models/m2_bert_best.pt  bytes=25\n", encoding="utf-8")

    assert ho_mod.verify_model_checkpoint_hash(ckpt, manifest_path=mf) == digest

    # 1-byte tamper must raise ValueError
    ckpt.write_bytes(b"frozen_weights_payload_v2")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ho_mod.verify_model_checkpoint_hash(ckpt, manifest_path=mf)

    # Also verify real local frozen checkpoint + all 3 real manifests if present on disk
    real_ckpt = REPO_ROOT / "data" / "models" / "m2_bert_best.pt"
    if real_ckpt.exists():
        dev_mod = _load_script_module("run_dev_realmf", "scripts/run_dev.py")
        ho_mod.verify_model_checkpoint_hash(real_ckpt)
        for mf_rel in (
            "data/MANIFEST.sha256",
            "data/EDGAR_MANIFEST.sha256",
            "data/NLP_MANIFEST.sha256",
        ):
            assert dev_mod.verify_manifest_hashes(REPO_ROOT / mf_rel) >= 5


def test_heldout_price_download_retries_logs_and_fails_on_unexpected_error(tmp_path: Path) -> None:
    """Price downloader retries transient errors, permits expected missing, and fails on error."""
    ho_mod = _load_script_module("run_heldout_dlmod", "scripts/run_heldout.py")
    cal = pd.bdate_range("2022-01-03", periods=30)
    ok_df = pd.DataFrame({"Open": 100.0, "Close": 101.0}, index=cal)
    attempts: dict[str, int] = {}

    def _dl_recovers(sym: str, _st: str, _en: str) -> pd.DataFrame:
        attempts[sym] = attempts.get(sym, 0) + 1
        if sym == "SPY":
            return ok_df
        if sym == "AEP" and attempts[sym] == 1:
            raise ConnectionError("transient rate limit")
        if sym == "SIVB":
            return pd.DataFrame()
        return ok_df

    log_csv = tmp_path / "dl_log.csv"
    spy_cal, _o, close_df, _ff, log_df = ho_mod._download_heldout_prices_and_calendar(
        tickers=["AEP", "SIVB"],
        start_date="2022-01-03",
        end_date="2022-02-15",
        expected_missing_tickers={"SIVB"},
        download_log_path=log_csv,
        max_retries=3,
        yf_downloader=_dl_recovers,
        sleep_fn=lambda _s: None,
    )
    assert len(spy_cal) == 30
    assert "AEP" in close_df.columns
    assert "SIVB" not in close_df.columns
    assert log_csv.exists()
    by_tk = log_df.set_index("ticker")
    assert by_tk.loc["AEP", "status"] == "ok"
    assert int(by_tk.loc["AEP", "attempts"]) == 2
    assert by_tk.loc["SIVB", "status"] == "empty"

    # Persistent technical error on expected-present ticker MUST raise RuntimeError
    def _dl_fails(sym: str, _st: str, _en: str) -> pd.DataFrame:
        if sym == "SPY":
            return ok_df
        raise TimeoutError("HTTP 429 rate limit")

    with pytest.raises(RuntimeError, match="Technical download errors"):
        ho_mod._download_heldout_prices_and_calendar(
            tickers=["AEP"],
            start_date="2022-01-03",
            end_date="2022-02-15",
            expected_missing_tickers={"SIVB"},
            download_log_path=tmp_path / "dl_fail.csv",
            max_retries=3,
            yf_downloader=_dl_fails,
            sleep_fn=lambda _s: None,
        )


def test_heldout_filing_text_retries_logs_and_halts_above_1pct(tmp_path: Path) -> None:
    """Filing text fetcher retries 3 times, logs failures, and halts if >1% fail."""
    ho_mod = _load_script_module("run_heldout_edmod", "scripts/run_heldout.py")
    idx_df = pd.DataFrame(
        [
            {
                "cik": "0000004904",
                "ticker": "AEP",
                "accession_number": f"0000004904-22-{i:06d}",
                "filing_date": "2022-03-01",
            }
            for i in range(100)
        ]
    )

    # 1) 1 permanent failure out of 100 (1.0% <= 1.0%) + 1 transient recovery -> succeeds
    calls: dict[str, int] = {}

    def _fetch_1pct(rec: dict[str, Any]) -> tuple[str, str, list[str]]:
        acc = str(rec["accession_number"])
        calls[acc] = calls.get(acc, 0) + 1
        if acc.endswith("000000"):
            raise RuntimeError("503 permanent")
        if acc.endswith("000001") and calls[acc] == 1:
            raise RuntimeError("503 transient")
        return "body", "", []

    fail_csv = tmp_path / "failed_ok.csv"
    enriched, fail_df = ho_mod._fetch_heldout_filing_texts_with_retries(
        raw_idx_df=idx_df,
        session=None,
        failed_log_path=fail_csv,
        max_retries=3,
        max_fail_rate=0.01,
        text_fetcher=_fetch_1pct,
        sleep_fn=lambda _s: None,
    )
    assert len(enriched) == 99
    assert len(fail_df) == 1
    assert fail_csv.exists()
    assert calls["0000004904-22-000000"] == 3
    assert calls["0000004904-22-000001"] == 2

    # 2) 2 permanent failures out of 100 (2.0% > 1.0%) -> MUST raise RuntimeError
    def _fetch_2pct(rec: dict[str, Any]) -> tuple[str, str, list[str]]:
        acc = str(rec["accession_number"])
        if acc.endswith(("000000", "000001")):
            raise RuntimeError("503 permanent")
        return "body", "", []

    with pytest.raises(RuntimeError, match="exceeded 1.0%"):
        ho_mod._fetch_heldout_filing_texts_with_retries(
            raw_idx_df=idx_df,
            session=None,
            failed_log_path=tmp_path / "failed_err.csv",
            max_retries=3,
            max_fail_rate=0.01,
            text_fetcher=_fetch_2pct,
            sleep_fn=lambda _s: None,
        )


def test_heldout_price_download_retries_empty_and_second_pass_60s(tmp_path: Path) -> None:
    """Empty DataFrames retry with backoff (empty x2 -> ok) and trigger 60s second pass."""
    ho_mod = _load_script_module("run_heldout_emptyretry", "scripts/run_heldout.py")
    cal = pd.bdate_range("2022-01-03", periods=30)
    ok_df = pd.DataFrame({"Open": 50.0, "Close": 51.0}, index=cal)
    calls: dict[str, int] = {}
    sleeps: list[float] = []

    def _dl_empty_then_ok(sym: str, _st: str, _en: str) -> pd.DataFrame:
        calls[sym] = calls.get(sym, 0) + 1
        if sym == "SPY":
            return ok_df
        # AEP returns empty twice, then valid data on attempt 3
        if sym == "AEP":
            return pd.DataFrame() if calls[sym] <= 2 else ok_df
        # JPM returns empty all 3 main-loop attempts, then valid on 60s second pass (attempt 4)
        if sym == "JPM":
            return pd.DataFrame() if calls[sym] <= 3 else ok_df
        # SIVB is expected missing: stays empty (not retried in 60s second pass)
        return pd.DataFrame()

    log_csv = tmp_path / "dl_empty_retry.csv"
    _cal, _o, close_df, _ff, log_df = ho_mod._download_heldout_prices_and_calendar(
        tickers=["AEP", "JPM", "SIVB"],
        start_date="2022-01-03",
        end_date="2022-02-15",
        expected_missing_tickers={"SIVB"},
        download_log_path=log_csv,
        max_retries=3,
        second_pass_pause_seconds=60.0,
        yf_downloader=_dl_empty_then_ok,
        sleep_fn=sleeps.append,
    )

    assert "AEP" in close_df.columns
    assert "JPM" in close_df.columns
    assert "SIVB" not in close_df.columns
    assert 60.0 in sleeps

    by_tk = log_df.set_index("ticker")
    assert by_tk.loc["AEP", "status"] == "ok"
    assert int(by_tk.loc["AEP", "attempts"]) == 3
    assert by_tk.loc["JPM", "status"] == "ok"
    assert int(by_tk.loc["JPM", "attempts"]) == 4
    assert by_tk.loc["SIVB", "status"] == "empty"
    assert int(by_tk.loc["SIVB", "attempts"]) == 3


def test_select_heldout_query_tickers_excludes_dev_removed() -> None:
    """Held-out price queries skip pre-2022 removed tickers while keeping W01+ entrants."""
    ho_mod = _load_script_module("run_heldout_qtk", "scripts/run_heldout.py")
    entity_table = {
        "OLD_UTIL": EntityRecord(
            entity_id="OLD_UTIL",
            ticker="OLD_UTIL",
            cik="0000000001",
            company_name="Old Utility Corp",
            sector="Utilities",
            price_query_ticker="OLD_UTIL",
            is_recycled=False,
            earliest_edgar_filing="2000-01-01",
            first_dev_snap="2010-01-01",
            last_dev_snap="2015-06-01",
            removal_date="2015-06-15",
        ),
        "AEP": EntityRecord(
            entity_id="AEP",
            ticker="AEP",
            cik="0000004904",
            company_name="American Electric Power",
            sector="Utilities",
            price_query_ticker="AEP",
            is_recycled=False,
            earliest_edgar_filing="1994-01-01",
            first_dev_snap="2010-01-01",
            last_dev_snap="2021-12-31",
            removal_date="",
        ),
        "CEG__0001004440": EntityRecord(
            entity_id="CEG__0001004440",
            ticker="CEG",
            cik="0001004440",
            company_name="Old Constellation",
            sector="Utilities",
            price_query_ticker="CEG_OLD",
            is_recycled=True,
            earliest_edgar_filing="1999-01-01",
            first_dev_snap="2010-01-01",
            last_dev_snap="2012-03-12",
            removal_date="2012-03-13",
        ),
        "CEG__0001868275": EntityRecord(
            entity_id="CEG__0001868275",
            ticker="CEG",
            cik="0001868275",
            company_name="Constellation Energy Corp",
            sector="Utilities",
            price_query_ticker="CEG",
            is_recycled=False,
            earliest_edgar_filing="2022-01-15",
            first_dev_snap="2022-02-02",
            last_dev_snap="2026-11-30",
            removal_date="",
        ),
        "XOM": EntityRecord(
            entity_id="XOM",
            ticker="XOM",
            cik="0000034088",
            company_name="Exxon Mobil",
            sector="Energy",
            price_query_ticker="XOM",
            is_recycled=False,
            earliest_edgar_filing="1994-01-01",
            first_dev_snap="2010-01-01",
            last_dev_snap="2021-12-31",
            removal_date="",
        ),
    }
    pit_snaps = pd.DataFrame(
        [
            {"date": pd.Timestamp("2015-01-02"), "tickers": "OLD_UTIL,AEP,XOM"},
            {"date": pd.Timestamp("2021-12-20"), "tickers": "AEP,XOM"},
            {"date": pd.Timestamp("2022-02-02"), "tickers": "AEP,CEG,XOM"},
        ]
    )
    tks = ho_mod._select_heldout_query_tickers(
        entity_table=entity_table,
        pit_snapshots=pit_snaps,
        active_sectors=["Utilities", "Financials_Banks", "Consumer_Staples"],
        heldout_start="2022-01-01",
        heldout_end="2026-11-30",
    )
    assert tks == ["AEP", "CEG"]


def test_empty_placebo_trades_and_event_study_defensive_schemas(tmp_path: Path) -> None:
    """Zero-veto placebo CSV, empty event-study bootstrap, and zero-trade backtest stay typed."""
    from whenpairs.backtest.engine import BacktestConfig, BacktestResult, _empty_trades_df
    from whenpairs.backtest.walkforward import run_walkforward_backtest
    from whenpairs.data.calendar import WalkForwardWindow
    from whenpairs.events.event_study import bootstrap_event_study
    from whenpairs.veto.placebo import PLACEBO_REP_COLUMNS, run_matched_placebo

    # 1) Zero-veto placebo returns canonical headers so CSV round-trips without EmptyDataError
    cal = pd.bdate_range("2022-01-03", periods=5)
    dummy_res = BacktestResult(
        daily_df=pd.DataFrame({"date": cal, "excess_return": 0.0}),
        trades_df=_empty_trades_df(),
        vetoed_signals_df=pd.DataFrame(),
        summary={"ann_sharpe": 0.0, "n_trades": 0, "max_drawdown": 0.0},
    )
    p_sum, p_df = run_matched_placebo(
        base_result=dummy_res,
        veto_result=dummy_res,
        formation_df=pd.DataFrame(),
        windows=[],
        rule="naive",
        open_df=pd.DataFrame(index=cal),
        close_df=pd.DataFrame(index=cal),
        is_ffilled_df=pd.DataFrame(index=cal),
        tbill_daily=pd.Series(0.0, index=cal),
        spy_calendar=cal,
        config=BacktestConfig(),
    )
    assert p_sum["verdict"] == "inconclusive"
    assert list(p_df.columns) == list(PLACEBO_REP_COLUMNS)
    csv_path = tmp_path / "empty_placebo.csv"
    p_df.to_csv(csv_path, index=False)
    roundtrip = pd.read_csv(csv_path)
    assert roundtrip.empty and list(roundtrip.columns) == list(PLACEBO_REP_COLUMNS)

    # 2) Empty event-study panel returns typed NaN summaries for all 3 groups
    es_p, es_so = bootstrap_event_study(
        pd.DataFrame(), pd.DataFrame(), scope="open_at_filing", n_resamples=10, seed=42
    )
    assert set(es_so["group"]) == {"negative", "neutral", "positive"}
    assert (es_so["n_filings"] == 0).all()
    assert not es_p.empty

    # 3) Zero-trade walk-forward backtest preserves canonical trade columns (incl. 'sector')
    win = WalkForwardWindow(
        label="W01",
        form_start=pd.Timestamp("2021-01-04"),
        form_end=pd.Timestamp("2021-12-31"),
        trade_start=pd.Timestamp("2022-01-03"),
        trade_end=pd.Timestamp("2022-01-07"),
    )
    wf_res = run_walkforward_backtest(
        formation_df=pd.DataFrame(columns=["window", "surviving_bh"]),
        windows=[win],
        rule="bh",
        open_df=pd.DataFrame(index=cal),
        close_df=pd.DataFrame(index=cal),
        is_ffilled_df=pd.DataFrame(index=cal),
        tbill_daily=pd.Series(0.0, index=cal),
        spy_calendar=cal,
        config=BacktestConfig(),
    )
    assert wf_res.trades_df.empty
    assert {"sector", "window", "pair"}.issubset(wf_res.trades_df.columns)


def test_ceg_recycled_reentrant_excluded_from_expected_missing_and_fails_on_error(
    tmp_path: Path,
) -> None:
    """New CEG (recycled_ticker_new_cik) is NOT expected_missing and fails loudly on error."""
    ho_mod = _load_script_module("run_heldout_ceg_exp", "scripts/run_heldout.py")
    audit_df = pd.DataFrame(
        [
            {"ticker": "CEG", "status": "missing_entirely"},
            {"ticker": "SIVB", "status": "missing_entirely"},
            {"ticker": "AEP", "status": "found"},
        ]
    )
    entrants_df = pd.DataFrame(
        [
            {"ticker": "CEG", "entrant_type": "recycled_ticker_new_cik"},
            {"ticker": "KVUE", "entrant_type": "new_heldout_entrant"},
        ]
    )
    exp_missing = ho_mod._compute_expected_missing_tickers(audit_df, entrants_df)
    assert "CEG" not in exp_missing
    assert {"SIVB", "SBNY", "FRC"}.issubset(exp_missing)

    cal = pd.bdate_range("2022-01-03", periods=30)
    ok_df = pd.DataFrame({"Open": 50.0, "Close": 51.0}, index=cal)

    def _dl_ceg_fails(sym: str, _st: str, _en: str) -> pd.DataFrame:
        if sym in {"SPY", "AEP"}:
            return ok_df
        if sym == "CEG":
            raise ConnectionError("simulated timeout on live CEG")
        return pd.DataFrame()

    with pytest.raises(RuntimeError, match="CEG"):
        ho_mod._download_heldout_prices_and_calendar(
            tickers=["AEP", "CEG", "SIVB"],
            start_date="2022-01-03",
            end_date="2022-02-15",
            expected_missing_tickers=exp_missing,
            download_log_path=tmp_path / "ceg_dl_log.csv",
            max_retries=2,
            yf_downloader=_dl_ceg_fails,
            sleep_fn=lambda _s: None,
        )


def test_wikipedia_fetch_uses_contact_ua_retries_and_never_leaks_email(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wikipedia fetch sends contact UA from get_sec_user_agent, retries 3x, and hides email."""
    import requests as req_lib

    from whenpairs import config as cfg_mod

    ho_mod = _load_script_module("run_heldout_wiki_ua", "scripts/run_heldout.py")
    secret_email = "researcher.privacy@example.edu"
    monkeypatch.setattr(ho_mod, "get_sec_user_agent", lambda: f"Test User {secret_email}")

    seen_headers: list[dict[str, str]] = []
    sleeps: list[float] = []
    attempts = {"n": 0}

    class _FakeResp:
        def __init__(self, text: str) -> None:
            self.text = text

        def raise_for_status(self) -> None:
            return None

    def _flaky_get(_url: str, headers: dict[str, str], timeout: int) -> _FakeResp:
        assert timeout == 30
        seen_headers.append(dict(headers))
        attempts["n"] += 1
        if attempts["n"] <= 2:
            raise req_lib.ConnectionError("transient reset")
        return _FakeResp("<html><body>" + ("x" * 600) + "</body></html>")

    html_out = ho_mod._fetch_wikipedia_sp500_html(
        max_retries=3, backoff_base=1.0, http_get=_flaky_get, sleep_fn=sleeps.append
    )
    assert len(html_out) >= 500
    assert attempts["n"] == 3
    assert sleeps == [1.0, 2.0]
    assert (
        seen_headers[0]["User-Agent"] == f"when-pairs-break-research/1.0 (Test User {secret_email})"
    )

    # Permanent 403 after 3 attempts must raise RuntimeError and NEVER leak email in error text
    def _always_403(_url: str, headers: dict[str, str], timeout: int) -> _FakeResp:
        raise req_lib.HTTPError("403 Client Error: Forbidden")

    with pytest.raises(RuntimeError, match="after 3 attempts") as exc_info:
        ho_mod._fetch_wikipedia_sp500_html(
            max_retries=3, backoff_base=1.0, http_get=_always_403, sleep_fn=lambda _s: None
        )
    assert secret_email not in str(exc_info.value)

    # Real get_sec_user_agent() with SEC_USER_AGENT unset and empty tmp .env raises RuntimeError;
    # _build_wikipedia_user_agent() must catch it cleanly and return the safe fallback string.
    monkeypatch.setattr(ho_mod, "get_sec_user_agent", cfg_mod.get_sec_user_agent)
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    (tmp_path / ".env").write_text("", encoding="utf-8")
    monkeypatch.setattr(cfg_mod, "REPO_ROOT", tmp_path)
    with pytest.raises(RuntimeError, match="SEC_USER_AGENT"):
        cfg_mod.get_sec_user_agent()
    assert ho_mod._build_wikipedia_user_agent() == "when-pairs-break-research/1.0"


def test_fred_tbill_staleness_check_and_manual_csv_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FRED parser rejects stale CSVs (>14d old) and manual CSV fallback works without yahoo_IRX."""
    import requests as req_lib

    from whenpairs.data import prices as prices_mod

    # 1) Stale CSV (>14 days before end_dt) must raise ValueError
    stale_csv_text = "observation_date,DTB3\n2021-01-04,0.09\n2021-12-31,0.06\n"
    with pytest.raises(ValueError, match="stale"):
        prices_mod._parse_fred_tbill_csv(
            stale_csv_text, start="2021-01-01", end_dt=pd.Timestamp("2026-11-30").date()
        )

    # 2) Fresh CSV (within 14 days of end_dt) parses cleanly
    cal = pd.bdate_range("2022-01-03", "2022-03-31")
    fresh_df = pd.DataFrame(
        {"observation_date": cal.strftime("%Y-%m-%d"), "DTB3": [0.50] * len(cal)}
    )
    fresh_path = tmp_path / "fred_DTB3_heldout.csv"
    fresh_df.to_csv(fresh_path, index=False)

    # Block live FRED requests + curl_cffi; verify manual_fred_csv is used (never yahoo_IRX)
    def _fail_req(*_a: Any, **_kw: Any) -> Any:
        raise req_lib.ConnectionError("offline")

    def _fail_yf(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("yahoo_IRX must not be called when fresh manual FRED CSV exists")

    monkeypatch.setattr(prices_mod.requests, "get", _fail_req)
    monkeypatch.setattr(prices_mod.yf, "download", _fail_yf)
    import curl_cffi.requests as cffi_req

    monkeypatch.setattr(
        cffi_req, "get", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("offline"))
    )

    daily_rf, src = prices_mod.download_dev_tbill(
        calendar=cal,
        start="2022-01-01",
        end="2022-03-31",
        manual_fred_csv=fresh_path,
        allow_heldout=True,
    )
    assert src == "fred_DTB3_manual"
    assert len(daily_rf) == len(cal)
    assert float(daily_rf.iloc[-1]) > 0.0

    # Stale manual CSV raises ValueError rather than falling back to yahoo_IRX
    stale_path = tmp_path / "fred_DTB3_stale.csv"
    stale_path.write_text(stale_csv_text, encoding="utf-8")
    with pytest.raises(ValueError, match="stale"):
        prices_mod.download_dev_tbill(
            calendar=cal,
            start="2021-01-01",
            end="2022-03-31",
            manual_fred_csv=stale_path,
            allow_heldout=True,
        )


def test_mocked_end_to_end_heldout_pipeline_matches_dashboard_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Synthetic end-to-end held-out dry run (0 network calls, 0 real >=2022 data) vs dashboard."""
    import numpy as np
    import requests as req_lib
    import yfinance as yf_lib

    from whenpairs.data import prices as prices_mod

    # Hard block any accidental real network call
    def _forbid_network(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Real network call is strictly forbidden in this test!")

    monkeypatch.setattr(req_lib, "get", _forbid_network)
    monkeypatch.setattr(req_lib.Session, "request", _forbid_network)
    monkeypatch.setattr(yf_lib, "download", _forbid_network)

    dev_mod = _load_script_module("run_dev_e2e", "scripts/run_dev.py")
    ho_mod = _load_script_module("run_heldout_e2e", "scripts/run_heldout.py")
    app_mod = _load_script_module("streamlit_app_e2e", "app/streamlit_app.py")

    # 1) Create isolated synthetic repo structure in tmp_path
    for rel in (
        "docs",
        "data/raw",
        "data/processed/backtest_dev",
        "data/models",
        "mlruns",
    ):
        (tmp_path / rel).mkdir(parents=True, exist_ok=True)

    # Synthetic dev audit table (Utilities, Banks, Staples, old recycled CEG, 2023 failed banks)
    audit_rows = [
        ("AEP", "Utilities", "0000004904", "American Electric Power", False, "found", ""),
        ("DUK", "Utilities", "0001326160", "Duke Energy", False, "found", ""),
        ("JPM", "Financials_Banks", "0000019617", "JPMorgan Chase", False, "found", ""),
        ("BAC", "Financials_Banks", "0000070858", "Bank of America", False, "found", ""),
        ("PG", "Consumer_Staples", "0000080424", "Procter & Gamble", False, "found", ""),
        ("KO", "Consumer_Staples", "0000021344", "Coca-Cola", False, "found", ""),
        (
            "CEG",
            "Utilities",
            "0001004440",
            "Old Constellation",
            True,
            "missing_entirely",
            "2012-03-13",
        ),
        ("SIVB", "Financials_Banks", "0000719739", "SVB Financial", False, "missing_entirely", ""),
        ("SBNY", "Financials_Banks", "0001288784", "Signature Bank", False, "missing_entirely", ""),
        ("FRC", "Financials_Banks", "0001132979", "First Republic", False, "missing_entirely", ""),
    ]
    pd.DataFrame(
        [
            {
                "ticker": tk,
                "sector": sec,
                "classification_source": "archived_wiki_gics",
                "sic_code": "",
                "company_name": name,
                "sec_name": name,
                "cik": cik,
                "id_method": "wiki_cik_verified",
                "is_recycled_ticker": str(is_rec),
                "cik_mapped_ticker": "",
                "price_query_ticker": "" if is_rec else tk,
                "earliest_edgar_filing": "1995-01-01",
                "manual_review_flag": "False",
                "manual_review_note": "",
                "first_dev_snap": "2010-01-06",
                "last_dev_snap": "2021-12-20",
                "removed_in_dev": "yes" if rem else "no",
                "removal_date": rem,
                "yf_in_window_rows": 3000 if st == "found" else 0,
                "expected_in_window_days": 3000,
                "yf_first_date": "2010-01-04" if st == "found" else "",
                "yf_last_date": "2021-12-31" if st == "found" else "",
                "status": st,
                "retroactive_survivorship": "False",
                "removal_reason": "active_through_2021",
                "reason_detail": "",
            }
            for tk, sec, cik, name, is_rec, st, rem in audit_rows
        ]
    ).to_csv(tmp_path / "docs" / "p2_2_clean_audit_tickers.csv", index=False)

    # Synthetic historical PIT snapshots up to 2026-08-18
    pd.DataFrame(
        [
            {"date": "2021-12-20", "tickers": "AEP,DUK,JPM,BAC,PG,KO,SIVB,SBNY,FRC"},
            {"date": "2022-02-02", "tickers": "AEP,DUK,JPM,BAC,PG,KO,CEG,SIVB,SBNY,FRC"},
            {"date": "2026-08-18", "tickers": "AEP,DUK,JPM,BAC,PG,KO,CEG"},
        ]
    ).to_csv(tmp_path / "data" / "raw" / "fja05680_sp500_historical.csv", index=False)

    # Synthetic dev artifacts strictly pre-2022 (for RQ1 DSR benchmark & RQ4 training split)
    (tmp_path / "docs" / "module_4_eval_dev.json").write_text(
        json.dumps(
            {
                "trial_matrix_audit": {
                    "n_trials_raw": 72,
                    "n_trials_effective": 18.5,
                    "trial_daily_sr_variance": 0.002,
                }
            }
        ),
        encoding="utf-8",
    )
    dev_cal = pd.bdate_range("2019-01-02", "2021-12-31")
    pd.DataFrame({"date": dev_cal}).to_parquet(
        tmp_path / "data" / "processed" / "spy_calendar.parquet", index=False
    )
    dev_form_rows = [
        {
            "window": "W19_201901_201912",
            "pair": "AEP/DUK",
            "spread_std": 0.02,
            "half_life_days": 8.0,
        },
        {
            "window": "W20_201907_202006",
            "pair": "AEP/DUK",
            "spread_std": 0.02,
            "half_life_days": 8.0,
        },
    ]
    pd.DataFrame(dev_form_rows).to_parquet(
        tmp_path / "data" / "processed" / "pairs_formation_dev.parquet", index=False
    )
    dev_edgar_df = pd.DataFrame(
        [
            {
                "event_id": "EV00001",
                "cik": "0000004904",
                "ticker": "AEP",
                "sector": "Utilities",
                "filing_date": "2020-02-03",
                "usable_open_date": "2020-02-04",
                "filing_score": -0.35,
            }
        ]
    )
    dev_edgar_df.to_parquet(
        tmp_path / "data" / "processed" / "edgar_scored_dev.parquet", index=False
    )
    dev_tr_rows = []
    for idx_t in range(10):
        win_lbl = "W19_201901_201912" if idx_t < 5 else "W20_201907_202006"
        sig_dt = pd.Timestamp("2020-02-05") + pd.Timedelta(days=7 * idx_t)
        if win_lbl == "W20_201907_202006":
            sig_dt = pd.Timestamp("2020-08-05") + pd.Timedelta(days=7 * (idx_t - 5))
        dev_tr_rows.append(
            {
                "window": win_lbl,
                "sector": "Utilities",
                "pair": "AEP/DUK",
                "entity_a": "AEP",
                "entity_b": "DUK",
                "signal_date": sig_dt,
                "entry_date": sig_dt + pd.Timedelta(days=1),
                "exit_reason": "EXIT_STOP_LOSS" if idx_t % 2 == 0 else "EXIT_MEAN_REVERT",
                "is_stop_out": bool(idx_t % 2 == 0),
                "entry_z": 1.8 + 0.1 * idx_t,
            }
        )
    dev_tr_df = pd.DataFrame(dev_tr_rows)
    dev_tr_df.to_parquet(
        tmp_path / "data" / "processed" / "backtest_dev" / "trades_naive.parquet", index=False
    )
    dev_tr_df.to_parquet(
        tmp_path / "data" / "processed" / "backtest_dev" / "trades_bh.parquet", index=False
    )

    # Separate synthetic Wikipedia pages (constituents + Historical_components changes)
    wiki_const_html = (
        "<html><body>"
        '<table id="constituents"><tr><th>Symbol</th><th>Security</th>'
        "<th>GICS Sector</th><th>GICS Sub-Industry</th></tr>"
        "<tr><td>AEP</td><td>American Electric Power</td>"
        "<td>Utilities</td><td>Electric Utilities</td></tr>"
        "<tr><td>DUK</td><td>Duke Energy</td>"
        "<td>Utilities</td><td>Electric Utilities</td></tr>"
        "<tr><td>CEG</td><td>Constellation Energy</td>"
        "<td>Utilities</td><td>Electric Utilities</td></tr>"
        "<tr><td>JPM</td><td>JPMorgan Chase</td>"
        "<td>Financials</td><td>Diversified Banks</td></tr>"
        "<tr><td>BAC</td><td>Bank of America</td>"
        "<td>Financials</td><td>Diversified Banks</td></tr>"
        "<tr><td>PG</td><td>Procter &amp; Gamble</td>"
        "<td>Consumer Staples</td><td>Household Products</td></tr>"
        "<tr><td>KO</td><td>Coca-Cola</td>"
        "<td>Consumer Staples</td><td>Soft Drinks</td></tr>"
        "</table></body></html>"
    )
    wiki_changes_html = (
        "<html><body>"
        '<table id="changes"><thead>'
        '<tr><th rowspan="2">Effective Date</th><th colspan="2">Added</th>'
        '<th colspan="2">Removed</th></tr>'
        "<tr><th>Ticker</th><th>Security</th><th>Ticker</th><th>Security</th></tr>"
        "</thead><tbody>"
        "<tr><td>September 15, 2026</td><td>CEG</td><td>Constellation Energy</td>"
        "<td></td><td></td></tr>"
        "</tbody></table></body></html>"
    )

    # Synthetic prices (2021-01-04 -> 2026-11-30): cointegrated AEP/DUK and PG/KO swings
    ho_cal = pd.bdate_range("2021-01-04", "2026-11-30")
    n_days = len(ho_cal)
    rng = np.random.default_rng(123)
    rw_u = np.cumsum(rng.normal(0.0002, 0.009, size=n_days))
    ou_u = np.zeros(n_days)
    for i in range(1, n_days):
        ou_u[i] = 0.86 * ou_u[i - 1] + rng.normal(0.0, 0.018)
    rw_s = np.cumsum(rng.normal(0.0002, 0.008, size=n_days))
    ou_s = np.zeros(n_days)
    for i in range(1, n_days):
        ou_s[i] = 0.88 * ou_s[i - 1] + rng.normal(0.0, 0.016)
    rw_b = np.cumsum(rng.normal(0.0003, 0.012, size=n_days))
    ou_b = np.zeros(n_days)
    for i in range(1, n_days):
        ou_b[i] = 0.85 * ou_b[i - 1] + rng.normal(0.0, 0.020)

    def _mk_ohlc(log_p: np.ndarray) -> pd.DataFrame:
        c = 100.0 * np.exp(log_p)
        o = c * np.exp(rng.normal(0.0, 0.001, size=len(c)))
        return pd.DataFrame({"Open": o, "Close": c}, index=ho_cal)

    synth_prices = {
        "SPY": _mk_ohlc(np.cumsum(rng.normal(0.0003, 0.01, size=n_days))),
        "AEP": _mk_ohlc(rw_u + ou_u),
        "DUK": _mk_ohlc(rw_u),
        "CEG": _mk_ohlc(rw_u * 1.1 + rng.normal(0.0, 0.02, size=n_days)),
        "PG": _mk_ohlc(rw_s + ou_s),
        "KO": _mk_ohlc(rw_s),
        "JPM": _mk_ohlc(rw_b + ou_b),
        "BAC": _mk_ohlc(rw_b),
    }

    def _mock_yf_dl(sym: str, _st: str, _en: str) -> pd.DataFrame:
        return synth_prices.get(sym, pd.DataFrame())

    # Monkeypatch external boundaries ONLY (all core logic runs unmodified)
    e2e_wiki_urls: list[str] = []

    def _mock_e2e_wiki(url: str = ho_mod.WIKIPEDIA_SP500_URL, **_kw: Any) -> str:
        e2e_wiki_urls.append(url)
        if url == ho_mod.WIKIPEDIA_SP500_CHANGES_URL:
            return wiki_changes_html
        assert url == ho_mod.WIKIPEDIA_SP500_URL
        return wiki_const_html

    monkeypatch.setattr(ho_mod, "_fetch_wikipedia_sp500_html", _mock_e2e_wiki)
    monkeypatch.setattr(
        ho_mod,
        "fetch_sec_company_tickers_map",
        lambda _sess: {
            "AEP": {"cik": "0000004904", "company_name": "American Electric Power"},
            "DUK": {"cik": "0001326160", "company_name": "Duke Energy"},
            "CEG": {"cik": "0001868275", "company_name": "Constellation Energy Corp"},
            "JPM": {"cik": "0000019617", "company_name": "JPMorgan Chase"},
            "BAC": {"cik": "0000070858", "company_name": "Bank of America"},
            "PG": {"cik": "0000080424", "company_name": "Procter & Gamble"},
            "KO": {"cik": "0000021344", "company_name": "Coca-Cola"},
        },
    )

    class _MockSECSession:
        def __init__(self, cache_dir: Path, max_requests_per_second: float = 7.0) -> None:
            self.cache_dir = cache_dir
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            (self.cache_dir / "synthetic_cache_marker.json").write_text("{}", encoding="utf-8")

        def fetch_json(self, _url: str, _rel: str) -> dict[str, Any]:
            return {
                "name": "Constellation Energy Corp",
                "sic": "4911",
                "filings": {"recent": {"filingDate": ["2022-01-15"]}, "files": []},
            }

    monkeypatch.setattr(ho_mod, "RateLimitedSECSession", _MockSECSession)

    orig_dl_prices = ho_mod._download_heldout_prices_and_calendar

    def _patched_dl_prices(**kwargs: Any) -> Any:
        kwargs["yf_downloader"] = _mock_yf_dl
        kwargs["sleep_fn"] = lambda _s: None
        return orig_dl_prices(**kwargs)

    monkeypatch.setattr(ho_mod, "_download_heldout_prices_and_calendar", _patched_dl_prices)

    # Synthetic FRED DTB3 via manual CSV path (testing the real download_dev_tbill parsing path)
    fred_df = pd.DataFrame(
        {"observation_date": ho_cal.strftime("%Y-%m-%d"), "DTB3": [4.25] * len(ho_cal)}
    )
    fred_df.to_csv(tmp_path / "data" / "raw" / "fred_DTB3_heldout.csv", index=False)
    import curl_cffi.requests as cffi_req

    monkeypatch.setattr(
        prices_mod.requests,
        "get",
        lambda *_a, **_kw: (_ for _ in ()).throw(req_lib.ConnectionError("offline")),
    )
    monkeypatch.setattr(
        cffi_req, "get", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("offline"))
    )

    # Synthetic 8-K index + texts across held-out dates so Event Study, RQ4, and Veto execute
    filing_dates = [
        "2022-02-15",
        "2022-08-15",
        "2023-02-15",
        "2023-08-15",
        "2024-02-15",
        "2024-08-15",
        "2025-02-15",
        "2025-08-15",
        "2026-02-15",
        "2026-08-15",
    ]

    def _mock_8k_index(**kwargs: Any) -> pd.DataFrame:
        cik10 = str(kwargs["cik"])
        tk = str(kwargs["ticker"])
        sec = str(kwargs["sector"])
        rows = []
        for idx_f, fdt in enumerate(filing_dates):
            u_pos = int(ho_cal.searchsorted(pd.Timestamp(fdt), side="left"))
            if u_pos >= len(ho_cal):
                continue
            u_iso = ho_cal[u_pos].date().isoformat()
            rows.append(
                {
                    "cik": cik10,
                    "ticker": tk,
                    "sector": sec,
                    "accession_number": f"{cik10}-22-{idx_f:06d}",
                    "form": "8-K",
                    "filing_date": fdt,
                    "report_date": fdt,
                    "acceptance_datetime_raw": f"{fdt}T12:00:00.000Z",
                    "acceptance_et": f"{fdt}T07:00:00-05:00",
                    "usable_open_date": u_iso,
                    "eligible_items": "2.02" if idx_f % 2 == 0 else "2.06",
                    "primary_document": "doc.htm",
                }
            )
        return pd.DataFrame(rows)

    monkeypatch.setattr(ho_mod, "fetch_company_8k_index", _mock_8k_index)

    orig_fetch_texts = ho_mod._fetch_heldout_filing_texts_with_retries

    def _patched_fetch_texts(**kwargs: Any) -> Any:
        def _fake_text(rec: dict[str, Any]) -> tuple[str, str, list[str]]:
            if "2.06" in str(rec["eligible_items"]):
                txt = (
                    "The company recorded a material impairment charge and lowered quarterly "
                    "operating guidance due to unexpected asset write-downs."
                )
            else:
                txt = (
                    "The company reported quarterly operating revenue in line with prior "
                    "management expectations across all regulated utility divisions."
                )
            return txt, "", []

        kwargs["text_fetcher"] = _fake_text
        kwargs["sleep_fn"] = lambda _s: None
        return orig_fetch_texts(**kwargs)

    monkeypatch.setattr(ho_mod, "_fetch_heldout_filing_texts_with_retries", _patched_fetch_texts)

    # Synthetic frozen scorer (no real BERT weights loaded)
    class _MockFrozenScorer:
        def predict_proba(self, texts: list[str]) -> np.ndarray:
            out = np.zeros((len(texts), 3), dtype=np.float64)
            for i, t in enumerate(texts):
                if "impairment" in t.lower():
                    out[i] = [0.80, 0.15, 0.05]  # score = -0.75 < -0.1
                else:
                    out[i] = [0.10, 0.75, 0.15]  # score = +0.05 (neutral)
            return out

    monkeypatch.setattr(ho_mod, "_load_frozen_m2_model", lambda *_a, **_kw: _MockFrozenScorer())

    # 2) Run the REAL held-out pipeline in tmp_path
    freeze_info = {
        "freeze_tag": "p2-heldout-frozen",
        "tag_commit": "0" * 40,
        "head_commit": "0" * 40,
        "attempt_id": 1,
        "attempts_log_path": str(tmp_path / "docs" / "heldout" / "heldout_attempts.json"),
        "is_resume_after_crash": False,
    }
    ho_mod._run_heldout_pipeline(
        freeze_info,
        repo_root=tmp_path,
        n_bootstrap_override=50,
        n_placebo_reps_override=10,
    )
    assert e2e_wiki_urls == [ho_mod.WIKIPEDIA_SP500_URL, ho_mod.WIKIPEDIA_SP500_CHANGES_URL]

    # 3) Verify dashboard held-out loader & EVERY column/key contract across Tabs 1, 2, 3, and 5
    ho_docs = tmp_path / "docs" / "heldout"
    ho_proc = tmp_path / "data" / "processed" / "heldout"
    monkeypatch.setattr(app_mod, "HELDOUT_DOCS_DIR", ho_docs)
    monkeypatch.setattr(app_mod, "HELDOUT_PROC_DIR", ho_proc)
    assert app_mod.heldout_available() is True

    # Bypass Streamlit cache decorator cleanly for isolated test
    monkeypatch.setattr(app_mod, "load_json", lambda p: json.loads(Path(p).read_text("utf-8")))
    monkeypatch.setattr(app_mod, "load_csv", lambda p: pd.read_csv(p))
    monkeypatch.setattr(app_mod, "load_parquet", lambda p: pd.read_parquet(p))

    b = app_mod._load_bundle("heldout")

    # Every bundle key present
    expected_bundle_keys = {
        "ho_summary",
        "rq1_df",
        "rq2_df",
        "rq4_json",
        "placebo_json",
        "placebo_reps",
        "es_paths",
        "es_stopouts",
        "cost_sens",
        "delist_sens",
        "win_counts",
        "cov_win",
        "daily_bh",
        "daily_by",
        "daily_naive",
        "daily_veto",
        "trades_bh",
        "trades_by",
        "trades_naive",
        "formation_df",
        "close_df",
        "edgar_df",
    }
    assert set(b.keys()) == expected_bundle_keys

    # Tab 1 + Tab 5 CSV columns
    assert {
        "rule",
        "n_trades",
        "n_stop_outs",
        "point_ann_sharpe",
        "ci_low_95",
        "ci_high_95",
        "cagr",
        "ann_vol",
        "max_drawdown",
        "ann_turnover",
        "n_trials_raw",
        "n_trials_effective",
        "dsr_raw_72",
        "dsr_effective",
        "verdict_primary_raw_gate",
    }.issubset(b["rq1_df"].columns)
    assert {
        "pair_diff",
        "point_ann_sharpe_diff",
        "ci_low_95",
        "ci_high_95",
        "boot_p_two_sided",
        "verdict",
    }.issubset(b["rq2_df"].columns)
    assert {
        "cost_bps_per_side",
        "n_trades",
        "ann_sharpe",
        "cagr",
        "max_drawdown",
        "ann_turnover",
    }.issubset(b["cost_sens"].columns)
    assert "window_summaries" not in b["cost_sens"].columns
    assert {
        "delisting_scenario",
        "n_trades",
        "n_delistings",
        "ann_sharpe",
        "cagr",
        "max_drawdown",
    }.issubset(b["delist_sens"].columns)
    assert "window_summaries" not in b["delist_sens"].columns
    assert {
        "window",
        "form_start",
        "form_end",
        "trade_start",
        "trade_end",
        "naive_after_filters",
        "bh_after_filters",
        "by_after_filters",
    }.issubset(b["win_counts"].columns)
    assert len(b["win_counts"]) == 10  # W01..W10 including partial W10 through 2026-11-30

    # Tab 2 + Tab 3 Parquet & Event-Study columns
    for dkey in ("daily_bh", "daily_by", "daily_naive", "daily_veto"):
        assert {"date", "equity", "excess_return"}.issubset(b[dkey].columns)
    for tkey in ("trades_bh", "trades_by", "trades_naive"):
        assert {
            "window",
            "sector",
            "pair",
            "entry_date",
            "exit_date",
            "direction",
            "exit_reason",
            "holding_days",
            "entry_z",
            "exit_z",
            "is_stop_out",
            "net_pnl",
        }.issubset(b[tkey].columns)
    assert {
        "window",
        "sector",
        "pair",
        "entity_a",
        "entity_b",
        "price_ticker_a",
        "price_ticker_b",
        "beta",
        "spread_mean",
        "spread_std",
        "half_life_days",
        "pvalue",
        "pvalue_bh",
        "surviving_naive",
        "surviving_bh",
        "surviving_by",
        "rank_naive",
        "rank_bh",
        "rank_by",
    }.issubset(b["formation_df"].columns)
    assert {
        "filing_date",
        "usable_open_date",
        "ticker",
        "eligible_items",
        "filing_score",
        "min_sentence_score",
        "most_negative_sentence",
        "edgar_url",
    }.issubset(b["edgar_df"].columns)
    assert {
        "scope",
        "group",
        "rel_day",
        "n_filings",
        "mean_abs_z",
        "ci_low_95",
        "ci_high_95",
    }.issubset(b["es_paths"].columns)
    assert {
        "scope",
        "group",
        "n_filings",
        "hit_z_stop_20d_rate",
        "hit_z_stop_20d_ci_low",
        "hit_z_stop_20d_ci_high",
        "realized_stop_out_rate",
        "realized_stop_out_ci_low",
        "realized_stop_out_ci_high",
    }.issubset(b["es_stopouts"].columns)

    # JSON key contracts (ho_summary, rq4_json, placebo_json)
    ho_sum = b["ho_summary"]
    assert {
        "tbill_source",
        "active_sectors_frozen",
        "bank_failures_2023_status",
        "heldout_coverage_summary",
        "rq1_bh",
        "rq2_bh_minus_naive",
        "rq4_stopout",
        "rq5_veto_naive",
    }.issubset(ho_sum.keys())
    assert ho_sum["tbill_source"] == "fred_DTB3_manual"
    assert ho_sum["bank_failures_2023_status"] == {
        "SIVB": "missing_entirely",
        "SBNY": "missing_entirely",
        "FRC": "missing_entirely",
    }
    assert "primary_naive_at_1.5_0.5_3.0" in b["rq4_json"]
    assert "n_heldout_trades" in b["rq4_json"]["primary_naive_at_1.5_0.5_3.0"]
    assert "verdict" in b["placebo_json"]
    assert "ann_sharpe" in b["placebo_reps"].columns

    # CEG re-entrant verified as expected_missing=False & ok in download log
    dl_log = pd.read_csv(ho_docs / "heldout_price_download_log.csv").set_index("ticker")
    assert bool(dl_log.loc["CEG", "expected_missing"]) is False
    assert dl_log.loc["CEG", "status"] == "ok"

    # Held-out manifest verifies cleanly against tmp_path
    n_verified = dev_mod.verify_manifest_hashes(
        tmp_path / "data" / "HELDOUT_MANIFEST.sha256", repo_root=tmp_path
    )
    assert n_verified == 6
    assert (ho_docs / "figures" / "heldout_event_study.png").exists()
