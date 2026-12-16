"""SEC EDGAR 8-K ingestion, fair-access caching, UTC->ET market-open timing, and manifests."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import warnings
from dataclasses import dataclass
from datetime import date, datetime
from datetime import time as dt_time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from whenpairs.config import (
    CONFIGS_DIR,
    REPO_ROOT,
    enforce_dev_cutoff,
    get_sec_user_agent,
    load_yaml,
)
from whenpairs.data.calendar import WalkForwardWindow, next_trading_day
from whenpairs.data.prices import compute_sha256
from whenpairs.data.universe import EntityRecord

ET_TZ = ZoneInfo("America/New_York")
UTC_TZ = ZoneInfo("UTC")

SEC_SUBMISSIONS_BASE = "https://data.sec.gov/submissions"
SEC_ARCHIVES_BASE = "https://www.sec.gov/Archives/edgar/data"

_EX99_1_PATTERN = re.compile(
    r"(ex(hibit)?[-_.]?99[-_.]?0?1|99[-_.]0?1|ex991)(?!\d)",
    re.IGNORECASE,
)
_TEXT_EXTS = {".htm", ".html", ".txt"}


@dataclass(frozen=True)
class FilingRecord:
    """Normalized metadata for a single SEC Form 8-K / 8-K/A filing."""

    cik: str
    ticker: str
    sector: str
    accession_number: str
    form: str
    filing_date: str
    report_date: str
    acceptance_datetime_raw: str
    acceptance_et: str
    usable_open_date: str
    eligible_items: str
    primary_document: str


class RateLimitedSECSession:
    """SEC EDGAR HTTP client with <=10 req/s rate limiting, backoff, and local disk cache."""

    def __init__(
        self,
        user_agent: str | None = None,
        cache_dir: Path | None = None,
        max_requests_per_second: float = 7.0,
        max_retries: int = 5,
        backoff_base_seconds: float = 1.0,
        timeout: float = 25.0,
    ) -> None:
        if max_requests_per_second <= 0.0 or max_requests_per_second > 10.0:
            raise ValueError(
                "max_requests_per_second must be in (0, 10] per SEC fair-access rules."
            )
        self.user_agent = user_agent if user_agent is not None else get_sec_user_agent()
        self.cache_dir = (
            cache_dir if cache_dir is not None else (REPO_ROOT / "data" / "raw" / "edgar")
        )
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval = 1.0 / float(max_requests_per_second)
        self.max_retries = int(max_retries)
        self.backoff_base = float(backoff_base_seconds)
        self.timeout = float(timeout)
        self._last_request_ts = 0.0
        self._rate_lock = threading.Lock()
        self._counter_lock = threading.Lock()
        self._local = threading.local()
        self.network_requests_made = 0
        self.cache_hits = 0

    def _get_thread_session(self) -> requests.Session:
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update(
                {
                    "User-Agent": self.user_agent,
                    "Accept-Encoding": "gzip, deflate",
                }
            )
            self._local.session = sess
        return sess

    def _throttle(self) -> None:
        with self._rate_lock:
            now = time.monotonic()
            wait = self._last_request_ts + self.min_interval - now
            if wait > 0.0:
                time.sleep(wait)
                self._last_request_ts = now + wait
            else:
                self._last_request_ts = now

    def fetch_bytes(self, url: str, cache_relpath: str) -> bytes:
        """Fetch ``url`` with local disk caching, thread-safe rate limiting, and backoff."""
        cache_path = self.cache_dir / cache_relpath
        if cache_path.exists() and cache_path.stat().st_size > 0:
            with self._counter_lock:
                self.cache_hits += 1
            return cache_path.read_bytes()

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        last_err: Exception | None = None
        sess = self._get_thread_session()

        for attempt in range(self.max_retries):
            self._throttle()
            try:
                resp = sess.get(url, timeout=self.timeout)
                with self._counter_lock:
                    self.network_requests_made += 1
                if resp.status_code == 200:
                    tmp_path = cache_path.with_suffix(
                        cache_path.suffix + f".{threading.get_ident()}.tmp"
                    )
                    tmp_path.write_bytes(resp.content)
                    tmp_path.replace(cache_path)
                    return resp.content
                if resp.status_code in {429, 500, 502, 503, 504}:
                    retry_after = resp.headers.get("Retry-After")
                    wait = (
                        float(retry_after)
                        if (retry_after and retry_after.replace(".", "", 1).isdigit())
                        else self.backoff_base * (2.0**attempt)
                    )
                    time.sleep(min(wait, 30.0))
                    last_err = requests.HTTPError(f"HTTP {resp.status_code} for {url}")
                    continue
                resp.raise_for_status()
            except requests.RequestException as exc:
                last_err = exc
                time.sleep(min(self.backoff_base * (2.0**attempt), 30.0))

        raise RuntimeError(
            f"Failed to fetch SEC URL after {self.max_retries} attempts: {url}"
        ) from last_err

    def fetch_text(self, url: str, cache_relpath: str) -> str:
        raw = self.fetch_bytes(url, cache_relpath)
        return raw.decode("utf-8", errors="replace")

    def fetch_json(self, url: str, cache_relpath: str) -> dict[str, Any]:
        text = self.fetch_text(url, cache_relpath)
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object from {url}, got {type(data).__name__}")
        return data


def parse_item_codes(raw_items: Any) -> list[str]:
    """Parse SEC 8-K items (handles comma-separated strings, lists, or whitespace)."""
    if raw_items is None:
        return []
    if isinstance(raw_items, list):
        tokens = [str(x).strip() for x in raw_items]
    else:
        tokens = [t.strip() for t in re.split(r"[,;\s]+", str(raw_items))]
    cleaned: list[str] = []
    for tok in tokens:
        if not tok:
            continue
        m = re.match(r"^(\d+\.\d{2})$", tok)
        if m:
            cleaned.append(m.group(1))
    return sorted(set(cleaned))


def parse_acceptance_timestamp_et(raw_ts: str) -> datetime:
    """Convert SEC acceptance timestamp (ISO-8601 UTC or 14-digit SGML ET) to America/New_York.

    Verified empirically against raw SEC SGML ``<ACCEPTANCE-DATETIME>`` headers across both
    EST (UTC-5) and EDT (UTC-4) and across both recent and archive submissions JSON files:
    SEC submissions JSON ``acceptanceDateTime`` ending in ``Z`` is true UTC.
    """
    s = str(raw_ts).strip()
    if not s:
        raise ValueError("Empty SEC acceptance timestamp.")

    # 14-digit SGML header format YYYYMMDDHHMMSS (already US/Eastern)
    if re.fullmatch(r"\d{14}", s):
        dt_naive = datetime.strptime(s, "%Y%m%d%H%M%S")
        return dt_naive.replace(tzinfo=ET_TZ)

    # ISO-8601 format (e.g. 2021-12-08T14:55:40.000Z or with explicit offset)
    iso = s[:-1] + "+00:00" if s.endswith("Z") else s
    dt_parsed = datetime.fromisoformat(iso)
    if dt_parsed.tzinfo is None:
        dt_parsed = dt_parsed.replace(tzinfo=UTC_TZ)
    return dt_parsed.astimezone(ET_TZ)


def acceptance_to_usable_trading_day(
    acceptance_raw: str | datetime,
    spy_calendar: pd.DatetimeIndex,
    market_open_et: str = "09:30:00",
) -> pd.Timestamp | None:
    """Return the first NYSE trading day whose 09:30 ET open is STRICTLY after SEC acceptance.

    Rules:
    - Converts acceptance timestamp to ``America/New_York`` (DST-aware EST/EDT).
    - If accepted on an NYSE trading day strictly before ``09:30:00 ET``, that same trading
      day's open is strictly after acceptance -> returns that trading day.
    - If accepted at or after ``09:30:00 ET`` on a trading day (including intraday or
      after-hours), or on a weekend/holiday -> returns the next trading day in ``spy_calendar``.
    - Returns ``None`` if no trading day exists strictly after acceptance in ``spy_calendar``.
    """
    if len(spy_calendar) == 0:
        raise ValueError("spy_calendar is empty.")

    dt_et = (
        acceptance_raw.astimezone(ET_TZ)
        if isinstance(acceptance_raw, datetime)
        else parse_acceptance_timestamp_et(acceptance_raw)
    )
    h, m, sec = (int(x) for x in market_open_et.split(":"))
    open_time = dt_time(h, m, sec)

    acc_day = pd.Timestamp(dt_et.date())
    cal_set = set(spy_calendar)
    if acc_day in cal_set and dt_et.time() < open_time:
        return acc_day
    return next_trading_day(acc_day, spy_calendar)


def is_filing_usable_for_close_signal(
    usable_open_date: pd.Timestamp | None,
    signal_date: pd.Timestamp,
    spy_calendar: pd.DatetimeIndex,
    lookback_trading_days: int = 5,
) -> bool:
    """Deliberately conservative timing rule: ``usable_open_date <= signal_date`` within lookback.

    Because signals are evaluated at close of day ``t`` (16:00 ET) for next-open fills (t+1),
    requiring ``usable_open_date <= signal_date`` guarantees:
    - Pre-market day-t filings (accepted < 09:30 ET on day t) ARE usable at day-t close.
    - After-hours day-t filings (accepted >= 16:00 ET on day t) have ``usable_open_date = t+1``,
      so they NEVER leak into day-t close signals.
    - Intraday day-t filings (09:30–16:00 ET) conservatively wait until day t+1 close, avoiding
      any race condition on 13:00 ET NYSE early-close half-days.
    """
    if usable_open_date is None:
        return False
    u_ts = pd.Timestamp(usable_open_date).normalize()
    s_ts = pd.Timestamp(signal_date).normalize()
    if u_ts > s_ts:
        return False
    if u_ts not in spy_calendar or s_ts not in spy_calendar:
        return False
    pos_u = int(spy_calendar.get_loc(u_ts))
    pos_s = int(spy_calendar.get_loc(s_ts))
    lag = pos_s - pos_u
    return 0 <= lag <= lookback_trading_days


def get_naive_cik_active_windows(
    formation_df: pd.DataFrame,
    windows: list[WalkForwardWindow],
    entity_table: dict[str, EntityRecord],
    spy_calendar: pd.DatetimeIndex,
    lookback_trading_days: int = 5,
    event_post_trading_days: int = 20,
    end_date: date | str = "2021-12-31",
    allow_heldout: bool = False,
) -> dict[str, dict[str, Any]]:
    """Map every entity in surviving ``naive`` pairs to its canonical CIK and active date ranges.

    Uses Module 1's canonical ``entity_table`` (preserving recycled-ticker exclusions and
    multi-entity CIK splits). Because ``BY subset BH subset naive``, fetching 8-Ks for naive
    covers all three selection rules automatically.
    """
    max_dt = pd.Timestamp(enforce_dev_cutoff(end_date, allow_heldout=allow_heldout))
    win_by_label = {w.label: w for w in windows}
    surv = formation_df[formation_df["surviving_naive"].astype(bool)]

    cik_info: dict[str, dict[str, Any]] = {}
    for row in surv.itertuples(index=False):
        w = win_by_label[str(row.window)]
        # Compute lookback start (trade_start - 5 trading days) and post-window end (+20d, capped)
        t_dates = spy_calendar[(spy_calendar >= w.trade_start) & (spy_calendar <= w.trade_end)]
        if len(t_dates) == 0:
            continue
        pos_start = max(0, int(spy_calendar.get_loc(t_dates[0])) - lookback_trading_days)
        pos_end = min(
            len(spy_calendar) - 1, int(spy_calendar.get_loc(t_dates[-1])) + event_post_trading_days
        )
        rng_start = pd.Timestamp(spy_calendar[pos_start])
        rng_end = min(pd.Timestamp(spy_calendar[pos_end]), max_dt)

        for eid in (str(row.entity_a), str(row.entity_b)):
            rec = entity_table.get(eid)
            if rec is None or not rec.cik:
                continue
            cik10 = str(rec.cik).zfill(10)
            entry = cik_info.setdefault(
                cik10,
                {
                    "cik": cik10,
                    "tickers": set(),
                    "sector": rec.sector,
                    "ranges": [],
                },
            )
            entry["tickers"].add(rec.ticker)
            entry["ranges"].append((rng_start, rng_end))

    # Merge overlapping date intervals per CIK for clean lookup
    for info in cik_info.values():
        sorted_r = sorted(info["ranges"])
        merged: list[tuple[pd.Timestamp, pd.Timestamp]] = []
        for st, en in sorted_r:
            if merged and st <= merged[-1][1] + pd.Timedelta(days=1):
                merged[-1] = (merged[-1][0], max(merged[-1][1], en))
            else:
                merged.append((st, en))
        info["ranges"] = merged
        info["tickers"] = sorted(info["tickers"])
    return cik_info


def _date_in_ranges(dt: pd.Timestamp, ranges: list[tuple[pd.Timestamp, pd.Timestamp]]) -> bool:
    return any(st <= dt <= en for st, en in ranges)


def _extract_filings_block(
    block: dict[str, Any],
    eligible_items_set: set[str],
    start_str: str,
    end_str: str,
) -> list[dict[str, Any]]:
    forms = block.get("form", [])
    fdates = block.get("filingDate", [])
    rdates = block.get("reportDate", [])
    adates = block.get("acceptanceDateTime", [])
    accs = block.get("accessionNumber", [])
    items_col = block.get("items", [])
    pdocs = block.get("primaryDocument", [])

    rows: list[dict[str, Any]] = []
    n = len(forms)
    for i in range(n):
        form = str(forms[i]).strip().upper()
        if form not in {"8-K", "8-K/A"}:
            continue
        fdate = str(fdates[i]).strip()
        if not fdate or fdate < start_str or fdate > end_str:
            continue
        raw_items = items_col[i] if i < len(items_col) else ""
        parsed_items = parse_item_codes(raw_items)
        matched = [it for it in parsed_items if it in eligible_items_set]
        if not matched:
            continue
        rows.append(
            {
                "accession_number": str(accs[i]).strip(),
                "form": form,
                "filing_date": fdate,
                "report_date": str(rdates[i]).strip() if i < len(rdates) else "",
                "acceptance_datetime_raw": str(adates[i]).strip() if i < len(adates) else "",
                "eligible_items": matched,
                "primary_document": str(pdocs[i]).strip() if i < len(pdocs) else "",
            }
        )
    return rows


def filter_amendments_when_original_exists(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Exclude 8-K/A amendments if an original 8-K exists for the same event/reportDate."""
    originals = [r for r in rows if r["form"] == "8-K"]
    orig_keys: set[tuple[str, str]] = set()
    orig_dates_items: list[tuple[pd.Timestamp, set[str]]] = []
    for o in originals:
        items_s = set(o["eligible_items"])
        if o["report_date"]:
            for it in items_s:
                orig_keys.add((o["report_date"], it))
        orig_dates_items.append((pd.Timestamp(o["filing_date"]), items_s))

    kept: list[dict[str, Any]] = []
    for r in rows:
        if r["form"] == "8-K":
            kept.append(r)
            continue
        items_s = set(r["eligible_items"])
        has_orig = False
        if r["report_date"] and any((r["report_date"], it) in orig_keys for it in items_s):
            has_orig = True
        else:
            fdt = pd.Timestamp(r["filing_date"])
            for odt, oitems in orig_dates_items:
                if pd.Timedelta(days=0) <= (fdt - odt) <= pd.Timedelta(days=30) and (
                    items_s & oitems
                ):
                    has_orig = True
                    break
        if not has_orig:
            kept.append(r)
    return kept


def fetch_company_8k_index(
    cik: str,
    ticker: str,
    sector: str,
    session: RateLimitedSECSession,
    spy_calendar: pd.DatetimeIndex,
    active_ranges: list[tuple[pd.Timestamp, pd.Timestamp]] | None = None,
    start_date: date | str = "2010-12-01",
    end_date: date | str = "2021-12-31",
    eligible_items: list[str] | None = None,
    exclude_amendments_if_original: bool = True,
    allow_heldout: bool = False,
    configs_dir: Path = CONFIGS_DIR,
) -> pd.DataFrame:
    """Paginate SEC submissions JSON + archives for one CIK with strict cut-off enforcement."""
    end_dt = enforce_dev_cutoff(end_date, allow_heldout=allow_heldout, configs_dir=configs_dir)
    end_str = end_dt.isoformat()
    start_str = pd.Timestamp(start_date).date().isoformat()

    f_cfg = load_yaml("filings.yaml", configs_dir=configs_dir)
    elig = set(eligible_items if eligible_items is not None else f_cfg["edgar"]["eligible_items"])
    open_et = str(f_cfg["edgar"].get("market_open_et", "09:30:00"))

    cik10 = str(cik).zfill(10)
    sub_url = f"{SEC_SUBMISSIONS_BASE}/CIK{cik10}.json"
    sub_json = session.fetch_json(sub_url, f"submissions/CIK{cik10}.json")

    raw_rows: list[dict[str, Any]] = []
    recent = sub_json.get("filings", {}).get("recent", {})
    if isinstance(recent, dict):
        raw_rows.extend(_extract_filings_block(recent, elig, start_str, end_str))

    for arch in sub_json.get("filings", {}).get("files", []):
        f_from = str(arch.get("filingFrom", ""))
        f_to = str(arch.get("filingTo", ""))
        if f_from and f_to and (f_to < start_str or f_from > end_str):
            continue
        arch_name = str(arch["name"])
        arch_url = f"{SEC_SUBMISSIONS_BASE}/{arch_name}"
        arch_json = session.fetch_json(arch_url, f"submissions/{arch_name}")
        raw_rows.extend(_extract_filings_block(arch_json, elig, start_str, end_str))

    # Deduplicate by accession_number across recent + archive overlap
    by_acc: dict[str, dict[str, Any]] = {}
    for r in raw_rows:
        by_acc[r["accession_number"]] = r
    dedup_rows = list(by_acc.values())

    if exclude_amendments_if_original:
        dedup_rows = filter_amendments_when_original_exists(dedup_rows)

    out_rows: list[dict[str, Any]] = []
    for r in dedup_rows:
        acc_raw = r["acceptance_datetime_raw"]
        if not acc_raw:
            continue
        dt_et = parse_acceptance_timestamp_et(acc_raw)
        # Hard cutoff check on acceptance date in ET as well as filingDate
        if dt_et.date() > end_dt:
            continue
        usable_ts = acceptance_to_usable_trading_day(dt_et, spy_calendar, market_open_et=open_et)
        if usable_ts is None or usable_ts.date() > end_dt:
            continue
        if active_ranges is not None and not _date_in_ranges(usable_ts, active_ranges):
            continue

        out_rows.append(
            {
                "cik": cik10,
                "ticker": ticker,
                "sector": sector,
                "accession_number": r["accession_number"],
                "form": r["form"],
                "filing_date": r["filing_date"],
                "report_date": r["report_date"],
                "acceptance_datetime_raw": acc_raw,
                "acceptance_et": dt_et.isoformat(),
                "usable_open_date": usable_ts.date().isoformat(),
                "eligible_items": ",".join(r["eligible_items"]),
                "primary_document": r["primary_document"],
            }
        )

    cols = [
        "cik",
        "ticker",
        "sector",
        "accession_number",
        "form",
        "filing_date",
        "report_date",
        "acceptance_datetime_raw",
        "acceptance_et",
        "usable_open_date",
        "eligible_items",
        "primary_document",
    ]
    df = pd.DataFrame(out_rows, columns=cols)
    if not df.empty:
        df = df.sort_values(["usable_open_date", "acceptance_et", "accession_number"]).reset_index(
            drop=True
        )
    return df


def find_exhibit_99_1_docs(index_json: dict[str, Any], primary_doc: str) -> list[str]:
    """Identify Exhibit 99.1 HTML/TXT document filenames from an EDGAR filing ``index.json``."""
    items = index_json.get("directory", {}).get("item", [])
    primary_low = primary_doc.strip().lower()
    found: list[str] = []
    for it in items:
        name = str(it.get("name", "")).strip()
        if not name:
            continue
        low = name.lower()
        if low == primary_low:
            continue
        ext = Path(low).suffix
        if ext not in _TEXT_EXTS:
            continue
        if _EX99_1_PATTERN.search(low):
            found.append(name)
    return sorted(set(found))


def extract_clean_text_from_html(raw_html: str) -> str:
    """Convert raw SEC 8-K / Exhibit 99.1 HTML or text into clean paragraph-separated prose.

    Collapses source-HTML soft line wraps inside block elements (``<p>``, ``<div>``, ``<tr>``,
    ``<li>``) so hard-wrapped 80-column SEC HTML files stay intact as complete sentences.
    """
    if not raw_html or not raw_html.strip():
        return ""
    # Plain-text (non-HTML) filing fallback
    if (
        "<html" not in raw_html.lower()
        and "<p" not in raw_html.lower()
        and "<div" not in raw_html.lower()
    ):
        text = raw_html.replace("\xa0", " ").replace("\u200b", " ")
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
        return "\n".join(ln for ln in lines if ln)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(raw_html, "lxml")

    for tag in soup.find_all(["script", "style", "noscript", "head"]):
        tag.decompose()
    for tag in soup.find_all(re.compile(r"^ix:hidden$", re.IGNORECASE)):
        tag.decompose()

    # Collapse raw source newlines inside text nodes before marking real HTML block breaks
    for txt_node in list(soup.find_all(string=True)):
        collapsed = re.sub(r"[\r\n\t]+", " ", str(txt_node))
        txt_node.replace_with(collapsed)

    for br in soup.find_all("br"):
        br.replace_with("\n")
    for blk in soup.find_all(["p", "div", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table"]):
        blk.insert_before("\n")
        blk.insert_after("\n")
    for cell in soup.find_all(["td", "th"]):
        cell.insert_after(" ")

    text = soup.get_text()
    text = text.replace("\xa0", " ").replace("\u200b", " ")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    cleaned_lines = [ln for ln in lines if ln]
    return "\n".join(cleaned_lines)


def fetch_filing_texts(
    filing_row: dict[str, Any],
    session: RateLimitedSECSession,
    include_exhibit_99_1: bool = True,
) -> tuple[str, str, list[str]]:
    """Download (via cache) and clean primary 8-K body and Exhibit 99.1 press release(s)."""
    cik_int = str(int(str(filing_row["cik"])))
    cik10 = str(filing_row["cik"]).zfill(10)
    acc = str(filing_row["accession_number"])
    acc_nd = acc.replace("-", "")
    primary_doc = str(filing_row["primary_document"]).strip()

    body_raw = ""
    body_text = ""
    if primary_doc:
        body_url = f"{SEC_ARCHIVES_BASE}/{cik_int}/{acc_nd}/{primary_doc}"
        body_raw = session.fetch_text(body_url, f"filings/{cik10}/{acc_nd}/{primary_doc}")
        body_text = extract_clean_text_from_html(body_raw)

    ex99_texts: list[str] = []
    ex99_names: list[str] = []
    mentions_ex99 = (
        ("99.1" in body_raw) or ("99-1" in body_raw) or ("99_1" in body_raw) or (not primary_doc)
    )
    if include_exhibit_99_1 and mentions_ex99:
        idx_url = f"{SEC_ARCHIVES_BASE}/{cik_int}/{acc_nd}/index.json"
        try:
            idx_json = session.fetch_json(idx_url, f"filings/{cik10}/{acc_nd}/index.json")
            ex99_names = find_exhibit_99_1_docs(idx_json, primary_doc=primary_doc)
        except RuntimeError:
            ex99_names = []

        for ex_name in ex99_names:
            ex_url = f"{SEC_ARCHIVES_BASE}/{cik_int}/{acc_nd}/{ex_name}"
            try:
                ex_raw = session.fetch_text(ex_url, f"filings/{cik10}/{acc_nd}/{ex_name}")
                cleaned = extract_clean_text_from_html(ex_raw)
                if cleaned:
                    ex99_texts.append(cleaned)
            except RuntimeError:
                continue

    return body_text, "\n".join(ex99_texts), ex99_names


def _normalized_text_hash(body_text: str, ex99_text: str) -> str:
    combined = re.sub(r"\s+", " ", f"{body_text}\n{ex99_text}").strip().lower()
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()


def deduplicate_and_merge_same_day_filings(
    filings_df: pd.DataFrame,
    deduplicate_exact_hash: bool = True,
    merge_same_day: bool = True,
) -> pd.DataFrame:
    """Remove exact-hash duplicate filings per CIK and merge same-day filings into one event."""
    if filings_df.empty:
        return filings_df.copy()

    df = filings_df.copy()
    df["text_sha256"] = [
        _normalized_text_hash(str(b), str(e))
        for b, e in zip(df["body_text"], df["ex99_1_text"], strict=True)
    ]

    if deduplicate_exact_hash:
        df = df.sort_values(["cik", "acceptance_et", "accession_number"]).drop_duplicates(
            subset=["cik", "text_sha256"], keep="first"
        )

    if not merge_same_day:
        return df.reset_index(drop=True)

    # Merge multiple filings by the same CIK sharing the same usable_open_date into one event
    merged_rows: list[dict[str, Any]] = []
    for (cik, usable_day), grp in df.groupby(["cik", "usable_open_date"], sort=True):
        grp_s = grp.sort_values(["acceptance_et", "accession_number"])
        first = grp_s.iloc[0]
        all_items: set[str] = set()
        for it_str in grp_s["eligible_items"]:
            all_items.update(parse_item_codes(it_str))
        bodies = [str(x).strip() for x in grp_s["body_text"] if str(x).strip()]
        ex99s = [str(x).strip() for x in grp_s["ex99_1_text"] if str(x).strip()]
        ex_names = [str(x).strip() for x in grp_s["ex99_1_docs"] if str(x).strip()]

        merged_body = "\n\n".join(bodies)
        merged_ex99 = "\n\n".join(ex99s)
        merged_rows.append(
            {
                "cik": str(cik),
                "ticker": str(first["ticker"]),
                "sector": str(first["sector"]),
                "usable_open_date": str(usable_day),
                "filing_date": str(first["filing_date"]),
                "acceptance_et": str(first["acceptance_et"]),
                "accession_numbers": "|".join(grp_s["accession_number"].astype(str).tolist()),
                "n_filings_merged": int(len(grp_s)),
                "forms": "|".join(sorted(set(grp_s["form"].astype(str).tolist()))),
                "eligible_items": ",".join(sorted(all_items)),
                "has_ex99_1": bool(len(ex99s) > 0),
                "ex99_1_docs": "|".join(ex_names),
                "body_text": merged_body,
                "ex99_1_text": merged_ex99,
                "text_sha256": _normalized_text_hash(merged_body, merged_ex99),
            }
        )

    return pd.DataFrame(merged_rows).sort_values(["usable_open_date", "cik"]).reset_index(drop=True)


def write_edgar_manifest(
    raw_edgar_dir: Path,
    tracked_files: list[Path],
    manifest_path: Path,
    dev_cutoff: str = "2021-12-31",
) -> Path:
    """Hash every cached raw EDGAR file into a local index and write ``EDGAR_MANIFEST.sha256``.

    Every single cached raw file under ``raw_edgar_dir`` is hashed deterministically into
    ``raw_edgar_dir / RAW_FILES.sha256`` (git-ignored), and its aggregate SHA-256 + file count +
    total bytes are recorded in git-tracked ``manifest_path`` alongside the processed Parquets
    and domain-labelling CSVs.
    """
    raw_files = sorted(
        p for p in raw_edgar_dir.rglob("*") if p.is_file() and p.name != "RAW_FILES.sha256"
    )
    raw_index_lines: list[str] = []
    total_bytes = 0
    for p in raw_files:
        rel = p.relative_to(raw_edgar_dir).as_posix()
        digest = compute_sha256(p)
        sz = p.stat().st_size
        total_bytes += sz
        raw_index_lines.append(f"{digest}  {rel}  {sz}")

    raw_index_path = raw_edgar_dir / "RAW_FILES.sha256"
    raw_index_path.write_text("\n".join(raw_index_lines) + "\n", encoding="utf-8")
    raw_index_sha = compute_sha256(raw_index_path)

    data_root = (
        manifest_path.parent if manifest_path.parent.name == "data" else (REPO_ROOT / "data")
    )
    repo_base = data_root.parent
    try:
        raw_index_rel = raw_index_path.relative_to(data_root).as_posix()
    except ValueError:
        raw_index_rel = raw_index_path.name

    lines = [
        "# sha256  relpath  rows_or_files  extra",
        f"# dev_cutoff: {dev_cutoff}",
        f"# raw_edgar_cache_files: {len(raw_files)}",
        f"# raw_edgar_cache_bytes: {total_bytes}",
        f"{raw_index_sha}  {raw_index_rel}  {len(raw_files)}  bytes={total_bytes}",
    ]

    for fpath in sorted(tracked_files):
        if not fpath.exists():
            continue
        digest = compute_sha256(fpath)
        if fpath.suffix == ".parquet":
            nrows = len(pd.read_parquet(fpath))
        elif fpath.suffix == ".csv":
            nrows = len(pd.read_csv(fpath))
        else:
            nrows = len(fpath.read_text(encoding="utf-8").splitlines())
        try:
            rel = fpath.relative_to(repo_base).as_posix()
        except ValueError:
            rel = fpath.name
        lines.append(f"{digest}  {rel}  {nrows}  bytes={fpath.stat().st_size}")

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest_path
