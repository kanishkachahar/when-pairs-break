"""Eligible 8-K sentence extraction, boilerplate filtering, and stratified blind domain sampling."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from whenpairs.config import CONFIGS_DIR, load_yaml
from whenpairs.data.edgar import parse_item_codes

# Leading bullet characters stripped before fragment/start checks
_LEADING_BULLET_RE = re.compile(r"^[\s•●▪▫·\*\-–—]+")

# Common abbreviations that should not trigger sentence breaks
_ABBREV_RE = re.compile(
    r"\b(?:Inc|Corp|Co|Ltd|LLC|L\.P|N\.A|R\.J|U\.S|U\.K|Mr|Mrs|Ms|Dr|Prof|Jr|Sr|No|Nos|"
    r"Sec|Reg|Ex|Art|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|vs|etc|approx|est|"
    r"St|Ave|Dept|Assn|Yr)\.$",
    re.IGNORECASE,
)

# SEC 8-K header, signature, and form cover-page line patterns
_HEADER_SIGNATURE_RE = re.compile(
    r"("
    r"^\s*SIGNATURES?\s*$|"
    r"^\s*FORM\s+8-K(/A)?\b|"
    r"^\s*8-K(/A)?\s+\d+\s+\S+\.htm\b|"
    r"Document\s+Created\s+using\s+EDGARizer|"
    r"^\s*CURRENT\s+REPORT\b|"
    r"^\s*UNITED\s+STATES\s+SECURITIES\s+AND\s+EXCHANGE\s+COMMISSION|"
    r"^\s*WASHINGTON,?\s+D\.?\s*C\.?\s+20549|"
    r"^\s*PURSUANT\s+TO\s+SECTION\s+13\s+OR\s+15\(d\)|"
    r"^\s*PURSUANT\s+TO\s+THE\s+REQUIREMENTS\s+OF\s+THE\s+SECURITIES\s+EXCHANGE\s+ACT|"
    r"^\s*COMMISSION\s+FILE\s+NUMBER|"
    r"^\s*CHECK\s+THE\s+APPROPRIATE\s+BOX|"
    r"^\s*EXHIBIT\s+INDEX\s*$|"
    r"^\s*EXHIBITS?\s+99\.\d|"
    r"^\s*ITEM\s+\d+\.\d{2}\b|"
    r"^\s*DATE\s+OF\s+REPORT\b|"
    r"^\s*EXACT\s+NAME\s+OF\s+REGISTRANT|"
    r"^\s*I\.?R\.?S\.?\s+EMPLOYER\s+IDENTIFICATION|"
    r"^\s*REGISTRANT'?S\s+TELEPHONE\s+NUMBER|"
    r"^\s*/s/\s*|"
    r"^\s*BY:\s*/s/|"
    r"^\s*INDICATE\s+BY\s+CHECK\s+MARK|"
    r"^\s*WRITTEN\s+COMMUNICATIONS\s+PURSUANT\s+TO\s+RULE\s+425|"
    r"^\s*SOLICITING\s+MATERIAL\s+PURSUANT\s+TO\s+RULE\s+14a-12|"
    r"^\s*PRE-COMMENCEMENT\s+COMMUNICATIONS\s+PURSUANT\s+TO\s+RULE|"
    r"^\s*EMERGING\s+GROWTH\s+COMPANY|"
    r"^\s*SECURITIES\s+REGISTERED\s+PURSUANT\s+TO\s+SECTION\s+12\(b\)|"
    r"^\s*THE\s+INFORMATION\s+IN\s+THIS\s+ITEM\s+2\.02|"
    r"^\s*THE\s+INFORMATION\s+CONTAINED\s+IN\s+THIS\s+CURRENT\s+REPORT.*SHALL\s+NOT\s+BE\s+DEEMED.*FILED"
    r")",
    re.IGNORECASE,
)

# Exhibit-index numbering and standalone document title patterns (e.g. "99.1 Press release...",
# "4.2 Junior Subordinated Indenture...", "Second Supplemental Indenture, dated as of...")
_EXHIBIT_NUMBER_RE = re.compile(
    r"^(?:"
    r"(?:Exhibit\s+)?\d{1,3}\.\d{1,3}[a-z]?\s+"
    r"(?!(?:percent|million|billion|thousand|basis|points?|times|years?|months?|days?|"
    r"shares|cents|dollars|mw|gw|kw|mwh|kwh|bcf|mmbtu)\b)"
    r"|(?:Exhibit\s+)?10[14]\s+(?:Cover\s+Page|Inline\s+XBRL|XBRL)\b"
    r")",
    re.IGNORECASE,
)
_EXHIBIT_TITLE_RE = re.compile(
    r"("
    r"^(?:First|Second|Third|Fourth|Fifth|Sixth|Seventh|Eighth|Ninth|Tenth|"
    r"Amended(?:\s+and\s+Restated)?|Restated|Form\s+of|Supplemental|Junior\s+Subordinated)?\s*"
    r"(?:Supplemental\s+)?(?:Indenture|Credit\s+Agreement|Underwriting\s+Agreement|"
    r"Purchase\s+Agreement|Press\s+Release|News\s+Release|Opinion\s+of|Global\s+Note|"
    r"Officer'?s\s+Certificate|Bylaws|Certificate\s+of\s+Incorporation)\b[^.]{0,120}"
    r",?\s+(?:dated|issued)\s+(?:as\s+of\s+|on\s+)?|"
    r"^(?:Earnings\s+)?(?:Press|News)\s+Release\s+(?:dated|issued)\b|"
    r"^\d+(?:\.\d+)?%\s+(?:Senior|Subordinated|Junior|Floating\s+Rate)?\s*Notes?\s+due\s+\d{4}\b|"
    r"\[Registration\s+Statement\s+No\.|"
    r"\(included\s+as\s+Exhibit\b|"
    r"\(incorporated\s+by\s+reference\b"
    r")",
    re.IGNORECASE,
)

# Parenthesized clause/sub-list markers starting a fragment (e.g. "(xiii) request...", "(a) ...")
_CLAUSE_MARKER_RE = re.compile(r"^\([a-z0-9ivx]{1,5}\)\s+", re.IGNORECASE)

# Trailing broken abbreviation / initial fragment (e.g. "...against R.J.", "...up to Yr.")
_TRAILING_FRAG_RE = re.compile(r"(?:\b[A-Z]\.[A-Z]\.|\b(?:Yr|No|Sec|Art|Ex)\.)$")

# Forward-looking-statement safe-harbour and generic uncertainty boilerplate patterns
_SAFE_HARBOUR_RE = re.compile(
    r"("
    r"private\s+securities\s+litigation\s+reform\s+act|"
    r"safe\s+harbou?r\s+(provisions?|statement)|"
    r"forward[- ]looking\s+statements?|"
    r"differ\s+materially|"
    r"undertakes?\s+no\s+(obligation|duty)\s+to\s+(publicly\s+)?update|"
    r"assume\s+no\s+obligation\s+to\s+update|"
    r"undue\s+reliance\s+on\s+(these|any|such|forward)|"
    r"cautionary\s+(statement|note|language)|"
    r"words?\s+such\s+as\s+.{0,40}(expect|anticipat|intend|believ|estimat|project)|"
    r"risk\s+factors\s+(described|discussed|detailed|set\s+forth)\s+in\s+"
    r"(our|the\s+company'?s).{0,30}(annual\s+report|form\s+10-k)|"
    r"highly\s+uncertain\s+and\s+cannot\s+be\s+predicted|"
    r"will\s+depend\s+on\s+future\s+developments.{0,60}uncertain"
    r")",
    re.IGNORECASE,
)

_NUMERIC_TOKEN_RE = re.compile(r"^[\$\(\+\-]*\d[\d,\.%]*\)?$")


def digit_symbol_ratio(text: str) -> float:
    """Return fraction of non-whitespace characters that are digits or non-alphabetic symbols."""
    non_ws = [ch for ch in text if not ch.isspace()]
    if not non_ws:
        return 1.0
    non_alpha = sum(1 for ch in non_ws if not ch.isalpha())
    return float(non_alpha / len(non_ws))


def strip_leading_bullet(text: str) -> str:
    """Strip leading bullet symbols (•, -, *, etc.) and normalize whitespace."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    return _LEADING_BULLET_RE.sub("", cleaned).strip()


def _has_balanced_delimiters(text: str) -> bool:
    """Reject mid-clause fragments with unmatched parentheses or quote marks."""
    if text.count("(") != text.count(")"):
        return False
    if text.count("[") != text.count("]"):
        return False
    if text.count('"') % 2 != 0:
        return False
    if text.count("\u201c") != text.count("\u201d"):
        return False
    return True


def _split_paragraph_to_sentences(para: str) -> list[str]:
    """Split prose paragraph into sentences while preserving common financial abbreviations."""
    tokens = para.split()
    if not tokens:
        return []
    sents: list[str] = []
    buf: list[str] = []
    for tok in tokens:
        buf.append(tok)
        if tok.endswith((".", "!", "?")) and not _ABBREV_RE.search(tok):
            # Avoid splitting single capital initials like "J." or multi-initial "R.J."
            if (len(tok) <= 2 and tok[0].isupper()) or re.fullmatch(r"(?:[A-Z]\.){2,}", tok):
                continue
            sents.append(" ".join(buf))
            buf = []
    if buf:
        sents.append(" ".join(buf))
    return sents


def is_eligible_sentence(
    sentence: str,
    min_words: int = 8,
    max_words: int = 120,
    max_digit_symbol_ratio: float = 0.50,
    exclude_headers_and_signatures: bool = True,
    exclude_safe_harbour: bool = True,
) -> bool:
    """Return True iff ``sentence`` passes all configs/filings.yaml eligibility criteria.

    Strips leading bullets before checking sentence start. Allows sentences starting with
    uppercase letters, opening quotes, digits, or ``$`` provided they do not match exhibit-index
    numbering or fragment patterns.
    """
    s = strip_leading_bullet(sentence)
    if not s:
        return False

    # Reject exhibit-index rows and standalone document titles before checking generic digit start
    if exclude_headers_and_signatures:
        if _EXHIBIT_NUMBER_RE.match(s) or _EXHIBIT_TITLE_RE.search(s):
            return False

    # Fragment checks: must end with terminal prose punctuation (not cut-off clause / trailing abbr)
    if exclude_headers_and_signatures:
        if not s.endswith((".", "!", "?", '."', ".”")):
            return False
        if _TRAILING_FRAG_RE.search(s):
            return False
        if _CLAUSE_MARKER_RE.match(s):
            return False
        # Reject lowercase start or closing quote/paren start; allow A-Z, opening quote, digit, $
        first_ch = s[0]
        if first_ch.islower() or first_ch in ")]}\u201d\u2019'»":
            return False
        if first_ch == '"':
            if len(s) < 2 or not (s[1].isupper() or s[1].isdigit() or s[1] == "$"):
                return False
        elif not (first_ch.isupper() or first_ch.isdigit() or first_ch in "$\u201c"):
            return False
        if not _has_balanced_delimiters(s):
            return False

    words = s.split()
    if not (min_words <= len(words) <= max_words):
        return False
    if digit_symbol_ratio(s) > max_digit_symbol_ratio:
        return False
    # Exclude multi-column numeric table rows (e.g. "Loan processing expenses 63 59 56 27.3 12.5")
    num_tokens = sum(1 for w in words if _NUMERIC_TOKEN_RE.match(w))
    if num_tokens >= 4 and (num_tokens / len(words)) >= 0.35:
        return False
    if exclude_headers_and_signatures and _HEADER_SIGNATURE_RE.search(s):
        return False
    if exclude_safe_harbour and _SAFE_HARBOUR_RE.search(s):
        return False
    return True


def extract_eligible_sentences(
    text: str,
    configs_dir: Path = CONFIGS_DIR,
    filter_cfg: dict[str, Any] | None = None,
) -> list[str]:
    """Extract deduplicated eligible prose sentences from cleaned 8-K / Exhibit 99.1 text."""
    if not text or not text.strip():
        return []
    cfg = (
        filter_cfg
        if filter_cfg is not None
        else load_yaml("filings.yaml", configs_dir=configs_dir)["sentence_filter"]
    )
    min_w = int(cfg.get("min_words", 8))
    max_w = int(cfg.get("max_words", 120))
    max_ds = float(cfg.get("max_digit_symbol_ratio", 0.50))
    excl_hdr = bool(cfg.get("exclude_headers_and_signatures", True))
    excl_sh = bool(cfg.get("exclude_safe_harbour_boilerplate", True))

    seen_hashes: set[str] = set()
    eligible: list[str] = []

    for raw_line in text.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue
        if digit_symbol_ratio(line) > max_ds:
            continue
        if excl_hdr and _HEADER_SIGNATURE_RE.search(line):
            continue
        for sent in _split_paragraph_to_sentences(line):
            clean = strip_leading_bullet(sent)
            if not is_eligible_sentence(
                clean,
                min_words=min_w,
                max_words=max_w,
                max_digit_symbol_ratio=max_ds,
                exclude_headers_and_signatures=excl_hdr,
                exclude_safe_harbour=excl_sh,
            ):
                continue
            h = hashlib.sha256(clean.lower().encode("utf-8")).hexdigest()
            if h not in seen_hashes:
                seen_hashes.add(h)
                eligible.append(clean)
    return eligible


def assign_item_stratum(
    eligible_items: str | list[str],
    strata_priority: list[dict[str, Any]],
) -> str:
    """Assign a filing to its highest-priority mutually exclusive item-group stratum."""
    items_set = set(parse_item_codes(eligible_items))
    for st in strata_priority:
        st_items = set(str(x) for x in st["items"])
        if items_set & st_items:
            return str(st["name"])
    return "other_events"


def sample_blind_domain_set(
    sentences_df: pd.DataFrame,
    configs_dir: Path = CONFIGS_DIR,
    sampling_cfg: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified-sample 180 sentences with IPW weights and shuffled blind IDs (S001..S180).

    Returns ``(blind_df, key_df)`` where:
    - ``blind_df`` contains ONLY ``sentence_id, sentence, label`` (blank ``label``), in
      fixed-seed randomised row order so strata are invisible from row position.
    - ``key_df`` stores ``sentence_id, stratum, N_stratum, n_stratum, ipw_weight`` plus
      full filing metadata (``ticker, cik, sector, filing_date, usable_open_date,
      accession_numbers, eligible_items, source_part, sentence_sha256``).
    """
    cfg = (
        sampling_cfg
        if sampling_cfg is not None
        else load_yaml("filings.yaml", configs_dir=configs_dir)["domain_sampling"]
    )
    seed = int(cfg.get("seed", 42))
    target_total = int(cfg.get("target_sentences", 180))
    prefix = str(cfg.get("blind_id_prefix", "S"))
    strata_priority: list[dict[str, Any]] = list(cfg["strata_priority"])

    if sentences_df.empty:
        raise ValueError("Cannot sample domain set from empty sentences DataFrame.")

    rng = np.random.default_rng(seed)
    df = sentences_df.copy()
    if "stratum" not in df.columns:
        df["stratum"] = [
            assign_item_stratum(it, strata_priority) for it in df["eligible_items"].tolist()
        ]
    if "sentence_sha256" not in df.columns:
        df["sentence_sha256"] = [
            hashlib.sha256(str(s).strip().lower().encode("utf-8")).hexdigest()
            for s in df["sentence"].tolist()
        ]

    # Deduplicate globally by normalized sentence text before stratified sampling
    df = df.drop_duplicates(subset=["sentence_sha256"], keep="first").reset_index(drop=True)

    # Compute exact population counts N_h per stratum
    pop_counts: dict[str, int] = df["stratum"].value_counts().to_dict()
    targets: dict[str, int] = {}
    for st in strata_priority:
        name = str(st["name"])
        n_pop = int(pop_counts.get(name, 0))
        targets[name] = min(n_pop, int(st["target_count"]))

    # Top up any shortfall proportionally from strata with spare capacity to hit target_total
    deficit = target_total - sum(targets.values())
    if deficit > 0:
        for st in strata_priority:
            if deficit <= 0:
                break
            name = str(st["name"])
            spare = int(pop_counts.get(name, 0)) - targets[name]
            add = min(spare, deficit)
            targets[name] += add
            deficit -= add

    sampled_parts: list[pd.DataFrame] = []
    for st in strata_priority:
        name = str(st["name"])
        n_take = targets.get(name, 0)
        if n_take <= 0:
            continue
        sub = df[df["stratum"] == name].copy()
        n_pop = int(len(sub))

        # Exact stratified simple random sample without replacement within each stratum so
        # inclusion probability is pi_i = n_take / n_pop and IPW weight = n_pop / n_take is exact.
        chosen_indices = [
            int(i) for i in rng.choice(sub.index.to_numpy(), size=n_take, replace=False)
        ]

        picked = sub.loc[chosen_indices].copy()
        picked["N_stratum"] = n_pop
        picked["n_stratum"] = n_take
        picked["ipw_weight"] = float(n_pop) / float(n_take)
        sampled_parts.append(picked)

    sampled = pd.concat(sampled_parts, ignore_index=True)

    # Randomise row order BEFORE assigning blind IDs so strata are invisible from position
    if bool(cfg.get("shuffle_rows", True)):
        order = rng.permutation(len(sampled))
        sampled = sampled.iloc[order].reset_index(drop=True)

    sampled["sentence_id"] = [f"{prefix}{i + 1:03d}" for i in range(len(sampled))]

    blind_df = pd.DataFrame(
        {
            "sentence_id": sampled["sentence_id"],
            "sentence": sampled["sentence"],
            "label": "",
        }
    )

    key_cols = [
        "sentence_id",
        "stratum",
        "N_stratum",
        "n_stratum",
        "ipw_weight",
        "ticker",
        "cik",
        "sector",
        "filing_date",
        "usable_open_date",
        "accession_numbers",
        "eligible_items",
        "source_part",
        "sentence_sha256",
    ]
    for col in key_cols:
        if col not in sampled.columns:
            sampled[col] = ""
    key_df = sampled[key_cols].copy()
    return blind_df, key_df
