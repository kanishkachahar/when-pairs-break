*Written before the held-out run; held-out results are in README §2.1.*

# Module 5A Note: SEC EDGAR 8-K Ingestion, Timing & Blind Domain Sampling (`src/whenpairs/data/edgar.py`, `src/whenpairs/nlp/sentences.py`)

## 1. What Stage 5A Does
Stage 5A builds the strictly look-ahead-free development-period SEC Form 8-K corpus (`<= 2021-12-31`), extracts eligible prose sentences from 8-K bodies and Exhibit 99.1 press releases, hashes all raw and processed artifacts into `data/EDGAR_MANIFEST.sha256`, and exports the shuffled blind 180-sentence labelling sheet (`docs/domain_labels/domain_8k_to_label.csv`) for manual annotation **before** any NLP model is trained or run (Stage 5B).

- **`src/whenpairs/config.py`**: Loads `SEC_USER_AGENT` strictly from git-ignored `.env` (`load_dotenv`, `get_sec_user_agent`); plaintext email removed from `configs/filings.yaml` (replaced with `user_agent_env_var: "SEC_USER_AGENT"` and committed `.env.example`).
- **`src/whenpairs/data/edgar.py`**:
  - `RateLimitedSECSession`: Thread-safe global rate limiter capped at `<= 7 req/s` (strictly below SEC's `10 req/s` fair-access limit), exponential backoff on `429`/`5xx`, atomic write-and-rename persistent disk cache under `data/raw/edgar/` (`13,154` files, `1.41 GB`).
  - `get_naive_cik_active_windows`: Maps all `77` unique entities in surviving `naive` pairs (covering `100%` of `BH` and `BY`) to **`76` canonical SEC CIKs** via Module 1's entity table (`0` missing CIKs; recycled tickers blocked; `BBT`/`TFC` unified under CIK `0000092230`), collecting each CIK's active trading windows plus `[-5, +20]` trading-day lookback/event-study buffers strictly `<= 2021-12-31`.
  - `parse_acceptance_timestamp_et` & `acceptance_to_usable_trading_day`: Converts SEC submissions JSON `acceptanceDateTime` (empirically verified against raw SEC SGML `<ACCEPTANCE-DATETIME>` headers across both EST and EDT and both 2012 archive and 2021 recent files to be exact UTC) into `America/New_York` (DST-aware via `zoneinfo`) and maps each filing to the **first NYSE trading day whose `09:30:00 ET` open is strictly after acceptance**.
  - `is_filing_usable_for_close_signal`: Enforces the **deliberately conservative** rule `usable_open_date <= signal_date` (within `0 <= lag <= 5` trading days). Because strategy signals are evaluated at day-$t$ close (`16:00 ET`) for day-$(t+1)$ open fills, pre-market day-$t$ filings (`< 09:30 ET`) are usable at day-$t$ close, after-hours day-$t$ filings (`>= 16:00 ET`) are strictly blocked from day-$t$ close (zero look-ahead), and intraday day-$t$ filings (`09:30–16:00 ET`) wait until day-$(t+1)$ close (avoiding race conditions on `13:00 ET` NYSE half-days).
  - `fetch_company_8k_index`, `fetch_filing_texts`, `deduplicate_and_merge_same_day_filings`, `write_edgar_manifest`: Paginates `recent` + overlapping archive JSONs, enforces `enforce_dev_cutoff`, keeps eligible items (`1.01, 1.02, 1.03, 2.02, 2.05, 2.06, 4.02, 5.02, 8.01`), drops `8-K/A` when an original `8-K` exists, fetches primary HTML + Exhibit `99.1` (verified `189/189 = 100%` recall for the body `"99.1"` pre-check), collapses source-HTML 80-column soft wraps inside `<p>` tags, removes exact-hash duplicates per CIK, and merges same-day filings by CIK.
- **`src/whenpairs/nlp/sentences.py`**:
  - `extract_eligible_sentences`: Strips leading bullet characters (`•, -, *`, etc.), enforces `8–120` words and terminal prose punctuation, rejects table-like lines (`> 50%` digits/symbols or multi-column numeric rows), SEC headers/signature blocks/EDGARizer cover lines, exhibit-index numbering (`^\s*(?:Exhibit\s+)?\d{1,3}\.\d{1,3}...` with prose-unit lookahead so numeric prose like `"15 percent of generation capacity..."` and `"$450 million..."` is preserved) and standalone exhibit/document titles, fragments (lowercase start, closing quote/paren start, parenthesized clause markers like `(xiii)`, unbalanced delimiters, trailing broken abbreviations), and extended PSLRA forward-looking safe-harbour (`"forward-looking statements"`, `"differ materially"`, generic COVID/uncertainty boilerplate).
  - `sample_blind_domain_set`: Performs exact stratified simple random sampling (`36` sentences from each of `5` mutually exclusive item-group strata = `180` sentences), computes exact Horvitz–Thompson inverse-probability weights `ipw_weight = N_stratum / n_stratum` ($\sum w_i = N_{\text{pop}} = 200{,}440$), shuffles rows with `seed = 42` before assigning blind IDs `S001..S180`, and writes `docs/domain_labels/domain_8k_to_label.csv` (`sentence_id, sentence, label` only) and `docs/domain_labels/domain_8k_key.csv` (full metadata + IPW weights).

---

## 2. Pre-Registered NLP Rules Locked Before Stage 5B (`configs/nlp.yaml`, `2026-12-15`)
- **Model selection rule:** Best **PhraseBank validation Macro-F1**, fixed regardless of domain-set results.
- **Filing score definition (Spec Section 2.7, p. 11):** Mean over eligible sentences of `P(positive) − P(negative)` from the validation-selected model; single most-negative sentence score per filing stored as secondary diagnostic & dashboard hover feature.
- **RQ4 feature (Spec Section 2.6, p. 10 verbatim):** *"an indicator of an eligible filing on either leg in the previous $k = 5$ trading days, and **the most negative filing score among them** (0 if none)"* (`min` over filings in 5-day lookback of each filing's mean sentence score).
- **RQ5 veto $\tau$ (Spec Section 2.7, p. 12 verbatim):** *"Do not open a trade if either leg has a **filing score** below $\tau$ in the previous $k = 5$ trading days"* (uses the same per-filing mean aggregate score).
- **Domain-set version control choice:** `docs/domain_labels/domain_8k_labelled.csv` and `docs/domain_labels/domain_8k_key.csv` are **committed to git** (small ~35 KB public-SEC-filing text) **and** hashed in `data/EDGAR_MANIFEST.sha256` once returned.

---

## 3. Stage 5A Development Corpus Summary (`<= 2021-12-31`)

Saved in [module_5a_edgar_counts.json](../module_5a_edgar_counts.json) and hashed in [EDGAR_MANIFEST.sha256](../../data/EDGAR_MANIFEST.sha256):

- **Hard cutoff check:** `dev_cutoff = 2021-12-31` | `max_filing_date_observed = 2021-12-23` | `max_usable_open_date_observed = 2021-12-27` | **`cutoff_check_passed = true`**.
- **Fetch completeness:** **`6,807 / 6,807` (`100.0%`, `0` HTTP failures)** across `76` CIKs → **`6,605`** deduplicated, same-day-merged 8-K events (`2,396` with Exhibit `99.1`).
- **Pre-labelling sentence-filter cleanup (before any labelling or model scoring):**
  - **Before cleanup:** `316,494` total / `224,963` unique eligible sentences.
  - **After cleanup:** **`279,297`** total (`-37,197`, `-11.75%`) / **`200,440`** unique eligible sentences (`-24,523`, `-10.90%`).
  - **Updated IPW strata (`n = 36` each, `seed = 42`, $\sum w_i = 200{,}440$):**
    - `distress_restructure_nonreliance`: `3,651` → `3,297` (`ipw = 91.58`)
    - `material_agreements`: `13,746` → `11,950` (`ipw = 331.94`)
    - `officer_director_changes`: `26,738` → `24,227` (`ipw = 672.97`)
    - `earnings_results`: `117,031` → `103,401` (`ipw = 2,872.25`)
    - `other_events`: `63,797` → `57,565` (`ipw = 1,599.03`)
- **Empirically verified UTC $\to$ ET conversions (JSON vs. live SEC SGML `<ACCEPTANCE-DATETIME>`):**
  - `2012-12-03` (archive, EST): `22:00:45.000Z` $\leftrightarrow$ `17:00:45 ET`
  - `2021-10-28` (recent, EDT): `11:00:10.000Z` $\leftrightarrow$ `07:00:10 ET`
  - `2021-12-08` (recent, EST): `14:55:40.000Z` $\leftrightarrow$ `09:55:40 ET`

---

## 4. Known Limitations
1. A few boilerplate/exhibit-title sentences with standard terminal periods (e.g., `"The Purchase Agreement contains certain customary representations..."`) legitimately pass automated heuristics and are labelled `neutral` per `docs/labelling_guide.md`.
2. Conservative `usable_open_date <= signal_date` delays intraday (`09:30–16:00 ET`) filings by one session relative to a same-day `16:00 ET` close check, eliminating any early-close half-day look-ahead risk at the cost of a small latency conservatism.
3. Because Yahoo Finance lacks price history for completely delisted stocks, the 76 naive-selected CIKs exclude those `missing_entirely` companies (already documented in Module 1).
