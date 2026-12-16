*Written before the held-out run; held-out results are in README §2.1.*

# Module 1 Note: Data Layer (`src/whenpairs/data/`)

## 1. What This Module Does
Module 1 constructs a look-ahead-free, point-in-time (PIT) security master and price/rate dataset for the development period (`2010-01-01` to `2021-12-31`), strictly blocking any held-out data (`2022-01-01` onwards) until the freeze tag `p2-heldout-frozen` exists.

- **`calendar.py`**: Extracts the canonical NYSE trading calendar directly from frozen `SPY` development dates (`extract_spy_calendar`), maps close signals to next-session opens (`next_trading_day`), and generates the 22 non-overlapping 6-month trading windows paired with 12-month trailing formation windows (`generate_walkforward_windows`).
- **`universe.py`**: Reads the active sector list dynamically from `configs/universe.yaml`, loads pinned `fja05680/sp500` PIT snapshots (commit `a2430f2af0c79ddf0748e91de11bdeb1616ab5a7`), splits multi-entity tickers by SEC CIK (`split_multi_entity_ticker`), assigns entity sectors via **static verified sector per entity plus explicit listed PIT exceptions** (enforced by `verify_gics_invariance_across_snapshots` across archived 2010–2021 Wikipedia snapshots, with frozen SIC fallback only when no archived GICS record exists), maps verified CIK-continuity and successor renames while blocking recycled tickers (`resolve_price_query_ticker`), and computes authoritative formation-window ticker-level and pair-level survivorship metrics (`compute_formation_coverage`).
- **`prices.py`**: Downloads auto-adjusted Open and Close on a shared adjustment basis (`download_dev_prices`), enforces an automatic Stooq-vs-`yfinance` adjustment-basis merge gate on `AEP` (`merge_manual_stooq_with_gate`, refusing to merge if missing or incompatible), outputs per-series source provenance (`series_sources_dev.parquet`: `yfinance` / `stooq` / `cik_mapped` / `successor_mapped` / `missing`), rejects and logs individual non-positive ticker-days (`<= 0` → `NaN`) without aborting the run, flags $>50\%$ single-day moves for human review without auto-removing them (`validate_and_flag_prices`), forward-fills **interior gaps only** up to a maximum of 5 trading days while leaving post-delisting values strictly `NaN` (`align_and_forward_fill`), detects truncated exits (`detect_truncated_exits`), computes daily cash returns from 3-month T-bills (`download_dev_tbill`), and hashes both processed Parquets and the raw pinned PIT CSV (`write_data_manifest`).

---

## 2. Mathematics & Exact Metric Definitions

1. **Daily Cash Return from Annualized 3-Month T-Bill Yield ($y_t$ in %):**
   $$r_{f,t} = \left(1 + \frac{y_t}{100}\right)^{1/252} - 1$$
2. **Formation-Window Ticker Missing Rate (30% Sector Drop Rule Trigger):**
   For each formation window $w \in \{1, \dots, W\}$ ($W = 22$) with formation date $f_{\text{end}}(w)$, let $M_w$ be the number of PIT sector members on $f_{\text{end}}(w)$, $I_w$ be confirmed late IPOs/spin-offs (`insufficient_history_ipo`), $E_w = M_w - I_w$ be the eligible base, and $U_w$ be the count with $>5$ missing days in $[f_{\text{start}}(w), f_{\text{end}}(w)]$, where a **missing day** is any formation trading day without a real observation (including forward-filled days, `NaN`, or non-positive cells):
   $$\text{MissingRate}_{\text{ticker}} = \frac{1}{W}\sum_{w=1}^{W} \frac{U_w}{E_w}$$
3. **Formation-Window Pair Missing Rate (Quadratic Attrition):**
   With $F_w = E_w - U_w$ eligible tickers found in window $w$, candidate within-sector pairs scale as $\binom{n}{2} = \frac{n(n-1)}{2}$:
   $$\text{MissingRate}_{\text{pair}} = \frac{1}{W}\sum_{w=1}^{W} \left(1 - \frac{\binom{F_w}{2}}{\binom{E_w}{2}}\right)$$

---

## 3. Design Choices & Rejected Alternatives

| Design Choice | Why Chosen | Alternative Rejected & Why |
|---|---|---|
| **Static verified sector per entity + listed PIT exceptions, verified by archived-snapshot invariance check** | `verify_gics_invariance_across_snapshots` scanned `770` unique tickers across `2010, 2012, 2015, 2018, 2021` Wikipedia snapshots and confirmed **0 unlisted GICS changes**; all 6 changes (`CVS`, `EQT`, `NU`, `OKE`, `QEP`, `WEC`) plus 2023 discounter moves (`DG`, `DLTR`, `TGT`) are explicitly encoded in `universe.yaml`. | Unchecked live 2026 GICS (leaks 2018 `CVS` and 2023 `DG`/`DLTR`/`TGT` reclassifications) or ad-hoc per-date heuristics without invariance assertions. |
| **Whole-gap interior forward-fill (`<= 5` days only), never post-delisting** | Fills brief interior halts ($\le 5$ consecutive trading days) between real observations (`is_ffilled=True`, forbidding signals/fills); any interior gap $> 5$ days stays **entirely `NaN`** (`is_ffilled=False`, zero partial fill), and all post-delisting dates stay strictly `NaN` so the delisting rule triggers cleanly. | Unbounded `.ffill()` or `ffill(limit=5)` partial fills, which create phantom flat-price plateaus before holes or after delistings. |
| **Mandatory `AEP` Stooq merge gate + per-series provenance table** | Blocks silent mixing of split-only Stooq prices with total-return `yfinance` prices (critical in 3–5%-yield sectors) and tracks exact source per series (`yfinance`, `stooq`, `cik_mapped`, `successor_mapped`, `missing`). | Merging Stooq CSVs without an automated overlap drift check. |
| **Pinned `fja05680/sp500` commit (`a2430f2a...`) + raw file hashed in manifest** | Guarantees bit-for-bit reproducibility even if upstream `master` changes. | Fetching unpinned `master` branch dynamically. |
| **Reject & log individual `<= 0` cells; flag $>50\%$ moves without removal** | One vendor glitch doesn't abort a 100-ticker run, while real crashes (`PCG` `-52.4%` Jan 2019, `APA` `-53.9%` & `OXY` `-52.0%` Mar 2020) are preserved intact. | Crashing on one cell or winsorizing/clipping $>50\%$ moves (which removes genuine tail risk). |
| **Verified renames & successors + multi-entity CIK split** | `BBT→TFC`, `BHGE→BKR`, `KFT→MDLZ`, `NU→ES` (same CIK) and `HFC→DINO` (`8-K12B` successor `2022-03-14` + continuous `yfinance`); `GAS` split by CIK into Nicor (`0000072020`) and AGL (`0001004155`). Recycled tickers blocked. | Ticker-only joins silently trade wrong modern companies (`EP`, `BBT`, `STI`, `CEG`, `SE`, `SII`, `POM`, `TE`, `NE`). |

---

## 4. Authoritative Post-Step-A Coverage Baseline (Pre-Stooq)

Computed directly via Module 1's `compute_formation_coverage` (`22` formation windows, `2010-01-01` to `2021-12-31`; supersedes the earlier pre-Step-A audit JSON):

| Sector | Mean Window Ticker Missing % (30% Rule) | Mean Window Pair Missing % | IPO-Ineligible Ticker-Windows | Pre-Stooq 30% Decision |
|---|---:|---:|---:|---|
| **Utilities** | **13.69%** | 25.22% | 0 | PASS |
| **Energy** | **36.36%** | 59.37% | 7 | EXCEEDS 30% (Drop Candidate) |
| **Financials_Banks** | **13.72%** | 26.23% | 0 | PASS |
| **Consumer_Staples** *(replacement)* | **16.83%** | 30.23% | 1 | PASS |

- **Source provenance (pre-Stooq):** `106` `yfinance`, `4` `cik_mapped` (`TFC`, `BKR`, `MDLZ`, `ES`), `1` `successor_mapped` (`DINO`), `47` `missing`, `0` `stooq`.
- **QC summary:** `0` rejected non-positive cells; `6` flagged $>50\%$ single-day moves (`PCG` Jan 2019 `-52.4%`/`+74.6%`, `APA` `-53.9%` & `OXY` `-52.0%` Mar 2020, `NBR` `+51.1%` & `RIG` `+50.6%` Jun 2020 — all genuine market events).

---

## 5. Known Limitations & P2-2 Closure
1. **P2-2 Stooq probe (`2026-12-15`):** `0/12` recovered (`SIVB`, `SBNY`, `FRC`, `CMA`, `PXD`, `MRO`, `HES`, `CTRA`, `COG`, `NBL`, `CXO` unavailable; `NFX` recycled to an unrelated ETF; `XOM` positive control found; scripted CSV returns `"Access denied"`). `data/manual_prices/` remains empty and the `AEP` merge gate is skipped (nothing merged). Energy (`36.36% > 30%`) is dropped to the README survivorship case study and replaced by Consumer Staples (`16.83%`).
2. Yahoo Finance deletes entire delisted price series (`missing_entirely`, including retroactive post-2021 delistings) rather than truncating them; empirical truncated exits are `0`, so delisting-exit scenarios are verified on synthetic truncated exits and explain identical empirical results across the 3 scenarios in the README.
3. `download_dev_tbill` catches only network/HTTP errors (`RequestException`), records provenance (`fred_DTB3` / `fred_DTB3_manual` / `yahoo_IRX`), and `write_data_manifest` refuses to freeze unless the T-bill series came from authentic FRED `DTB3` (`fred_DTB3` or `fred_DTB3_manual`; `yahoo_IRX` is disallowed for freeze).
4. `data/MANIFEST.sha256` is frozen at **v1.1** (`tbill_source: fred_DTB3`) for the 3 active sectors (`Utilities`, `Financials_Banks`, `Consumer_Staples`) after removing non-target SIC-fallback leaks (`ECL`, `DPZ`, `COF`; see `docs/data_changelog.md`). Updated v1.1 active-sector mean ticker missing rates: Utilities `13.69%`, Financials_Banks `14.57%`, Consumer_Staples `17.30%` (Energy archived case study unchanged at `36.36%`).
