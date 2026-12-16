# Data & Backtest Changelog (`data/MANIFEST.sha256` & Engine Versions)

## Held-Out Attempt 1 Crash & Wikipedia Table-Selector Fix — 2026-12-16
- **Attempt 1 outcome (`p2-heldout-frozen-attempt1`, commit `ce90026`):** `scripts/run_heldout.py` failed loudly at Step 2 (`patch_membership_gap_from_wikipedia`, 0.7 seconds into the run) because Wikipedia split the S&P 500 Changes table off `List_of_S%26P_500_companies` onto its own dedicated article (`Historical_components_of_the_S%26P_500`), leaving a navbox table (`v · t · e S&P 500 companies`) at `tables[1]` on the main page where the parser had hardcoded `tables[1]`.
- **Zero held-out data contamination:** The crash occurred purely at Step 2 S&P 500 membership metadata parsing, strictly before any held-out Yahoo prices, FRED T-bill rates, SEC 8-K filings, pair formations, or backtest returns were downloaded or computed. `docs/heldout/heldout_attempts.json` preserves Attempt 1 intact.
- **Parser-only fix (zero changes to strategy logic, configs, thresholds, $\tau$, or M2 weights):** Added `WIKIPEDIA_SP500_CHANGES_URL` (`https://en.wikipedia.org/wiki/Historical_components_of_the_S%26P_500`) in `scripts/run_heldout.py` so Constituents are always fetched from `List_of_S%26P_500_companies` and Changes are always fetched from `Historical_components_of_the_S%26P_500` (both via the same Wikimedia-compliant User-Agent, 3-attempt retry with backoff, and fail-loudly checks, with both URLs logged to `membership_gap_patch.md`). Updated `parse_wikipedia_gics_map` and `patch_membership_gap_from_wikipedia` to select tables by HTML `id` (`attrs={"id": "constituents"}` and `attrs={"id": "changes"}`, `flavor="lxml"`) first, falling back to scanning all HTML tables by flattened column headers and still raising loudly if none match. Covered by `test_wikipedia_parser_handles_navbox_before_changes_and_two_level_headers` and the mocked E2E contract test in `tests/test_heldout_guard.py`.

---

## Pre-Heldout Amendment: Placebo Minimum Cell Pool Size (`>= 5`) — 2026-12-16
- **Rule amended strictly before touching any held-out (`2022–2026`) data:** In `src/whenpairs/veto/placebo.py`, if a `(sector, month, spread_vol_tercile)` cell has fewer than `5` available non-vetoed slot-eligible candidates, widen through the existing fallback hierarchy `(sector, month) → (sector, window, spread_vol_tercile) → (sector, window) → global` until at least `5` available candidates exist.
- **Dev vs. Held-out treatment:** Recorded in `configs/strategy.yaml`. The unguarded dev placebo run (`docs/module_6_placebo_dev.json`) remains the recorded dev outcome (RQ5 dev = `inconclusive`, with the tiny-cell caveat explicitly documented and the `98.3th` percentile never cited as evidence); the `min_cell_pool_size = 5` run on dev is saved separately as a **labelled sensitivity** (`docs/module_6_placebo_min5_sensitivity_dev.json`). Held-out (`scripts/run_heldout.py`) uses `min_cell_pool_size = 5`. Trial count `N = 77` is unchanged.

---

## Module 6 Placebo v1.1 (Exact Slot-Eligible Candidate Pool, Net-Trade Diagnostics & Deterministic Parallel Execution) — 2026-12-16
- **Archived v1 outputs:** Saved initial Module 6 placebo outputs (`module_6_placebo_dev.json`, `module_6_placebo_reps_dev.csv`, `module_6_placebo_dist.png`) to `docs/superseded/module_6_placebo_v1/`.
- **Root-cause diagnostic on v1 downward shift (`placebo p50 = -0.9449` vs. `base = -0.9159`):**
  - Verified that on dev data, exact slot-eligible entry attempts (`entry_veto_fn` calls when always `False`, i.e., `len(pending_entries) < projected_avail_slots`) equal **`2,065`**, identical to entered `base_trades` (`2,065`; `0` open-halt dropouts), and `20/21` vetoed episodes were exact base entries (the 21st, `W14 PEP/PM 2017-10-19`, arose only because vetoing its `2017-07-26` entry prevented a July stop-loss lockout).
  - The `-0.0294` Sharpe shift (`-0.9159 -> -0.9453`) was driven `~96%` by **tiny matched `(sector, month, spread_vol_tercile)` cells**: `14/21` (`67%`) cells had `pool_n <= 4` (median `3`, including `pool_n = 1` and `pool_n = 2` cells where 2 vetoes drew deterministically from 2 winning trades), giving a positive expected dropped-trade PnL sum of `+0.00449` across the 21 cells (vs. `-0.00154` for 21 average base trades), which translates to `-0.0281` annualised Sharpe.
- **Mechanics & engineering upgrades (no change to $\tau$, veto grid, or `N = 77`):**
  1. `placebo.py` now extracts the candidate pool directly from `engine.py`'s exact slot-eligible entry-attempt stream (`collect_slot_eligible_entry_candidates`, so even on held-out data with any halted next-open, veto and placebo act on the mathematically identical population) with identical Option A episode disarm.
  2. Records `distinct_episodes_skipped`, `n_trades`, `net_trades_removed_vs_base`, `placebo_mean_delta_sharpe_vs_base`, and cell-pool size diagnostics for both veto and placebo.
  3. Vectorized fast array lookups inside `run_window_backtest` + deterministic `np.random.SeedSequence` parallel execution across CPU cores (`ProcessPoolExecutor`), cutting 1,000-rep runtime by ~15× with verified bit-for-bit serial-vs-parallel equality.
  4. Added unit tests proving (a) placebo skipping the exact veto episodes reproduces the veto backtest bit-for-bit, and (b) 20-rep parallel run matches serial bit-for-bit.

---

## Pre-Module-6 Veto/Placebo Decision & Stage 5B Tie-Safe ECE Fix — 2026-12-15
- **RQ5 Entry Veto & Matched Placebo Rule (decided before computing any veto/placebo P&L):**
  - **Veto rule = Option A (episode disarm):** A vetoed candidate entry disarms the pair until a real (non-forward-filled) close satisfies $|z_t| \le z_{\text{out}}$ or $z_t$ changes sign versus the blocked signal ($z_t \cdot z_{\text{blocked}} < 0$), identical to the `EXIT_TIME_STOP` reset rule. Chosen for mechanical consistency and exact 1-to-1 matched placebo equivalence (not for its count).
  - **Placebo symmetry:** Every matched placebo skip applies the exact same Option A episode disarm rule.
  - **Dynamic $\ge 20$ gate:** The $\ge 20$ vetoed-trades threshold counts **distinct vetoed episodes in the actual dynamic backtest** (not the static count on the unvetoed ledger). If no $\tau \in \{-0.1, -0.2, -0.3, -0.4, -0.5\}$ reaches 20 distinct dynamic episodes, RQ5 is strictly **`inconclusive`** with zero changes to rules, $\tau$, or filing-score aggregation; a 1,000-repetition placebo at $\tau = -0.1$ is run solely under the mandatory label **`"underpowered diagnostic, not evidence"`**.
  - Recorded in `configs/strategy.yaml` and logged as a design-decision run in MLflow (`mlruns/mlflow.db`).
- **Stage 5B Tie-Safe Permutation-Invariant ECE Fix (`src/whenpairs/nlp/calibration.py`):**
  - Fixed `compute_equal_mass_ece` so observations with identical top-label confidence are grouped into the same bin (rather than split arbitrarily across bins in input row order, which had inflated `M1`'s PhraseBank ECE on tied zero-hit sentences). Verified with a permutation-invariance unit test; recomputed all Stage 5B ECEs and `B = 10,000` RQ3 paired sentence bootstrap CIs (`docs/module_5b_rq3_bootstrap_cis.csv`).

---

## Pre-EDGAR/NLP & Evaluation Design Decisions — 2026-12-15
- **RQ4 & RQ5 Trade-Set Decision (recorded before touching any EDGAR or NLP data):**
  - **RQ1 & RQ2:** `bh` remains primary at `(z_in=1.5, z_out=0.5, z_stop=3.0)`.
  - **RQ4 (stop-out model) & RQ5 (entry veto + matched placebo):** use the **`naive` trade set at the same BH-selected setting `(1.5, 0.5, 3.0)`** (`2,065` dev trades, `571` stop-outs; NOT naive's own best setting). Reason: `bh` has only `10` dev stop-outs (`< 30` required by RQ4), so RQ4 on `bh` alone is inconclusive by construction. `bh` RQ4/RQ5 results will still be reported as a secondary analysis (labelled `inconclusive` when below minimum counts).
  - **README framing caveat:** Any RQ5 veto gain on the `naive` book is interpreted as reducing losses on a broad pairs book, not as creating a profitable strategy.
- **RQ1 DSR Primary Gate Decision (`2026-12-15`):**
  - Primary RQ1 gate uses conservative **`DSR(N_raw) > 0.95`** (with `N_raw = 72` cumulative logged trials on dev), reporting `DSR(N_eff)` alongside (computed via the eigenvalue participation ratio of the $72 \times 72$ trial excess-return correlation matrix). Reason: the spec explicitly lists `effective N` as an estimate.
  - Both decisions are frozen in `configs/strategy.yaml` and logged as a design-decision run in MLflow (`mlruns/mlflow.db`).

---

## Engine v1.1 (`v1.1_time_stop_reset`) — 2026-12-15 (Module 3 Time-Stop Re-Entry Churn Fix)

### What Changed & Why
- **Mechanics bug fixed:** Auditing the initial Module 3 (`v1.0`) trade ledger showed that after `EXIT_TIME_STOP`, a pair with an un-reverted spread (`|z| >= z_in`) re-entered immediately the next open (e.g., `CMS/XEL` in `W03_201101_201112` churned 8 consecutive trades in one episode).
- **Rule implemented (before re-run, applied identically to `naive`, `bh`, `by`):** After `EXIT_TIME_STOP`, the pair is disarmed until a real (non-forward-filled) close satisfies $|z_t| \le z_{\text{out}}$ or $z_t$ changes sign versus the trade's `entry_z` ($z_t \cdot z_{\text{entry}} < 0$). Covered by `test_time_stop_disarm_prevents_cms_xel_churn_and_resets_on_reversion_or_sign_flip` in `tests/test_backtest_engine.py`.
- **Superseded archive & honest trial count:** Pre-fix `v1.0` Module 3 tables archived in `docs/superseded/module_3_pre_timestop_reset/`. All 36 pre-fix trials remain in `mlruns/mlflow.db` (`is_selection_trial=true`), so cumulative selection trials for Deflated Sharpe Ratio are **`N = 72`** (`36` pre-fix + `36` post-fix).
- **Primary-rule outcome (unchanged rule, updated winning setting):** `2/12` BH settings still reach $\ge 50$ dev trades (`54` at `1.5/0.5/3.0`, `62` at `1.5/0.5/4.0`); `bh` stays primary with winning setting `z_in=1.5, z_out=0.5, z_stop=3.0` (`54` trades, `ann_sharpe = -0.185`). `data/MANIFEST.sha256` (v1.1) is untouched.

---

## v1.1 — 2026-12-15 (Classification Bug Fix: Remove `ECL`, `DPZ`, `COF`)

### What Changed & Why
During Module 2 inspection of BH-selected pairs, `ECL/WMT` appeared in `W13_201601_201612`. A full 113-entity classification audit across all three active sectors (`Utilities`, `Financials_Banks`, `Consumer_Staples`) against archived 2010–2021 Wikipedia S&P 500 GICS Sector and Sub-Industry snapshots (`docs/active_sectors_classification_audit.csv`) identified **exactly 3 non-removed S&P 500 entities** that had leaked in via the SEC SIC fallback (`classification_source == "sec_sic_removed"`, `removed_in_dev == "no"`) despite having archived non-target GICS classifications:

| Removed Ticker | Company | Erroneous Bucket | True Archived GICS Sector / Sub-Industry | SEC SIC |
|---|---|---|---|---|
| `ECL` | Ecolab | `Consumer_Staples` | **Materials** / Specialty Chemicals | `2840` |
| `DPZ` | Domino's Pizza | `Consumer_Staples` | **Consumer Discretionary** / Restaurants | `5140` |
| `COF` | Capital One | `Financials_Banks` | **Financials** / Consumer Finance | `6021` |

Zero other non-target names were found across all remaining 110 active-sector entities (confirmed absent: `AXP`, `DFS`, `SYF`, `SCHW`, `STT`, `BK`, `NTRS`, `BLK`, `GS`, `MS`; `DG`/`DLTR`/`TGT` remain excluded in `configs/universe.yaml` for 2010–2021; `CVS` remains cut off strictly before `2018-09-24`; all 6 genuine `sec_sic_removed` entries — `CCEP`, `KDP`, `FHN`, `BJS`, `CPGX`, `HFC` — have `removed_in_dev == "yes"`).

### Root-Cause & Governance Fixes Applied
1. Fixed `scripts/audit_p2_2_coverage.py` so the SIC fallback is skipped whenever a ticker has any archived/current GICS record.
2. Added regression test `test_active_entity_table_has_no_non_target_or_active_sic_leaks` in `tests/test_universe_pit.py`.
3. Dropped `ECL`, `DPZ`, `COF` deterministically from the existing v1.0 Parquets (`open_prices_dev.parquet`, `close_prices_dev.parquet`, `is_ffilled_dev.parquet`, `series_sources_dev.parquet`) **without re-downloading from Yahoo Finance**, preserving every remaining price series bit-for-bit identically.
4. Added `docs/p2_2_clean_audit_tickers.csv` (`167` rows) into `data/MANIFEST.sha256` so the canonical entity table is hash-locked alongside the Parquet data.

### Impact on 30% Coverage Decision (Unchanged)
| Sector | v1.0 Mean Ticker Missing % | v1.1 Mean Ticker Missing % | v1.1 Mean Pair Missing % | 30% Rule |
|---|---:|---:|---:|---|
| `Utilities` | 13.69% | **13.69%** | 25.22% | PASS (Active) |
| `Financials_Banks` | 13.72% | **14.57%** | 27.77% | PASS (Active) |
| `Consumer_Staples` | 16.83% | **17.30%** | 30.98% | PASS (Active) |
| `Energy` *(archived case study)* | 36.36% | **36.36%** | 59.37% | EXCEEDS 30% (Dropped) |

### SHA-256 Diff (`v1.0` → `v1.1`)
- `close_prices_dev.parquet`: `69075d70980d...` → `c5b68dd49d09...` (`107 → 104` cols)
- `open_prices_dev.parquet`: `f54c99fc7505...` → `dbed0d45fd9f...` (`107 → 104` cols)
- `is_ffilled_dev.parquet`: `4cb905ddefc8...` → `0af8e3ea24bc...` (`107 → 104` cols)
- `series_sources_dev.parquet`: `cd6c11ca90cd...` → `532d76d83210...` (`108 → 105` rows; `77` yfinance, `3` cik_mapped, `24` missing, `1` fred_DTB3)
- `docs/p2_2_clean_audit_tickers.csv`: *(newly added to manifest)* `aa45c4cac236...` (`167` rows)
- Unchanged (`pit_snapshots_dev.parquet`, `spy_calendar.parquet`, `tbill_daily_dev.parquet`, `raw/fja05680_sp500_historical.csv`): **identical SHA-256**.

---

## v1.0 — 2026-12-15 (Initial Development Freeze)
- Initial development freeze (`2010-01-01` to `2021-12-31`) for active sectors `Utilities`, `Financials_Banks`, `Consumer_Staples` after P2-2 Stooq closure (`0/12` recovered) and FRED `DTB3` T-bill verification (`tbill_source: fred_DTB3`).
