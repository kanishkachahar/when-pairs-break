*Written before the held-out run; held-out results are in README §2.1.*

# Module 2 Note: Pair Discovery, Cointegration, Hedge Ratios, OU Half-Life & Selection (`src/whenpairs/pairs/`)

## 1. What This Module Does
Module 2 implements the complete look-ahead-free pair discovery, multiple-testing selection, static hedge estimation, Ornstein-Uhlenbeck (OU) half-life estimation, and deterministic ranking pipeline for each 12-month walk-forward formation window (`W = 22` development windows across `2010-01-01` to `2021-12-31`).

- **`candidates.py`**: Evaluates formation eligibility strictly inside `[form_start, form_end]` (`get_eligible_formation_entities`) and generates all unordered within-sector pairs `(A, B)` with alphabetical ordering `A < B` (`generate_within_sector_pairs`). Point-in-time (PIT) S&P 500 membership is checked on `form_end`; a **missing day** is explicitly any formation trading day without a real observation, including forward-filled days (`is_ffilled == True`) and `NaN`/non-positive cells (at most `5` missing days allowed; trading-window data is never inspected).
- **`coint.py`**: Runs two-step Engle-Granger cointegration tests (`run_engle_granger`, `test_candidate_pairs`) using `statsmodels.tsa.stattools.coint(..., trend="c", autolag="AIC")` with MacKinnon asymptotic p-values on overlapping real (non-forward-filled) formation log-prices. **Direction is explicitly alphabetical `A` regressed on `B`** (`log_p_a` as `y0`, `log_p_b` as `y1`).
- **`hedge.py`**: Fits the static OLS hedge ratio (`fit_static_ols_hedge`) in the **exact same direction as Engle-Granger (`A` on `B`, alphabetical)**, computes the formation spread moments, gross-exposure-1 dollar leg weights, and the $\hat\beta \in [0.2, 5.0]$ plausibility filter.
- **`ou.py`**: Fits discrete-time AR(1) mean reversion and OU half-life (`fit_ou_half_life`) with a **consecutive-real-day guard** (only adjacent trading-calendar pairs `(t-1, t)` where both days are real non-forward-filled observations enter the regression), a strict $0 < b < 1$ guard before taking $-\ln(b)$, and the half-life filter $[1, 63]$ trading days.
- **`selection.py`**: Applies naive ($p < 0.05$), **pooled Benjamini-Hochberg (BH, $q = 0.05$)**, and **pooled Benjamini-Yekutieli (BY, $q = 0.05$)** across **all $m$ pairs tested in the window** (all three active sectors combined), BEFORE applying the post-selection $\hat\beta$ and half-life filters (`apply_selection_rules`). Cleanly handles zero-selected windows (returns empty surviving set / cash return downstream). Ranks **all surviving pairs `1..K`** deterministically (`rank_surviving_pairs`, no watchlist truncation at 20) by lowest Engle-Granger p-value $\to$ shorter half-life $\to$ alphabetical `(entity_a, entity_b)`.

---

## 2. Mathematics & Conventions

1. **Consistent Alphabetical Regression Direction ($A < B$):**
   Both Engle-Granger (`coint.py`) and static OLS (`hedge.py`) regress leg $A$ on leg $B$ over overlapping real formation log-prices:
   $$\log P_t^A = \hat\alpha + \hat\beta \log P_t^B + \varepsilon_t$$
   Spread and formation z-score moments:
   $$S_t = \log P_t^A - \hat\beta \log P_t^B, \qquad \bar S_{\text{form}} = \frac{1}{n}\sum_t S_t, \qquad s_{\text{form}} = \sqrt{\frac{1}{n-1}\sum_t (S_t - \bar S_{\text{form}})^2}$$
2. **Unit Gross-Exposure Dollar Leg Weights:**
   $$w_A = \frac{1}{1 + |\hat\beta|}, \qquad w_B = \frac{-\hat\beta}{1 + |\hat\beta|}, \qquad |w_A| + |w_B| = 1$$
   Post-selection plausibility filter: $\hat\beta \in [0.2, 5.0]$ and $s_{\text{form}} > 0$.
3. **AR(1) / Ornstein-Uhlenbeck Half-Life with Consecutive-Real-Day Guard:**
   Let $\mathcal{C} = \{t \in \{2,\dots,T_{\text{form}}\} : \text{real}(t-1) \land \text{real}(t)\}$ be the set of strictly adjacent trading-calendar days where both legs have real (non-forward-filled) positive closes. Fit by OLS over $t \in \mathcal{C}$:
   $$S_t = a + b S_{t-1} + \eta_t$$
   Enforce $0 < b < 1$ strictly before computing:
   $$\hat\theta = -\ln(b), \qquad t_{1/2} = \frac{\ln 2}{\hat\theta}$$
   Post-selection admissibility filter: $t_{1/2} \in [1, 63]$ trading days.
4. **Pooled Multiple-Testing Adjustment:**
   Let $m = \sum_{s \in \mathcal{S}_{\text{active}}} \binom{n_{s,w}}{2}$ be the total number of Engle-Granger tests run in window $w$ across all active sectors combined (before any $\hat\beta$ or half-life filtering). With sorted raw p-values $p_{(1)} \le \dots \le p_{(m)}$:
   - **Naive:** select all pairs with $p_i < 0.05$.
   - **BH ($q = 0.05$):** $p^{\text{BH}}_{(k)} = \min_{j \ge k} \min\!\left(1, \frac{m}{j} p_{(j)}\right)$, select $p^{\text{BH}}_i \le 0.05$.
   - **BY ($q = 0.05$):** $p^{\text{BY}}_{(k)} = \min_{j \ge k} \min\!\left(1, \frac{m H_m}{j} p_{(j)}\right)$ with $H_m = \sum_{j=1}^m \frac{1}{j}$, select $p^{\text{BY}}_i \le 0.05$.

---

## 3. Design Choices & Rejected Alternatives

| Design Choice | Why Chosen | Alternative Rejected & Why |
|---|---|---|
| **Pooled BH/BY across all $m$ tested pairs (all 3 sectors)** | Controls false discovery rate over the entire portfolio-level test family actually searched in window $w$. Per-sector counts are also logged in `docs/module_2_window_counts.csv`. | Per-sector BH/BY (understates total multiplicity across the combined trade universe). |
| **$\hat\beta \in [0.2, 5.0]$ and half-life $[1, 63]$ applied AFTER BH/BY** | Keeps the denominator $m$ honest: every Engle-Granger test executed is counted in the multiple-testing penalty. | Filtering before BH/BY (artificially shrinks $m$ and inflates selection rates). |
| **Rank all surviving pairs `1..K` without truncating watchlist at 20** | Matches `configs/strategy.yaml`: the 20-pair cap applies strictly to concurrently open positions at trading time. Truncating the formation watchlist at 20 would artificially drop rank 21+ pairs even when top-20 pairs never cross `z_in`. | Truncating formation watchlists at 20 pairs. |
| **Consecutive-real-day guard in `ou.py`** | Prevents multi-day trading halts or interior forward-filled days from being compressed into bogus $\Delta t = 1$ lag transitions or artificial $S_t = S_{t-1}$ flat plateaus (which bias $b \to 1$ and inflate $t_{1/2}$). | Naive `.dropna().shift(1)` (pairs across gaps) or fitting on forward-filled plateaus. |
| **Full tested-pair table in `data/processed/pairs_formation_dev.parquet`; 22-row summary in `docs/module_2_window_counts.csv`** | Keeps `19,338`-row parquet out of git while version-controlling the compact audit summary for reproducibility. | Tracking a multi-megabyte CSV of all tested pairs in git. |

---

## 4. Empirical Formation Summary (22 Frozen Dev Windows, `2010–2021`, Manifest v1.1)

Generated via `scripts/run_pairs_formation_dev.py` from the frozen `data/MANIFEST.sha256` **v1.1** dataset (`3` active sectors: `Utilities`, `Financials_Banks`, `Consumer_Staples`, after removing non-target SIC-fallback leaks `ECL`, `DPZ`, `COF` — see `docs/data_changelog.md`):

- **Total Engle-Granger tests (`eg_status == "ok"` for 100%):** **`18,282`** (`6,768` Utilities, `1,924` Financials_Banks, `9,590` Consumer_Staples; `m` per window ranges `745` to `938`).
- **Naive ($p < 0.05$) vs Global-Null Expectation:** **`1,471` selected** (`8.05%` raw rate) vs **$\sum_{w=1}^{22} 0.05 \cdot m_w = 914.1$ expected under a global null** (`1.61×` null expectation). *(By linearity of expectation, $\mathbb{E}[\text{naive}] = \sum 0.05 \cdot m_w$ holds even under dependence, though the variance exceeds binomial because pairs share common stocks and adjacent 12-month formation windows overlap by 6 months.)* Post-filter: **`1,198` survive** (`273` failed $\hat\beta \in [0.2, 5.0]$; `0` failed $0 < b < 1$; `0` failed $t_{1/2} \in [1, 63]$). Surviving naive median $\hat\beta = 0.814$ (range `[0.200, 3.965]`), median $t_{1/2} = 7.04$ days (range `[2.02, 26.35]`).
- **Pooled BH ($q = 0.05$):** **`23` selected** (`18` Utilities, `3` Financials_Banks, `2` Consumer_Staples) $\to$ **`23` after filters** (`100%` filter pass rate). **11 of 22 windows select 0 pairs** (handled cleanly as idle cash in Module 3).
- **Pooled BY ($q = 0.05$):** **`5` selected** (`4` Utilities, `0` Financials_Banks, `1` Consumer_Staples) $\to$ **`5` after filters** (`100%` pass rate). **18 of 22 windows select 0 pairs.**
- **Foreshadowing for Module 3 (`min_dev_trades_for_primary = 50`):** No changes are made to $\alpha$, $q$, BH pooling, or post-selection filters due to BH sparsity. With `23` BH pair-windows across 11 years, Module 3 will evaluate exact development trade counts under the pre-registered fallback rule (`bh` $\to$ `naive` only if BH produces `< 50` dev trades).

---

## 5. Known Limitations & Resolved Classification Audit

1. **Classification audit closed (Manifest v1.1):** A full 113-entity audit against archived 2010–2021 Wikipedia GICS Sector and Sub-Industry snapshots (`docs/active_sectors_classification_audit.csv`) removed `ECL` (Materials), `DPZ` (Consumer Discretionary), and `COF` (Financials / Consumer Finance), fixed the SIC-fallback root cause in `scripts/audit_p2_2_coverage.py`, added a regression test in `tests/test_universe_pit.py`, and logged the versioned manifest update in `docs/data_changelog.md`. Zero other non-target entities exist across the 110 remaining active-sector entities.
2. **Asymmetry of Engle-Granger:** Ordering `(A, B)` alphabetically (`A` on `B`) is deterministic and eliminates cherry-picking, though Engle-Granger is not strictly symmetric under leg reversal.
3. **Static 12-month hedge ratio:** Held fixed throughout the 6-month trading window by design (avoiding Kalman/rolling-OLS complexity); regime breaks are tested downstream via 8-K filing sentiment rather than dynamic hedge adaptation.
