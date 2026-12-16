*Written before the held-out run; held-out results are in README §2.1.*

# Module 4 Note: Statistical Evaluation, Stationary Block Bootstrap & Deflated Sharpe (`src/whenpairs/eval/`)

> **Important:** Every numerical table in this note is strictly **development-period data (`2011-01-03` to `2021-12-31`)**. No held-out data (`>= 2022-01-01`) has been loaded or inspected, and no development number is ever presented as an out-of-sample result.

## 1. What This Module Does
Module 4 implements rigorous time-series inference and multiple-testing overfitting controls for RQ1 and RQ2:

- **`metrics.py`**: Computes strategy metrics (`compute_strategy_metrics`: CAGR, annualised volatility, daily & annualised Sharpe on daily excess returns, Sortino ratio, max drawdown, Calmar ratio, annualised turnover, annualised cost drag, trade count, hit rate, average holding period, stop-out rate) and implements the exact spec three-way verdict classifier (`classify_three_way_outcome`).
- **`bootstrap.py`**: Implements the Politis–Romano (1994) stationary block bootstrap (`stationary_block_indices`, `stationary_block_bootstrap_sharpe`) with circular wrap-around and geometric random block lengths of fixed mean $L = 20$ trading days (`10,000` resamples, fixed `seed = 42`), plus the **paired** stationary block bootstrap (`paired_block_bootstrap_sharpe_diff`) that shares the exact same resampled date-index path across both strategies to preserve contemporaneous correlation for RQ2.
- **`deflated_sharpe.py`**: Implements the Bailey–López de Prado (2014) Deflated Sharpe Ratio (`compute_deflated_sharpe`, `expected_max_sharpe_sr0`, `probabilistic_sharpe_ratio`) strictly on **daily (non-annualised) Sharpe ratios** and **Pearson kurtosis (`fisher=False`)**, plus the correlation-matrix effective trial count estimator (`estimate_effective_trials`).

---

## 2. Exact Spec Decision Rules & Dated Design Decisions (`2026-12-15`)

### Verbatim Decision Rules (Development Specification v1.0, Section 2.11, p. 15)
- **RQ1 (Held-out Sharpe):**
  > *"Supported if the 95% CI lower bound is above 0 and DSR > 0.95; not supported if the upper bound is below 0; otherwise inconclusive"*
- **RQ2 (`Sharpe(BH) − Sharpe(naive)`):**
  > *"Same three-way rule on the difference"* (i.e., `supported` if the 95% CI lower bound is above 0; `not_supported` if the 95% CI upper bound is below 0; otherwise `inconclusive`).

### Dated Pre-Freeze Decisions Recorded in `configs/strategy.yaml` & MLflow (`2026-12-15`)
1. **RQ1 Primary DSR Gate (`2026-12-15`):** **`DSR(N_raw) > 0.95`** (conservative raw logged trial count, `N_raw = 72` on dev) is the primary RQ1 gate, with **`DSR(N_eff)`** reported alongside. *Reason:* the spec explicitly notes that effective $N$ is an estimate (Section 2.13, Limitation #4), so the formal decision gate uses the conservative raw trial count.
2. **RQ4 & RQ5 Trade-Set Decision (`2026-12-15`, decided before touching any EDGAR or NLP data):**
   - **RQ1 & RQ2:** `bh` stays primary at `(z_in = 1.5, z_out = 0.5, z_stop = 3.0)`.
   - **RQ4 (stop-out model) & RQ5 (entry veto + matched placebo):** use the **`naive` trade set at the same BH-selected setting `(1.5, 0.5, 3.0)`** (`2,065` dev trades, `571` stop-outs; NOT naive's own best setting). *Reason:* `bh` has only `10` dev stop-outs (`< 30` minimum required by RQ4), making RQ4 on `bh` inconclusive by construction. `bh` RQ4/RQ5 results are also reported as a secondary analysis (labelled `inconclusive` when below minimum counts). Any RQ5 gain on the `naive` book will be framed strictly as reducing losses on a broad pairs book, not creating a profitable strategy.

---

## 3. Mathematics & Exact Formulas

1. **Politis–Romano (1994) Stationary Block Bootstrap ($L = 20$):**
   Draw starting index $I_0 \sim \text{Uniform}\{0,\dots,T-1\}$. For $t = 1,\dots,T-1$, with probability $p = 1/L = 0.05$ draw a fresh $I_t \sim \text{Uniform}\{0,\dots,T-1\}$, and with probability $1 - p = 0.95$ continue circularly $I_t = (I_{t-1} + 1) \bmod T$. Block lengths are $\text{Geometric}(p)$ with mean $1/p = 20$ trading days, preserving serial dependence in daily excess returns.
2. **Effective Independent Trials ($N_{\text{eff}}$) from the $N \times N$ Trial Excess-Return Correlation Matrix $\mathbf{C}$:**
   Let $\lambda_1, \dots, \lambda_N \ge 0$ be the eigenvalues of the sample correlation matrix $\mathbf{C}$ across all $N = 72$ logged selection trials (`36` superseded `v1.0` + `36` post-fix `v1.1_time_stop_reset`, both verified to match archived grids to `1e-12`). We estimate $N_{\text{eff}}$ via the **eigenvalue participation ratio**:
   $$N_{\text{eff}} = \frac{\left(\sum_{i=1}^{N}\lambda_i\right)^2}{\sum_{i=1}^{N}\lambda_i^2} = \frac{N^2}{\|\mathbf{C}\|_F^2} \in [1, N]$$
   This estimator is closed-form, hyperparameter-free, equals $N$ for uncorrelated trials ($\mathbf{C} = \mathbf{I}_N$), equals $1$ for identical trials ($\mathbf{C} = \mathbf{1}\mathbf{1}^\top$), and recovers the exact number of clusters $K$ when trials form $K$ orthogonal blocks of identical strategies (crucial here because `naive`, `bh`, and `by` form 3 tightly correlated families).
3. **Bailey–López de Prado (2014) Deflated Sharpe Ratio (Daily Scale + Pearson Kurtosis):**
   Let $\widehat{SR} = \bar r_e / s_{r_e}$ be the **daily (non-annualised)** excess-return Sharpe ratio, $V[\widehat{SR}_n]$ the sample variance (`ddof=1`) of the **daily** Sharpe ratios across all $N = 72$ logged trials, $\gamma_3$ sample skewness (`bias=False`), $\gamma_4$ **Pearson kurtosis** (`scipy.stats.kurtosis(..., fisher=False, bias=False)`, so Gaussian $= 3$), and $\gamma_E \approx 0.5772156649$:
   $$SR_0(N) = \sqrt{V[\widehat{SR}_n]}\left((1 - \gamma_E)\,\Phi^{-1}\!\left(1 - \frac{1}{N}\right) + \gamma_E\,\Phi^{-1}\!\left(1 - \frac{1}{N e}\right)\right)$$
   $$\widehat{\mathrm{DSR}}(N) = \Phi\!\left(\frac{(\widehat{SR} - SR_0(N))\sqrt{T - 1}}{\sqrt{1 - \gamma_3 \widehat{SR} + \frac{\gamma_4 - 1}{4}\widehat{SR}^2}}\right)$$

---

## 4. Development-Period Diagnostics (`2011–2021`, NOT Held-Out Results)

Artifacts: [module_4_rq1_dev.csv](../module_4_rq1_dev.csv), [module_4_rq2_dev.csv](../module_4_rq2_dev.csv), [module_4_eval_dev.json](../module_4_eval_dev.json).

- **72-Trial Matrix Audit (`T = 2,769` trading days, `N_raw = 72`):**
  - Exact replay parity confirmed to `1e-12` against both `docs/superseded/module_3_pre_timestop_reset/module_3_grid_results.csv` (`v1.0`) and `docs/module_3_grid_results.csv` (`v1.1`).
  - **`N_eff = 7.38`** (`mean_offdiag_corr = 0.225`, `max_eigenvalue = 17.80`, `trial_daily_sr_variance = 0.0010124`).
- **Dev RQ1 Summary (`z_in=1.5, z_out=0.5, z_stop=3.0`, `L=20`, `B=10,000`):**
  - `bh` (primary, `54` trades): Ann. Sharpe `-0.185` (95% CI `[-0.727, +0.360]`), `DSR(72) = 1.62e-06`, `DSR(7.38) = 0.00142` → **`inconclusive`**.
  - `naive` (`2,065` trades): Ann. Sharpe `-0.916` (95% CI `[-1.537, -0.315]`), `DSR(72) = 6.11e-13`, `DSR(7.38) = 2.86e-08` → **`not_supported`**.
  - `by` (`19` trades): Ann. Sharpe `+0.474` (95% CI `[-0.237, +1.097]`), `DSR(72) = 0.00610`, `DSR(7.38) = 0.2083` → **`inconclusive`**.
- **Dev RQ2 Paired Differences (`L=20`, `B=10,000`):**
  - `BH − naive`: `+0.731` (95% CI `[-0.059, +1.493]`, `p = 0.0667`) → **`inconclusive`**.
  - `BY − naive`: `+1.390` (95% CI `[+0.543, +2.197]`, `p = 0.0003`) → **`supported`**. *(Interpretation: `BY − naive` being `supported` reflects `BY` sitting in cash most of the time — 18 of 22 windows with only 19 trades — not `BY` being a profitable strategy.)*
  - `BH − BY`: `-0.658` (95% CI `[-1.224, -0.058]`, `p = 0.0280`) → **`not_supported`**.

---

## 5. Design Choices, Rejected Alternatives & Limitations

| Design Choice | Why Chosen | Alternative Rejected & Why |
|---|---|---|
| **Eigenvalue participation ratio for $N_{\text{eff}}$** | Exact on block-correlated strategy families (`naive` / `bh` / `by`), closed-form, zero hyperparameters. | Mean-correlation formula $1 + (N-1)(1 - \bar\rho)$, which overestimates $N_{\text{eff}}$ on multi-cluster correlation matrices; or clustering heuristics requiring threshold choices. |
| **Conservative `DSR(N_raw) > 0.95` primary gate** | $N_{\text{eff}}$ is an estimate; gating on raw logged trials prevents understating selection bias while still reporting `DSR(N_eff)`. | Gating only on `DSR(N_eff)`. |
| **Paired stationary block bootstrap for RQ2** | Shares identical block index paths across both strategies, preserving contemporaneous correlation and avoiding overly wide unpaired CIs. | Unpaired bootstrap or i.i.d. daily resampling (destroys autocorrelation). |

**Known Limitations:**
1. **High excess-return kurtosis on sparse books:** Because `bh` is flat cash in `11/22` windows (`18/22` for `by`), daily excess returns have a point mass at `0` plus active-period excursions, yielding Pearson kurtosis `61.6` (`bh`) and `219.5` (`by`). The asymptotic DSR denominator properly penalizes this heavy-tailed dispersion, and the stationary block bootstrap requires no parametric normality assumption.
2. **Effective $N$ is an estimate:** Reported alongside raw $N = 72$; future Module 5 $\tau$ trials (`+5` runs) will be added to the veto strategy's trial count (`N_veto = 77`).
