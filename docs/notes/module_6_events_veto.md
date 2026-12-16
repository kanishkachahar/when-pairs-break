*Written before the held-out run; held-out results are in README §2.1.*

# Module 6 Note: Event Study `[-5, +20]`, RQ4 Stop-Out Model, RQ5 Entry Veto & Matched Placebo

> **Important:** Every empirical number in this note is strictly a **development-period (`2010–2021`) diagnostic**, never a held-out result. Held-out data (`2022–2026`) remains completely untouched until the freeze tag `p2-heldout-frozen`.

## 1. What Module 6 Does
Module 6 tests the core NLP research questions of *When Pairs Break* — whether look-ahead-free SEC Form 8-K filing sentiment (`M2_bert_calibrated`, $T^* = 1.1106$) carries incremental information about spread breakdowns beyond prices alone (Event Study & **RQ4**) and whether vetoing entries after negative 8-Ks improves strategy risk-adjusted performance relative to matched random vetoes (**RQ5**).

- **`src/whenpairs/events/event_study.py`**: Builds pair-filing `|z|` trajectories over trading days `[-5, +20]` around each eligible 8-K's `usable_open_date` (strictly using formation-window mean/std and real closes), buckets filings into `negative (< -0.1)`, `neutral ([-0.1, +0.1])`, and `positive (> +0.1)` per `configs/filings.yaml`, and computes 95% CIs via `B = 10,000` cluster bootstrap resampling **unique company-filing events**.
- **`src/whenpairs/events/stopout_model.py` (RQ4)**: Joins causal 5-trading-day filing features (`has_filing_5d`, `min_filing_score_5d` under `usable_open_date <= signal_date`) to each trade entry, fits expanding walk-forward nested logistic regressions (`baseline = {|entry_z|, spread_std, half_life}` vs. `extended = baseline + {has_filing_5d, min_filing_score_5d}`), and evaluates strictly out-of-sample `Δlog-loss` and `ΔAUC` with `B = 10,000` **block bootstrap by trading window** (Spec Section 2.11).
- **`src/whenpairs/veto/veto.py` (RQ5)**: Implements `FilingVetoIndex` and `build_filing_veto_fn` plugging directly into `engine.py` with **Option A episode disarm** (decided `2026-12-15` before any veto/placebo P&L: a vetoed entry disarms that pair until a real close satisfies $|z| \le z_{\text{out}}$ or $z$ flips sign vs. the blocked signal, identical to `EXIT_TIME_STOP`). Runs all 5 $\tau \in \{-0.1, -0.2, -0.3, -0.4, -0.5\}$ on `naive (1.5, 0.5, 3.0)` (logging all 5 as selection trials in MLflow $\to$ cumulative $N = 72 + 5 = 77$) and `bh (1.5, 0.5, 3.0)` secondary, requiring `>= 20` **distinct vetoed episodes in the actual dynamic backtest**.
- **`src/whenpairs/veto/placebo.py` (RQ5 Matched Placebo)**: For the selected $\tau$, runs `1,000` seeded repetitions matching each vetoed episode 1-to-1 without replacement to a non-vetoed base trade in the same pre-trade `(sector, entry_month, spread_vol_tercile)` cell (using the exact same Option A episode disarm and exact window-cached dynamic execution), compares veto Sharpe/drawdown/stop-out losses against the 1,000-rep placebo distribution, and runs paired stationary block bootstrap (`L = 20, B = 10,000`) of `Sharpe(veto) − Sharpe(base)`.

---

## 2. Design Decisions Recorded Before Running Module 6 (`2026-12-15`)
- **RQ4/RQ5 primary trade set:** `naive (1.5, 0.5, 3.0)` (`2,065` trades, `571` stop-outs; `bh` reported secondary and inconclusive by construction with `10 < 30` stop-outs).
- **Veto & placebo re-entry rule (Option A — episode disarm):** Chosen for mechanical consistency with `EXIT_TIME_STOP` and exact 1-to-1 matched placebo symmetry (not for counts). Slot-aware vetoing ensures only candidate entries that would actually receive an available capital slot (`open_positions < 20`) are vetoed and counted.
- **Alternative rejected:** Daily-only blocking without disarm was rejected because a single filing active for 5 trading days would either inflate veto counts 3×–5× or merely delay the same entry to day +6, breaking 1-to-1 placebo matching.
- **Cumulative MLflow selection trials:** `72` (Module 3/4 grid) `+ 5` (naive veto $\tau$ grid) `= 77` selection trials logged in `mlruns/mlflow.db`.

---

## 3. Development-Period Results (`2010–2021`, Labelled Dev Only)

### 3.1 Descriptive Event Study `[-5, +20]` (`B = 10,000` Filing-Cluster Bootstrap)

Saved in [module_6_event_study_paths_dev.csv](../module_6_event_study_paths_dev.csv), [module_6_event_study_stopouts_dev.csv](../module_6_event_study_stopouts_dev.csv), and [module_6_event_study.png](../figures/module_6_event_study.png):

| Scope | Group | Unique Filings | Pair-Obs | Mean `\|z\|` ($d=-5$) | Mean `\|z\|` ($d=0$) | Mean `\|z\|` ($d=+20$) | 20d `\|z\|>=3` Rate (95% CI) | Realized Stop-Out Rate (95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `all_selected` | `negative (< -0.1)` | 134 | 309 | 2.90 `[2.38, 3.51]` | 3.09 `[2.51, 3.75]` | 3.52 `[2.88, 4.26]` | 56.3% `[48.4%, 64.0%]` | 7.1% `[4.2%, 10.7%]` |
| `all_selected` | `neutral ([-0.1, 0.1])` | 4,921 | 11,684 | 2.36 `[2.30, 2.42]` | 2.46 `[2.40, 2.53]` | 2.74 `[2.66, 2.81]` | 48.2% `[47.0%, 49.4%]` | 8.6% `[8.1%, 9.2%]` |
| `all_selected` | `positive (> +0.1)` | 1,205 | 2,903 | 2.22 `[2.11, 2.33]` | 2.34 `[2.22, 2.47]` | 2.65 `[2.52, 2.79]` | 48.5% `[46.2%, 50.9%]` | 11.4% `[10.0%, 12.8%]` |
| `open_at_filing` | `negative (< -0.1)` | 31 | 36 | 1.44 `[1.28, 1.63]` | 1.55 `[1.33, 1.81]` | 2.22 `[1.63, 2.85]` | 38.9% `[22.9%, 55.6%]` | 19.4% `[7.9%, 33.3%]` |
| `open_at_filing` | `neutral ([-0.1, 0.1])` | 1,409 | 1,816 | 1.48 `[1.45, 1.51]` | 1.71 `[1.68, 1.75]` | 2.02 `[1.94, 2.10]` | 37.4% `[35.1%, 39.8%]` | 19.5% `[17.7%, 21.5%]` |
| `open_at_filing` | `positive (> +0.1)` | 356 | 472 | 1.50 `[1.44, 1.56]` | 1.77 `[1.68, 1.87]` | 2.22 `[2.06, 2.37]` | 44.7% `[39.9%, 49.6%]` | 25.6% `[21.3%, 30.1%]` |

**Interpretation:** Among all selected pairs, negative 8-Ks exhibit higher `|z|` **already prior to the filing** (`2.90` at $d=-5$ vs. `2.36` neutral / `2.22` positive) and higher 20-day `|z| >= 3` excursion rates (`56.3%` vs. `48.2%`), consistent with market prices already moving before formal 8-K acceptance. Conditioned on pairs actually open at filing time (`|z| < 3`), trajectories and stop-out rates across all three groups have widely overlapping 95% CIs.

### 3.2 RQ4 Walk-Forward Nested Logistic Regression (`docs/module_6_rq4_dev.json`)
Spec Section 2.11 verbatim: *"Supported if the log-loss improvement CI excludes 0; inconclusive if the interval is wide or there are fewer than 30 filing-linked stop-outs."*

| Trade Set | Total / OOS Trades | Filing-Linked Stop-Outs (Total / OOS) | OOS Log-Loss (Base → Ext) | $\Delta$ Log-Loss (95% Window Boot CI) | OOS AUC (Base → Ext) | $\Delta$ AUC (95% Window Boot CI) | Dev Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| **`naive (1.5, 0.5, 3.0)` [Primary]** | `2,065 / 1,895` | `280 / 255` (`>= 30`) | `0.5486 → 0.5510` | **`+0.0024 [-0.0002, +0.0059]`** | `0.6732 → 0.6669` | **`-0.0063 [-0.0150, +0.0011]`** | **`inconclusive`** |
| `bh (1.5, 0.5, 3.0)` [Secondary] | `54 / 51` | `4 / 4` (`< 30`) | `0.4874 → 0.5216` | `+0.0342 [-0.0259, +0.0879]` | `0.6349 → 0.6190` | `-0.0159 [-0.1370, +0.1087]` | `inconclusive` (`< 30`) |

- Pooled in-sample LR diagnostic on `naive` OOS trades: $\chi^2(2) = 0.727$ ($p = 0.695$; `coef_has_filing_5d = -0.071, p = 0.531`; `coef_min_filing_score_5d = -0.386, p = 0.697`).
- **Takeaway:** Price features (`|entry_z|`, `spread_std`, `half_life`) already achieve `0.673` OOS AUC for predicting stop-outs; adding 8-K filing indicators and scores produces no statistically detectable OOS log-loss or AUC improvement on development data.

### 3.3 RQ5 Entry Veto Grid & 1,000-Repetition Matched Placebo (`docs/module_6_veto_grid_dev.csv`, `docs/module_6_placebo_dev.json`)
Spec Section 2.11 verbatim: *"Supported if the veto beats the placebo 95th percentile and the bootstrap CI excludes 0."*

| Rule | $\tau$ | Trades | Stop-Outs | Distinct Vetoed Episodes | Vetoed Signal-Days | `>= 20` Gate | Ann. Sharpe | Max DD | Stop-Out Net PnL |
|---|---:|---:|---:|---:|---:|:---:|---:|---:|---:|
| `naive` (base) | none | `2,065` | `571` | `0` | `0` | — | `-0.9159` | `-12.72%` | `-0.5657` |
| **`naive`** | **`-0.1`** | **`2,055`** | **`568`** | **`21`** | **`80`** | **Yes** | **`-0.9143`** | **`-12.53%`** | **`-0.5611`** |
| `naive` | `-0.2` | `2,064` | `571` | `4` | `10` | No | `-0.9127` | `-12.64%` | `-0.5659` |
| `naive` | `-0.3` | `2,064` | `571` | `1` | `4` | No | `-0.9125` | `-12.64%` | `-0.5657` |
| `naive` | `-0.4` | `2,064` | `571` | `1` | `4` | No | `-0.9125` | `-12.64%` | `-0.5657` |
| `naive` | `-0.5` | `2,065` | `571` | `0` | `0` | No | `-0.9159` | `-12.72%` | `-0.5657` |

- **Selected $\tau$ (pre-registered rule):** **`τ = -0.1`** (`21` distinct dynamic vetoed episodes $\ge 20$, `80` vetoed signal-days; `underpowered_below_20_gate = false`; `10` net trades removed vs. base `2,065 → 2,055`). On secondary `bh`, all five $\tau$ have $\le 1$ vetoed episode (`inconclusive`).
- **Matched Placebo v1.1 at `τ = -0.1` (`1,000` repetitions, exact slot-eligible candidate population `N_cand = 2,065 == base_n_trades`, Option A disarm, 8 parallel workers with bit-for-bit verified serial parity):**
  - **Episodes & net trades removed:** Veto skipped `21` distinct episodes (`10` net trades removed vs. base); placebo skipped `20.94` mean distinct episodes (`18.78` mean / `19.0` median net trades removed vs. base).
  - **Matching & tiny-cell diagnostic:** `85.71%` exact `(sector, month, spread_vol_tercile)` + `14.29%` `(sector, month)` (`0%` coarser fallbacks); cell pool sizes `min = 1`, `p25 = 2`, `median = 3`, `max = 9` (`7/21` cells have `pool_n <= 2`; `15/21` have `pool_n <= 4`). Because those specific tiny cells contain non-vetoed winners (expected dropped PnL sum `+0.00449` vs. `-0.00154` for 21 average base trades), the placebo mean shifts **`-0.0307` Sharpe below base** (`placebo_sharpe_mean = -0.9466` vs. `base = -0.9159`, `p95 = -0.9195 < base`).
  - **Veto vs. Base Sharpe (`paired block bootstrap, L = 20, B = 10,000`):** `ΔSharpe = +0.0016` (`95% CI [-0.0517, +0.0537]`, two-sided $p = 0.9496$ — **includes 0**).
  - **Placebo Sharpe distribution:** mean `-0.9466`, `p05 = -0.9755`, `p50 = -0.9459`, `p95 = -0.9195`. Veto (`-0.9143`) ranks at the **`98.3th` percentile** (`beats_placebo_p95 = true`, reflecting the downward tiny-cell shift of the placebo distribution rather than positive veto alpha).
  - **Placebo Max Drawdown & Stop-Out PnL:** Veto MDD (`-12.53%`) ranks `97.1th` pct vs. placebo `p50 = -13.01%`; however, Veto Stop-Out Net PnL (`-0.5611`) ranks only **`21.3th` percentile** vs. placebo `p50 = -0.5604` (matched random skips removed slightly more stop-out loss than the filing veto).
  - **Dev RQ5 Verdict:** **`inconclusive`** — fails the joint Spec p. 16 criterion (*beats placebo 95th percentile **and** paired bootstrap CI vs. base excludes `0`*). Prior v1 placebo outputs are archived in `docs/superseded/module_6_placebo_v1/`.
  - **Tiny-Cell Caveat & Labelled `min_cell_pool_size = 5` Dev Sensitivity (`2026-12-16` Pre-Registered Amendment, `docs/module_6_placebo_min5_sensitivity_dev.json`):** Because `15/21` cells in the un-widened dev run had `pool_n <= 4` (`7/21` had `pool_n <= 2`), the `98.3th` percentile rank is an artifact of tiny cells repeatedly skipping the same winning trades and **must not be quoted as evidence**. Before touching held-out data, `placebo_min_cell_pool_size: 5` was added to `configs/strategy.yaml` for the held-out run (widening any cell with `< 5` slot-eligible candidates along the existing hierarchy `(sector, month, tercile) -> (sector, month) -> (sector, window, tercile) -> (sector, window)`). On dev data (reported strictly as a labelled sensitivity check, keeping the recorded dev RQ5 verdict `inconclusive`): `min_pool_n = 5`, `median_pool_n = 8.0`, `placebo_sharpe_mean = -0.9207` (`ΔSharpe vs. base = -0.0048`, down from `-0.0307`), `p95 = -0.8830`, `base` sits cleanly at the **`58.7th` percentile** (centered near 50%), and the filing veto sits at the **`61.4th` percentile** (`beats_placebo_p95 = false`; MDD rank `72.7th` pct; stop-out PnL rank `21.7th` pct). This confirms the tiny-cell diagnosis completely.

---

## 4. Known Limitations
1. Mean-pooling across ~42 eligible sentences per 8-K attenuates event-level `filing_score` toward 0 (`p01 = -0.14`), leaving only `τ = -0.1` above the `20`-episode gate (`21` dynamic episodes).
2. Because `naive` loses money overall (`ann_sharpe = -0.916`), RQ5 tests whether filing vetoes mitigate losses on a broad pairs book rather than creating a profitable strategy.
3. All Module 6 numbers above are strictly **development-period (`2010–2021`) diagnostics**; the formal out-of-sample test runs once on `2022–2026` after the freeze tag `p2-heldout-frozen`.
