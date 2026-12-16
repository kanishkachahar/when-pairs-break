# When Pairs Break

[![CI](https://github.com/kanishkachahar/when-pairs-break/actions/workflows/ci.yml/badge.svg)](https://github.com/kanishkachahar/when-pairs-break/actions/workflows/ci.yml)

**Walk-forward statistical arbitrage, multiple-testing correction, and causal SEC Form 8-K filing sentiment in US equities.**

> **Frozen Held-Out Status (`p2-heldout-frozen`, commit `de7a2cd`):** The single-shot held-out evaluation (`2022-01-01` to `2026-11-30`, `10` walk-forward windows, `1,232` trading days) is complete. **Headline takeaway:** multiple-testing control (`bh`) significantly beat naive selection out of sample by avoiding naive's losses (`BH − naive = +1.25` annualized Sharpe, `95% CI [+0.34, +2.32]`, `p = 0.016`); neither earned a return above T-bills; 8-K sentiment added no reliable predictive value.

---

## 1. Problem Statement & Non-Goals

Pairs trading suffers from two textbook failure modes: **multiple-testing false discoveries** (searching hundreds of pairs per window produces spurious cointegration at $\alpha = 0.05$ that destroys capital after costs) and **fundamental regime breaks** (a spread diverges permanently because of an earnings shock, restructuring, or distress event rather than mean-reverting).

This project tests five pre-registered research questions (**RQ1–RQ5**) inside a leakage-free, point-in-time (PIT) walk-forward research engine on three S&P 500 sectors (`Utilities`, `Financials_Banks`, `Consumer_Staples`):

1. **RQ1 — Net Profitability:** Does a disciplined, multiple-testing-corrected pairs strategy (`bh`, Benjamini–Hochberg $q = 0.05$) generate statistically significant net risk-adjusted excess returns after realistic costs (`10 bp`/side, `1.0%`/yr borrow) and selection-bias deflation (`DSR(N_raw = 72) > 0.95`)?
2. **RQ2 — Multiple-Testing Correction:** Does Benjamini–Hochberg (`bh`) or Benjamini–Yekutieli (`by`) selection outperform naive $p < 0.05$ selection out-of-sample?
3. **RQ3 — Financial NLP Calibration & Generalization:** Does a temperature-scaled fine-tuned BERT model (`M2`, plain PyTorch loop) outperform a TF-IDF + Logistic Regression baseline (`M0`) and the Loughran–McDonald dictionary (`M1`) in Macro-F1, Brier score, and ECE on both Financial PhraseBank and a blind 180-sentence SEC Form 8-K domain evaluation set?
4. **RQ4 — Filing Sentiment for Stop-Out Prediction:** Do look-ahead-free SEC Form 8-K sentiment features improve walk-forward out-of-sample log-loss and ROC-AUC for predicting pair stop-outs (`|z| >= 3.0`) beyond price features alone?
5. **RQ5 — Event-Risk Entry Veto vs. Matched Placebo:** Does vetoing pair entries after negative 8-K filings ($\tau = -0.1$, Option A episode disarm) beat both the unvetoed book (stationary block bootstrap CI excludes 0) and the 95th percentile of 1,000 matched random-skip placebos?

**Non-Goals & Scope Limits:**
- This is an empirical quantitative research study, not a live or paper trading system (`orders` and broker execution are out of scope).
- Conclusions apply strictly to the three studied S&P 500 sectors (`Utilities`, `Financials_Banks`, `Consumer_Staples`). Dropping high-attrition `Energy` under the pre-registered 30% survivorship rule likely makes results more favourable than for the market as a whole (see Section 4).

---

## 2. Executive Summary of Research Question Verdicts

### 2.1 Held-Out Evaluation (`2022–2026`, Single Frozen Run — Tag `p2-heldout-frozen` / `de7a2cd`)

*Single-shot out-of-sample evaluation (`10` windows, `1,232` trading days, `10,375` tested pairs, `tbill_source = fred_DTB3`, `5,105` raw EDGAR files / `2,487` merged events / `57,796` unique sentences scored with frozen `M2`).*

| RQ | Question | Held-Out Primary Metric & 95% CI | Held-Out Verdict | Key Interpretation |
|---|---|---|---|---|
| **RQ1** | BH net Sharpe & `DSR(N_raw = 72) > 0.95` | Ann. Sharpe **`−0.04`** `95% CI [−0.49, +0.76]`, `p = 0.878`; CAGR `+3.94%`, MDD `−1.10%`, `34` trades; `DSR(N_raw=72) = 0.0030`, `DSR(N_eff=7.38) = 0.0494` | **Inconclusive** | BH held cash in `6/10` windows; its `+3.94%` CAGR is almost entirely T-bill accrual (`end_equity = 1.2081`, `total_cash_income = 0.2076`). |
| **RQ2** | Multiple-testing correction (`BH − naive`) | $\Delta$Sharpe **`+1.25`** `95% CI [+0.34, +2.32]`, **`p = 0.016`** (`BY − naive = +1.85` `[+0.40, +3.03]`, `p = 0.005`*) | **Supported** | BH beat naive out of sample by avoiding naive's losses (`naive` Sharpe `−1.29` `[−2.13, −0.44]`, `p = 0.003`, `801` trades). *`BY` traded only `3` times (`8/10` cash). |
| **RQ3** | Calibrated BERT (`M2`) vs. `M1` / `M0` on 8-K | Frozen on 180-sentence blind domain set (see Section 5.3) | **Supported** (vs. `M1` F1/Brier); **Inconclusive** (vs. `M0` & ECE) | Pre-registered PhraseBank validation winner (`M2`) retained for held-out scoring (`57,796` unique sentences). |
| **RQ4** | 8-K sentiment for OOS stop-out prediction (`naive`, `801` OOS trades, `97` filing-linked stop-outs $\ge 30$) | OOS Log-Loss `0.5523 → 0.5513` ($\Delta = -0.0010$ `95% CI [−0.0025, +0.0005]`); OOS AUC `0.6569 → 0.6625` ($\Delta = +0.0056$ `[+0.0010, +0.0104]`) | **Inconclusive** | Pre-registered primary gate (log-loss CI) includes 0; 8-K sentiment added no reliable log-loss improvement. Secondary `bh` (`3 < 30`) inconclusive by construction. |
| **RQ5** | Negative 8-K entry veto (`τ = −0.1`, `2` episodes, `2` net trades removed) on `naive` vs. 1,000 matched placebos (`min_cell_pool_size = 5`) | **Underpowered diagnostic, not evidence (`2 < 20` episodes):** Veto − Base $\Delta$Sharpe **`+0.013`** `95% CI [−0.002, +0.042]`, `p = 0.345`; placebo rank `65.0th` pct (`p95 = −1.27`, `beats_p95 = False`; base `22.3rd` pct) | **Inconclusive** *(underpowered diagnostic, not evidence)* | Too few held-out episodes crossed `τ = −0.1` (`2 < 20`) due to mean-pooling attenuation; drawdown placebo percentile (`100.0`) is a floating-point tie artifact, not evidence. |

**Overall conclusion:** Multiple-testing control (`bh`) significantly beat naive selection out of sample by avoiding naive's losses; neither earned a return above T-bills; 8-K sentiment added no reliable predictive value.

#### Held-Out Rule Comparison & Sensitivity (`2022–2026`, `10 bp`/side, `1.0%` borrow)

| Rule | Surviving Pair-Windows | Trades | Stop-Outs | CAGR | Ann. Vol | Ann. Sharpe (95% Boot CI) | Max DD | Ann. Turnover | DSR (`N_raw=72`) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **`bh` (Primary)** | `16` (`6/10` cash) | `34` | `4` | `+3.94%` | `0.63%` | `−0.04 [−0.49, +0.76]` | `−1.10%` | `0.70x` | `0.0030` |
| `by` | `2` (`8/10` cash) | `3` | `1` | `+4.00%` | `0.09%` | `+0.56 [−0.51, +1.41]` | `−0.04%` | `0.06x` | `0.0702` |
| `naive` | `470` (`0/10` cash) | `801` | `223` | `+1.28%` | `2.02%` | `−1.29 [−2.13, −0.44]` | `−3.99%` | `16.41x` | `0.0000` |

| Held-Out Cost / Side (`bh`) | Ann. Sharpe | CAGR | Max DD | | Held-Out Delisting Scenario (`bh`) | Delistings | Ann. Sharpe |
|---:|---:|---:|---:|---|---:|---:|---:|
| `0 bp` | `+0.07` | `+4.02%` | `−1.09%` | | `last_price` | `0` | `−0.04` |
| `5 bp` | `+0.01` | `+3.98%` | `−1.09%` | | `−30%` adverse leg | `0` | `−0.04` |
| **`10 bp` (Primary)** | **`−0.04`** | **`+3.94%`** | **`−1.10%`** | | `−100%` adverse leg | `0` | `−0.04` |
| `20 bp` | `−0.16` | `+3.87%` | `−1.10%` | | *(synthetic long/short covered by unit tests)* | — | — |

### 2.2 Development-Period Diagnostics (`2010–2021`, 22 Walk-Forward Windows)

*All figures below come strictly from the frozen `2010–2021` development sample and are reported transparently as development diagnostics, never as held-out proof.*

| RQ | Primary Book / Comparison | Point Estimate & 95% Interval | Dev Verdict | Key Interpretation |
|---|---|---|---|---|
| **RQ1** | `bh` at `(1.5, 0.5, 3.0)` (`54` trades) | Ann. Sharpe **`−0.18`** `95% CI [−0.73, +0.36]`; `DSR(N_raw=72) = 0.0000`, `DSR(N_eff=7.38) = 0.0014` | **Inconclusive** | BH CAGR `+0.51%` matches idle T-bill accrual (`~0.54%`); avoids losses but adds zero net alpha. |
| **RQ2** | `BH − naive` paired block bootstrap (`L=20`) | $\Delta$Sharpe **`+0.73`** `95% CI [−0.06, +1.49]`, $p = 0.067$ (`BY − naive = +1.39`, `p < 0.001`*) | **Inconclusive** | Naive loses money at every grid setting (Sharpe `−0.92`, MDD `−12.7%`). *`BY − naive` reflects BY sitting in cash 18/22 windows (`19` trades), not profitable trading. |
| **RQ3** | `M2_bert_calibrated` vs. `M1` / `M0` on 180 8-Ks | vs. `M1`: $\Delta$F1 **`+0.164`** `[+0.064, +0.263]` unw / `+0.172` `[+0.040, +0.308]` IPW; $\Delta$Brier **`−0.148`** `[−0.224, −0.072]`. vs. `M0`: all CIs include 0. | **Supported** (vs. `M1` F1/Brier); **Inconclusive** (vs. `M0` & ECE) | Pre-registered PhraseBank val winner (`M2` val F1 `0.910`, test F1 `0.933`) degrades under domain shift to `0.649` unw / `0.681` IPW on 8-Ks, still clearly beating dictionary `M1`. |
| **RQ4** | Walk-forward stop-out logit on `naive` (`1,895` OOS trades, `255` filing-linked stop-outs $\ge 30$) | OOS Log-Loss `0.5486 → 0.5510` ($\Delta = +0.0024$ `[−0.0002, +0.0059]`); OOS AUC `0.6732 → 0.6669` ($\Delta = −0.0063$ `[−0.0150, +0.0011]`) | **Inconclusive** | Price features alone achieve `0.673` OOS AUC; 8-K sentiment adds no measurable stop-out signal. Secondary `bh` (`4 < 30`) inconclusive by construction. |
| **RQ5** | Entry veto (`τ = −0.1`, `21` episodes, `10` net trades removed) on `naive` vs. 1,000 matched placebos | Veto − Base $\Delta$Sharpe **`+0.002`** `95% CI [−0.052, +0.054]`, $p = 0.950$. Under `min_cell_pool_size = 5` dev sensitivity: Base = `58.7th` pct, Veto = `61.4th` pct (`p95 = −0.88`, `beats_p95 = False`).* | **Inconclusive** | Honest null result: negative 8-K vetoes do not materially improve Sharpe or stop-out PnL (`21.3th–21.7th` pct vs. placebos). |

*\*Important Tiny-Cell Caveat on Dev RQ5:* In the un-widened dev placebo run, `15/21` matching cells had $\le 4$ candidates (`7/21` had $\le 2$), causing random placebos to repeatedly skip the same non-vetoed winners and shifting the placebo p95 (`−0.920`) below the unvetoed base (`−0.916`). The resulting un-widened rank (`98.3th` pct) is a **tiny-cell artifact and is not evidence of veto skill**. Before touching held-out data (`2026-12-16`), we pre-registered `placebo_min_cell_pool_size: 5` in `configs/strategy.yaml` for the held-out run. As a labelled dev sensitivity check (`docs/module_6_placebo_min5_sensitivity_dev.json`), widening cells $< 5$ immediately centered the placebo around base (`58.7th` pct) and placed the veto at `61.4th` pct (`p95 = −0.883`, `beats_placebo_p95 = False`).

---

## 3. Methodology & System Architecture

```text
data/raw/ (PIT snapshots, Yahoo OHLCV, FRED DTB3, SEC EDGAR 8-Ks, PhraseBank, LM dict)
  │  [SHA-256 manifests + enforce_dev_cutoff <= 2021-12-31]
  ▼
Module 1 (data/)     ──► SPY calendar, interior-only <=5d ffill, PIT sectors + CIK splits
  ▼
Module 2 (pairs/)    ──► 12m/6m walk-forward, alphabetical EG A~B, pooled BH/BY, β∈[0.2,5], OU t1/2∈[1,63]
  ▼
Module 3 (backtest/) ──► Next-open fills, 20 fixed slots (1/20 equity), DTB3 cash, 10bp/side, 1% borrow,
  │                      stop-loss lockout, time-stop reset, interior halt vs. delisting separation
  ▼
Module 4 (eval/)     ──► Stationary block bootstrap (L=20, B=10k), DSR (daily SR, Pearson kurt, N=72 & N_eff)
  ▼
Module 5 (nlp/)      ──► Causal UTC→ET SEC 8-K timing (usable_open_date <= signal_date), sentence filter,
  │                      M0 (TF-IDF+LR), M1 (LM), M2 (plain PyTorch BERT + val temp scaling T*=1.111)
  ▼
Module 6 (events/,   ──► Event study [-5,+20] cluster boot, RQ4 walk-forward logit, RQ5 Option A episode-disarm
          veto/)         entry veto + 1,000-rep matched placebo (min_cell_pool_size=5 for held-out)
  ▼
app/streamlit_app.py ──► Read-only 5-tab research dashboard displaying saved outputs only
```

### Core Statistical & Execution Rules
- **Walk-Forward Schedule:** 12-month formation, 6-month trading, 6-month step (`22` full dev windows, trading `2011-01-03` through `2021-12-31`). Held-out (`2022-01-01` through `2026-11-30`) runs `10` windows, including a 5-month trailing final window `W10` (`2026-07-01` to `2026-11-30`) that closes any open positions flat on the last real trading day (`EXIT_WINDOW_END`).
- **Pair Selection & Filtering:** Within-sector alphabetical regression $\log P_t^A = \hat\alpha + \hat\beta \log P_t^B + \varepsilon_t$. Pooled Benjamini–Hochberg ($q = 0.05$) and Benjamini–Yekutieli ($q = 0.05$) are applied across **all $m$ tested pairs** (all three active sectors combined; `18,282` total dev tests) *before* applying post-selection filters $\hat\beta \in [0.2, 5.0]$ and OU half-life $t_{1/2} \in [1, 63]$ days (fitted strictly on consecutive real non-forward-filled trading days with $0 < b < 1$).
- **Sizing & Execution:** Unit gross-exposure leg weights $w_A = \frac{1}{1+|\hat\beta|}$, $w_B = \frac{-\hat\beta}{1+|\hat\beta|}$. Fixed-slot capital allocation (`max_open_pairs = 20`, `1/20` of equity per slot; idle cash earns FRED `DTB3`). Signals evaluate at day-$t$ real close (`is_ffilled == False`) and fill at day-$(t+1)$ real open. `EXIT_STOP_LOSS` (`|z| >= 3.0`) locks out the pair for the rest of the window; `EXIT_TIME_STOP` (`ceil(2 * half_life)`) and Option A entry vetoes disarm the pair until $|z| \le z_{\text{out}}$ or $z$ changes sign.
- **Pre-Registered Trade-Set Split (`2026-12-15`, before touching EDGAR):** `bh` at `(1.5, 0.5, 3.0)` (`54` trades $\ge 50$) remains primary for **RQ1/RQ2**. Because `bh` has only `10 < 30` dev stop-outs, **RQ4/RQ5** use the `naive` book at the *same* BH-selected setting `(1.5, 0.5, 3.0)` (`2,065` trades, `571` stop-outs), avoiding a second parameter search; `bh` is reported secondary.
- **Causal SEC 8-K Timing:** SEC `acceptanceDateTime` (UTC ISO-8601 verified against raw SGML headers) is converted DST-aware to `America/New_York`. A filing becomes usable on the first NYSE trading day whose 09:30 ET open is strictly after acceptance (`usable_open_date`), and enters close-$t$ signals only when `usable_open_date <= signal_date` within a 5-trading-day lookback (eliminating any race condition on 13:00 ET early-close half-days).

---

## 4. Survivorship Audit & Energy Case Study

Point-in-time S&P 500 membership is anchored to commit `a2430f2a` of `fja05680/sp500_historical_components`, mapped by SEC CIK (preventing recycled-ticker contamination and splitting multi-entity tickers such as `GAS` into Nicor vs. AGL Resources). Before computing any returns, we enforced a **pre-registered 30% sector drop rule** on the mean formation-window ticker missing-entirely rate:

| Sector | Mean Window Ticker Missing | Mean Window Pair Missing | Exceeds 30% Rule? | Decision |
|---|---:|---:|:---:|---|
| `Utilities` | `13.69%` | `25.22%` | No | **Retained (Active, v1.1)** |
| `Financials_Banks` | `14.57%` | `27.77%` | No | **Retained (Active, v1.1)** |
| `Consumer_Staples` | `17.30%` | `30.98%` | No | **Activated (Pre-named replacement, v1.1)** |
| `Energy` *(Case Study)* | **`36.36%`** | **`59.37%`** | **Yes** | **Dropped from primary; archived case study** |

- **Why Energy failed coverage:** `29` of `57` unique 2010–2021 Energy entities remain missing entirely after Step A (`HFC -> DINO` recovered), including `4` retroactive post-2021 exits (`CTRA`, `HES`, `MRO`, `PXD`) and `25` in-period M&A, demotion, or distress exits (`COG`, `CXO`, `NBL`, `NFX`, `ANDV`, `APC`, `XTO`, etc.) with zero price history on Yahoo Finance and manual Stooq probes. Dropping high-attrition sectors likely makes active-universe results more favourable than for the market as a whole.
- **Missing-entirely vs. Truncated Exits:** Across all 22 dev windows, `0` open trades experienced a truncated exit (Yahoo drops removed companies *entirely* rather than truncating their histories). Therefore, the adverse delisting stress scenarios (`last_price`, `−30%`, `−100%` of leg notional — unit-tested on synthetic long and short delistings) produce identical empirical numbers and **do not bound survivorship bias from missing-entirely stocks**.
- **Held-Out Coverage & 2023 Bank Failures (`2022–2026`, `10` Windows, Frozen Active Sectors):** Keeping the three active sectors fixed from dev (`5` held-out entrants added: `BG`, `CASY`, `CEG` [new CIK `0001868275`], `VST`, `VYLR`), held-out mean formation-window missing rates were **`Utilities` `3.34%` ticker / `6.68%` pair** (`2` IPO-ineligible ticker-windows), **`Financials_Banks` `8.00%` / `14.82%`**, and **`Consumer_Staples` `4.54%` / `8.95%`**. Among the 2023 failed banks, **`SIVB`** and **`FRC`** had no Yahoo prices (`missing_entirely`), while **`SBNY`** had `579` daily observations through March 2023 (`present_in_prices`). Four other names (`K`, `WBA`, `AES` empty; `CMA` `1` obs `< 20`) also had no usable Yahoo prices (same treatment as dev), and two active-sector stocks removed before December 2026 (`KVUE`, `PBCT`) landed among `46` unclassified removed entrants.

---

## 5. Key Ablations, Sensitivities & NLP Evaluation (Dev `2010–2021`)

### 5.1 Selection Rule Comparison at `(1.5, 0.5, 3.0)` (`10 bp`/side, `1.0%` borrow)

| Rule | Surviving Pair-Windows | Trades | Stop-Outs | CAGR | Ann. Vol | Ann. Sharpe (95% Boot CI) | Max DD | Ann. Turnover | DSR (`N_raw=72`) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **`bh` (Primary)** | `23` (`11/22` cash) | `54` | `10` | `+0.51%` | `0.14%` | `−0.18 [−0.73, +0.36]` | `−0.42%` | `0.49x` | `0.0000` |
| `by` | `5` (`18/22` cash) | `19` | `1` | `+0.56%` | `0.07%` | `+0.47 [−0.24, +1.10]` | `−0.14%` | `0.17x` | `0.0061` |
| `naive` | `1,198` (`0/22` cash) | `2,065` | `571` | `−1.13%` | `1.81%` | `−0.92 [−1.54, −0.32]` | `−12.72%` | `18.86x` | `0.0000` |

### 5.2 Cost & Delisting Sensitivity (`bh` Primary)

| Cost / Side | Ann. Sharpe | CAGR | Max DD | | Delisting Scenario | Delistings | Ann. Sharpe |
|---:|---:|---:|---:|---|---:|---:|---:|
| `0 bp` | `+0.19` | `+0.56%` | `−0.39%` | | `last_price` | `0` | `−0.18` |
| `5 bp` | `+0.00` | `+0.54%` | `−0.41%` | | `−30%` adverse leg | `0` | `−0.18` |
| **`10 bp` (Primary)** | **`−0.18`** | **`+0.51%`** | **`−0.42%`** | | `−100%` adverse leg | `0` | `−0.18` |
| `20 bp` | `−0.55` | `+0.46%` | `−0.46%` | | *(synthetic long/short covered by unit tests)* | — | — |

### 5.3 NLP Benchmarks (`M0`, `M1`, `M2`) & Temperature Scaling ($T^* = 1.111$)

Pre-registered model selection picked **`M2_bert_calibrated`** (`bert-base-uncased`, plain PyTorch loop on MPS, `seed=42`, Epoch 3 best `val_loss=0.2083`, `val_macro_f1 = 0.9098`) strictly on Financial PhraseBank validation Macro-F1 before touching the domain 8-K labels.

| Split | Model | Macro-F1 | Brier Score | ECE (Tie-Safe) | Accuracy |
|---|---|---:|---:|---:|---:|
| PhraseBank Test (`n=518`) | `M0_tfidf_lr` (`C=5.0`) | `0.7981` | `0.2071` | `0.0491` | `86.5%` |
| PhraseBank Test (`n=518`) | `M1_loughran_mcdonald` | `0.4946` | `0.5032` | `0.0493` | `65.3%` |
| PhraseBank Test (`n=518`) | `M2_bert_uncalibrated` | `0.9331` | `0.0853` | `0.0255` | `94.8%` |
| PhraseBank Test (`n=518`) | **`M2_bert_calibrated`** ($T^*=1.111$) | **`0.9331`** | **`0.0840`** | **`0.0261`** | **`94.8%`** |
| Domain 8-K Unweighted (`n=180`) | `M0_tfidf_lr` | `0.5713` | `0.3441` | `0.0863` | `78.9%` |
| Domain 8-K Unweighted (`n=180`) | `M1_loughran_mcdonald` | `0.4853` | `0.4706` | `0.1377` | `64.4%` |
| Domain 8-K Unweighted (`n=180`) | **`M2_bert_calibrated`** | **`0.6490`** | **`0.3222`** | **`0.1347`** | **`80.0%`** |
| Domain 8-K IPW-Weighted (`n=180`) | `M0_tfidf_lr` | `0.6205` | `0.3716` | `0.1100` | `77.0%` |
| Domain 8-K IPW-Weighted (`n=180`) | `M1_loughran_mcdonald` | `0.5092` | `0.5334` | `0.0773` | `63.3%` |
| Domain 8-K IPW-Weighted (`n=180`) | **`M2_bert_calibrated`** | **`0.6812`** | **`0.3583`** | **`0.1424`** | **`78.3%`** |

- **Leakage Audit (`docs/module_5b_leakage_audit.json`):** `0` exact duplicates and `0` MinHash LSH near-duplicates ($\text{Jaccard} \ge 0.80$) across all 4 pairs (`train/val`, `train/test`, `val/test`, and `PhraseBank vs. domain_8k`).
- **Dev 8-K Corpus Scored:** `6,807` raw filings (`6,605` merged events, `279,297` total / `200,440` unique eligible sentences, `max_usable_open_date = 2021-12-27 <= 2021-12-31`).

---

## 6. Limitations, Disclosures & Next Steps

### 6.1 Limitations & Disclosures
1. **Domain-Set Provenance:** All 180 sentences in the domain evaluation set were independently hand-labelled by the author (blind to ticker, sector, item code, date, and all model predictions) following the Financial PhraseBank annotation question. The domain evaluation set is small (180 sentences) and labelled by a single annotator (the author), so inter-annotator agreement cannot be measured.
2. **Survivorship & Missing Price Coverage:** Yahoo Finance omits delisted companies entirely rather than truncating them (`0` empirical truncated exits in dev and held-out, so adverse delisting scenarios do not bound missing-entirely bias). Dropping `Energy` (`36.36%` missing) improves sample cleanliness at the cost of generality. In the held-out period (`2022–2026`), `SIVB`, `FRC`, `K`, `WBA`, `AES` (`0` obs), and `CMA` (`1` obs `< 20`) had no usable Yahoo prices (same treatment as dev; `SBNY` had `579` obs through March 2023), and two removed active-sector companies (`KVUE`, `PBCT`) could not be classified from current Wikipedia/SEC snapshots (`46` unclassified removed entrants total).
3. **BH Sparsity & T-Bill Cash Attribution:** In the held-out period, `bh` held cash in `6` of `10` windows (`34` trades total), so its `+3.94%` CAGR is almost entirely T-bill income (`end_equity = 1.2081`, `total_cash_income = 0.2076`) rather than trading alpha.
4. **Filing-Score Attenuation & RQ5 Tie Artifact:** Mean-pooling across ~25–42 eligible sentences per 8-K compresses event-level `filing_score` near 0 (`p01 = −0.14` dev), leaving `21` dynamic dev episodes and only `2` held-out episodes (`< 20`) at `τ = −0.1`. Held-out RQ5 is strictly **inconclusive (underpowered diagnostic, not evidence)**, and its `veto_mdd_placebo_percentile = 100.0` is caused by floating-point ties (`base_max_drawdown == veto_max_drawdown == −3.99%`, differing from placebo median/p95 by `3e-16`) and is **not evidence**.
5. **Negative Base Strategy for RQ4/RQ5:** Because `naive` has a negative Sharpe (`−0.92` dev, `−1.29` held-out), RQ4/RQ5 evaluate stop-out prediction and loss mitigation on a broad pairs book rather than net alpha generation.
6. **Held-Out Attempt 1 Crash & Resume Disclosure:** Attempt 1 (`p2-heldout-frozen-attempt1`, commit `ce90026`) failed loudly at 0.7s during Step 2 (`patch_membership_gap_from_wikipedia`) because Wikipedia split the S&P 500 Changes table off `List_of_S%26P_500_companies` onto `Historical_components_of_the_S%26P_500`. Zero held-out prices, T-bill rates, or SEC filings were loaded. After a parser-only fix selecting tables by HTML `id` across both pages (verified via a 502/503 closed-loop live membership reconciliation), Attempt 2 completed cleanly on `p2-heldout-frozen` (`de7a2cd`) via `--resume-after-crash` (logged in `docs/heldout/heldout_attempts.json` and `docs/data_changelog.md`).
7. **Hardware Determinism:** `M2` BERT fine-tuning and inference ran in plain PyTorch on Apple Silicon MPS with fixed seeds (`42`); MPS kernels are not guaranteed bit-for-bit deterministic across OS/driver updates.

### 6.2 Untested Next Steps (Not Implemented or Tested Here)
*The following directions follow directly from the empirical diagnostics above and were **not** tested in this study:*
- **Dynamic spread modeling:** Replace static 12-month OLS Engle–Granger with Kalman-filter dynamic hedge ratios or PCA/sector-factor residuals (Avellaneda–Lee) to reduce cash-heavy BH sparsity and remove alphabetical leg asymmetry.
- **Tail-sentence & market-supervised 8-K NLP:** Replace mean-pooling across whole 8-Ks with tail-sentence aggregation (e.g., top-$k$ most negative sentences or structured item indicators) or train a risk scorer directly on dev 8-K abnormal spread-divergence labels.
- **Open-position risk overlays:** Apply 8-K risk scores to de-risk already-open pairs or continuously scale slot weights by predicted stop-out probability, rather than gating only rare entry-day intersections.

---

## 7. Interactive Research Dashboard

A read-only 5-tab Streamlit dashboard (`app/streamlit_app.py`) renders saved development (`2010–2021`) and frozen held-out (`2022–2026`) outputs with zero live recomputation (Overview, Pair Explorer, Base vs. Veto vs. Placebo, NLP Calibration, and Robustness).

### Dashboard Walkthrough (`Held-out 2022–2026`)

https://github.com/user-attachments/assets/26643829-1519-4c52-87a8-f455975c3127

| Held-Out Overview & RQ Verdicts (`2022–2026`) | Held-Out Base vs. Veto vs. Placebo (`2022–2026`) |
|---|---|
| ![Held-Out Overview](docs/figures/dashboard_heldout_overview.png) | ![Held-Out Veto and Placebo](docs/figures/dashboard_heldout_veto.png) |

---

## 8. Reproducibility & Usage

### Getting the Data

`data/` is git-ignored (only the four SHA-256 manifests under `data/` are committed). On a fresh clone, the full test suite (`pytest -v`) runs out of the box with zero data downloads, whereas `scripts/run_dev.py` and the Streamlit dashboard (`app/streamlit_app.py`) require populating `data/` in the following order:

1. **Configure `.env` (never committed):** Copy `.env.example` to `.env` and set `SEC_USER_AGENT="Your Name your.email@domain.com"` for SEC EDGAR fair-access requests.
2. **Download market & PIT membership data (dev `2010–2021`):**
   ```bash
   python scripts/download_dev.py
   ```
   Downloads the SPY calendar, pinned `fja05680/sp500_historical_components` snapshot, Yahoo Finance OHLCV prices for the active sectors, and FRED `DTB3` daily T-bill yields into `data/raw/` and `data/processed/`.
3. **Run dev pair formation (required before EDGAR download):**
   ```bash
   python scripts/run_pairs_formation_dev.py
   ```
   Generates `data/processed/pairs_formation_dev.parquet`, which `download_edgar_dev.py` reads to determine the CIKs of naive-selected pairs.
4. **Download & extract dev SEC Form 8-K filings (`<= 2021-12-31`):**
   ```bash
   python scripts/download_edgar_dev.py
   ```
   Caches raw 8-K filings under `data/raw/edgar/` and writes `data/processed/edgar_8k_dev.parquet` and `data/processed/edgar_sentences_dev.parquet`.
5. **Manual third-party NLP downloads (non-redistributable):** Because their licences prohibit redistribution in this repository, download these two files manually and place them under `data/raw/nlp/`:
   - `data/raw/nlp/FinancialPhraseBank-v1.0.zip` (Financial PhraseBank v1.0, Malo et al., 2014)
   - `data/raw/nlp/Loughran-McDonald_MasterDictionary_1993-2025.csv` (Notre Dame SRAF Loughran–McDonald Master Dictionary)
   *(The 180-sentence blind domain evaluation set and key under `docs/domain_labels/` are already tracked in git.)*
6. **Train NLP models (`M0`, `M1`, `M2`) & score dev 8-Ks:**
   ```bash
   python scripts/run_nlp_stage5b_dev.py
   ```
   Builds PhraseBank splits, fine-tunes `bert-base-uncased` in plain PyTorch with temperature scaling, saves the frozen checkpoint to `data/models/m2_bert_best.pt`, and writes `data/processed/edgar_scored_dev.parquet`.

*Note: re-downloading may not reproduce the frozen inputs exactly (Yahoo drops delisted tickers, Wikipedia changes); the manifests (`data/MANIFEST.sha256`, `data/EDGAR_MANIFEST.sha256`, `data/NLP_MANIFEST.sha256`, `data/HELDOUT_MANIFEST.sha256`) let you check whether yours match. Pass `--skip-manifest-check` to `scripts/run_dev.py` if running on freshly downloaded data whose hashes differ from the frozen snapshots.*

### Running Checks, Development Pipeline & Dashboard

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run full static checks and unit/parity test suite (works on a fresh clone without data/)
ruff format --check src tests scripts app
ruff check src tests scripts app
mypy src tests app scripts/run_dev.py scripts/run_heldout.py
pytest -v

# Regenerate all development outputs (verifies SHA-256 manifests first; requires data/ above)
python scripts/run_dev.py

# Launch the read-only 5-tab research dashboard (requires data/processed/ above)
streamlit run app/streamlit_app.py
```

**Frozen held-out run (`2022–2026`):** The single-shot held-out evaluation is already complete (tag `p2-heldout-frozen` = commit `de7a2cd`, outputs committed under `docs/heldout/`, both attempts logged in `docs/heldout/heldout_attempts.json`). By design, `scripts/run_heldout.py` refuses to re-run once `docs/heldout/heldout_summary.json` exists.

---

## 9. References

- Bailey, D. H., & López de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality. *Journal of Portfolio Management*, 40(5), 94–107.
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing. *JRSS-B*, 57(1), 289–300.
- Benjamini, Y., & Yekutieli, D. (2001). The Control of the False Discovery Rate in Multiple Testing under Dependency. *Annals of Statistics*, 29(4), 1165–1188.
- Engle, R. F., & Granger, C. W. J. (1987). Co-Integration and Error Correction: Representation, Estimation, and Testing. *Econometrica*, 55(2), 251–276.
- Gatev, E., Goetzmann, W. N., & Rouwenhorst, K. G. (2006). Pairs Trading: Performance of a Relative-Value Arbitrage Rule. *Review of Financial Studies*, 19(3), 797–827.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. *ICML*.
- Loughran, T., & McDonald, B. (2011). When Is a Liability Not a Liability? Textual Analysis, Dictionaries, and 10-Ks. *Journal of Finance*, 66(1), 35–65.
- Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). Good Debt or Bad Debt: Detecting Semantic Orientations in Economic Texts. *JASIST*, 65(4), 782–796.
- Politis, D. N., & Romano, J. P. (1994). The Stationary Bootstrap. *JASA*, 89(428), 1303–1313.

---

## 10. License

Released under the [MIT License](LICENSE). This license covers the repository code only; third-party data sources (Yahoo Finance, FRED, SEC EDGAR, Financial PhraseBank, Loughran–McDonald Master Dictionary, and Wikipedia/S&P 500 historical snapshots) retain their own terms and licences.
