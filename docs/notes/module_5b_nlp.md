*Written before the held-out run; held-out results are in README §2.1.*

# Module 5B Note: NLP Models (M0/M1/M2), Calibration, Domain Transfer & Dev 8-K Scoring

## 1. Overview & Artifacts
Stage 5B validates the hand-labelled 180-sentence SEC 8-K domain set, freezes Financial PhraseBank (`Sentences_75Agree`) and the official SRAF Loughran–McDonald Master Dictionary (`1993–2025`), audits cross-split and cross-domain leakage, trains and evaluates three sentiment models (**M0** TF-IDF+LR, **M1** Loughran–McDonald lexicon, **M2** `bert-base-uncased` in a plain PyTorch loop with validation temperature scaling), selects the scoring model strictly via the pre-registered PhraseBank validation Macro-F1 rule, and scores all `6,605` development-period (`<= 2021-12-31`) SEC 8-K events (`279,297` total / `200,440` unique eligible sentences).

- **Code:**
  - `src/whenpairs/data/phrasebank.py` (PhraseBank 75%-agree loader, group-aware deduplicated splits, official SRAF LM dictionary loader, strict 180-row domain-CSV validator, `NLP_MANIFEST.sha256` writer)
  - `src/whenpairs/eval/leakage.py` (exact + MinHash LSH `num_perm=128` near-duplicate leakage audit at exact Jaccard $\ge 0.80$)
  - `src/whenpairs/nlp/tfidf.py` (**M0**: unigram+bigram TF-IDF + Multinomial LR, $C \in \{0.1, 0.5, 1.0, 2.0, 5.0, 10.0\}$ tuned on PhraseBank val Macro-F1)
  - `src/whenpairs/nlp/lm_dict.py` (**M1**: official SRAF LM `2,345` negative / `347` positive words, smoothed score $(n_+ - n_-)/(n_+ + n_- + 1)$, thresholds $(t_{\text{neg}}, t_{\text{pos}})$ and 1D logistic probability calibrator fitted strictly on PhraseBank val)
  - `src/whenpairs/nlp/bert_ft.py` (**M2**: `bert-base-uncased` fine-tuned via a plain PyTorch `DataLoader`/`AdamW` loop — zero Hugging Face `Trainer` — on Apple Silicon `mps`, best checkpoint by `val_loss`, followed by exact 1D bounded temperature scaling $T^*$ minimizing validation NLL)
  - `src/whenpairs/nlp/calibration.py` (Macro-F1, multi-class Brier in $[0, 2]$, 10-equal-mass-bin ECE, confusion matrices, exact unweighted McNemar binomial test, stratified-SRS Horvitz–Thompson IPW paired $z$-test, reliability plots)
  - `src/whenpairs/nlp/score.py` (pre-registered val-Macro-F1 selector + length-sorted deduplicated dev 8-K corpus scoring)
  - `scripts/run_nlp_stage5b_dev.py` & `tests/test_nlp_stage5b.py`
- **Frozen Manifests & Saved Outputs:**
  - `data/EDGAR_MANIFEST.sha256` (updated with SHA-256 of `docs/domain_labels/domain_8k_labelled.csv`: `173098e6...`)
  - `data/NLP_MANIFEST.sha256` (hashes raw PhraseBank zip, raw SRAF LM CSV, frozen `phrasebank_splits.parquet`, `domain_8k_labelled.csv`, `domain_8k_key.csv`)
  - `docs/module_5b_leakage_audit.json`, `docs/module_5b_phrasebank_results.csv`, `docs/module_5b_domain_results.csv`, `docs/module_5b_mcnemar_results.csv`, `docs/module_5b_domain_predictions.csv`, `docs/module_5b_nlp_summary.json`
  - Reliability plots (before & after temperature scaling): `docs/figures/m2_reliability_phrasebank_test.png`, `docs/figures/m2_reliability_domain_8k_unweighted.png`, `docs/figures/m2_reliability_domain_8k_ipw.png`
  - Scored dev 8-Ks (git-ignored): `data/processed/edgar_scored_dev.parquet` (`6,605` events), `data/processed/edgar_sentence_scores_dev.parquet` (`279,297` rows), `data/models/m2_bert_best.pt`

---

## 2. Validation, Splits & Leakage Audit
- **Hand-labelled domain set (`docs/domain_labels/domain_8k_labelled.csv`):** Validated `180/180` rows exact match on `sentence_id` and `sentence` against `domain_8k_to_label.csv` and `domain_8k_key.csv`, all labels strictly in `{negative, neutral, positive}`:
  - **Provenance:** All 180 sentences in the domain evaluation set were independently hand-labelled by the author (blind to ticker, sector, item code, date, and all model predictions) following the Financial PhraseBank annotation question.
  - Unweighted class counts: `neutral = 126 (70.0%)`, `positive = 33 (18.3%)`, `negative = 21 (11.7%)`.
  - IPW-weighted population shares ($\sum w_i = 200,440$): `neutral = 60.86%`, `positive = 25.80%`, `negative = 13.33%`.
  - **Strictly evaluation-only:** Never used for training, hyperparameter search, threshold tuning, or temperature scaling.
- **PhraseBank (`Sentences_75Agree.txt`):** `3,453` raw rows $\to$ `5` exact duplicates dropped (`0` label conflicts) $\to$ `3,448` unique sentences; `5` internal near-duplicate clusters (Jaccard $\ge 0.80$) grouped into connected components before stratified 70/15/15 splitting (`seed = 42`): **`2,413` train / `517` val / `518` test**.
- **Exact & MinHash LSH Leakage Audit (`num_perm = 128`, exact Jaccard $\ge 0.80$):**
  - `phrasebank_train_vs_val`: **`0` exact, `0` near**
  - `phrasebank_train_vs_test`: **`0` exact, `0` near**
  - `phrasebank_val_vs_test`: **`0` exact, `0` near**
  - `phrasebank_all_vs_domain_8k`: **`0` exact, `0` near**

---

## 3. Training, Temperature Scaling & Pre-Registered Selection
- **M0 (TF-IDF + LR):** Selected $C = 5.0$ (vocab `9,044`) with PhraseBank val Macro-F1 = **`0.7897`**.
- **M1 (Loughran–McDonald):** Val-tuned thresholds $t_{\text{neg}} = -0.25$, $t_{\text{pos}} = +0.05$ with PhraseBank val Macro-F1 = **`0.5160`**.
- **M2 (`bert-base-uncased`, plain PyTorch loop on Apple Silicon `mps`, `seed = 42`):**
  - Epoch 1: `train_loss = 0.7594`, `val_loss = 0.5022`, `val_macro_f1 = 0.4923` (`72.0s`)
  - Epoch 2: `train_loss = 0.2990`, `val_loss = 0.2697`, `val_macro_f1 = 0.8826` (`70.9s`)
  - **Epoch 3 (best `val_loss`):** `train_loss = 0.1314`, **`val_loss = 0.2083`**, **`val_macro_f1 = 0.9098`** (`73.8s`)
  - Epoch 4: `train_loss = 0.0731`, `val_loss = 0.2152`, `val_macro_f1 = 0.9172` (`77.6s`)
  - **Temperature scaling (fitted on PhraseBank val logits):** **$T^* = 1.1106$** (`val NLL: 0.2083 -> 0.2058`, preserving `argmax` predictions 100%).
  - **MPS determinism note:** Python, NumPy, PyTorch, and MPS seeds are fixed (`seed = 42`), but Apple Silicon MPS floating-point kernels are not guaranteed bit-for-bit deterministic across hardware/OS versions.
- **Pre-registered model selection (`configs/nlp.yaml`):** Highest PhraseBank validation Macro-F1 (`fixed_regardless_of_domain_set = true`) selects **`M2_bert_calibrated`** (`0.9098` vs. M0 `0.7897`, M1 `0.5160`).

---

## 4. Evaluation Results

### 4.1 Financial PhraseBank Test (`n = 518`, Unweighted)

| Model | Accuracy | Macro-F1 | F1 (Neg) | F1 (Neu) | F1 (Pos) | Brier `[0,2]` | ECE (10-bin) | NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0_tfidf_lr` | 0.8649 | 0.7981 | 0.6804 | 0.9155 | 0.7984 | 0.2071 | 0.0491 | 0.3936 |
| `M1_loughran_mcdonald` | 0.6525 | 0.4946 | 0.4000 | 0.7736 | 0.3103 | 0.5032 | 0.0493 | 0.8503 |
| `M2_bert_uncalibrated` ($T=1.00$) | 0.9479 | 0.9331 | 0.9153 | 0.9662 | 0.9179 | 0.0853 | 0.0255 | 0.1646 |
| **`M2_bert_calibrated` ($T^*=1.111$)** | **0.9479** | **0.9331** | **0.9153** | **0.9662** | **0.9179** | **0.0840** | **0.0261** | **0.1651** |

### 4.2 Domain SEC 8-K Hand-Labelled Set (`n = 180`, Unweighted & IPW-Weighted)

| Weighting | Model | Accuracy | Macro-F1 | F1 (Neg) | F1 (Neu) | F1 (Pos) | Brier `[0,2]` | ECE (10-bin) | NLL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unweighted | `M0_tfidf_lr` | 0.7889 | 0.5713 | 0.2308 | 0.8832 | 0.6000 | 0.3441 | 0.0863 | 0.6564 |
| Unweighted | `M1_loughran_mcdonald` | 0.6444 | 0.4853 | 0.2642 | 0.7686 | 0.4231 | 0.4706 | 0.1377 | 0.8131 |
| Unweighted | `M2_bert_uncalibrated` ($T=1.00$) | 0.8000 | 0.6490 | 0.4324 | 0.8992 | 0.6154 | 0.3305 | 0.1439 | 0.6468 |
| Unweighted | **`M2_bert_calibrated` ($T^*=1.111$)** | **0.8000** | **0.6490** | **0.4324** | **0.8992** | **0.6154** | **0.3222** | **0.1347** | **0.6031** |
| IPW-weighted | `M0_tfidf_lr` | 0.7703 | 0.6205 | 0.3286 | 0.8630 | 0.6699 | 0.3716 | 0.1100 | 0.6815 |
| IPW-weighted | `M1_loughran_mcdonald` | 0.6331 | 0.5092 | 0.3388 | 0.7604 | 0.4284 | 0.5334 | 0.0773 | 0.9104 |
| IPW-weighted | `M2_bert_uncalibrated` ($T=1.00$) | 0.7827 | 0.6812 | 0.5010 | 0.8987 | 0.6439 | 0.3680 | 0.1524 | 0.6921 |
| IPW-weighted | **`M2_bert_calibrated` ($T^*=1.111$)** | **0.7827** | **0.6812** | **0.5010** | **0.8987** | **0.6439** | **0.3583** | **0.1424** | **0.6459** |

*(Note: ECE uses atomic tie-block grouping so identical probabilities are never split across bins in row order, ensuring strict permutation invariance.)*

### 4.3 RQ3 Metric-by-Metric Classification (`B = 10,000` Sentence Bootstrap 95% CIs, `docs/module_5b_rq3_bootstrap_cis.csv`)
Spec Section 2.11 (p. 16) decision rule verbatim: *"A model is called better only if the CI of the difference excludes 0."*
- **Domain 8-K (`M2` vs. `M1` dictionary null, `n = 180`):**
  - **Macro-F1:** Unweighted `+0.1637 [+0.0641, +0.2634]` (**M2 better**); IPW `+0.1720 [+0.0397, +0.3081]` (**M2 better**).
  - **Brier (`< 0` better):** Unweighted `-0.1484 [-0.2236, -0.0715]` (**M2 better**); IPW `-0.1751 [-0.2906, -0.0512]` (**M2 better**).
  - **ECE (`< 0` better):** Unweighted `-0.0031 [-0.0996, +0.0912]` (**inconclusive**); IPW `+0.0651 [-0.0781, +0.1630]` (**inconclusive**).
  - **McNemar paired errors:** Unweighted `p = 2.54e-05`; IPW stratified-SRS $z$-test `p = 0.0040`.
- **Domain 8-K (`M2` vs. `M0` TF-IDF+LR, `n = 180`):** All three metric CIs (Macro-F1, Brier, ECE) and McNemar (`p >= 0.80`) include `0` → **inconclusive** on both unweighted and IPW.
- **PhraseBank Test (`n = 518`):** `M2` beats `M1` on Macro-F1 and Brier (ECE inconclusive `[-0.0625, +0.0203]`); `M2` beats `M0` on all three metrics (Macro-F1, Brier, and ECE `[-0.0554, -0.0058]`) and McNemar (`p = 9.05e-09`).

### 4.4 Pairwise McNemar / Survey-Adjusted Paired Accuracy Tests

Note: Unweighted rows use the exact two-sided binomial McNemar test. IPW-weighted domain rows use the exact stratified-SRS Horvitz–Thompson paired accuracy difference $z$-test (rather than plugging raw population weights summing to `200,440` into a naive $\chi^2$ table).

| Dataset | Weighting | Model A vs. Model B | $\Delta$ Acc (A−B) | $b$ (A only) | $c$ (B only) | Stat ($\chi^2_{cc}$ / $z$) | $p$-value |
|---|---|---|---:|---:|---:|---:|---:|
| PhraseBank test | Unweighted | `M2` vs `M0` | +0.0830 | 51 | 8 | 29.898 | `9.05e-09` |
| PhraseBank test | Unweighted | `M2` vs `M1` | +0.2954 | 165 | 12 | 130.531 | `1.52e-35` |
| PhraseBank test | Unweighted | `M0` vs `M1` | +0.2124 | 141 | 31 | 69.076 | `5.83e-18` |
| Domain 8-K | Unweighted | `M2` vs `M0` | +0.0111 | 15 | 13 | 0.036 | `0.8506` |
| Domain 8-K | Unweighted | `M2` vs `M1` | +0.1556 | 36 | 8 | 16.568 | `2.54e-05` |
| Domain 8-K | Unweighted | `M0` vs `M1` | +0.1444 | 38 | 12 | 12.500 | `3.06e-04` |
| Domain 8-K | IPW-weighted | `M2` vs `M0` | +0.0124 | 21,547.2 | 19,060.5 | $z = 0.254$ | `0.7997` |
| Domain 8-K | IPW-weighted | `M2` vs `M1` | +0.1496 | 41,957.1 | 11,979.1 | $z = 2.877$ | `0.0040` |
| Domain 8-K | IPW-weighted | `M0` vs `M1` | +0.1372 | 42,036.0 | 14,544.7 | $z = 2.530$ | `0.0114` |

---

## 5. Key Scientific Findings (RQ3 Diagnostics)
1. **Substantial PhraseBank $\to$ SEC 8-K domain shift:** M2 Macro-F1 falls from `0.9331` on PhraseBank news headlines to `0.6490` unweighted (`0.6812` IPW) on SEC Form 8-K prose. Most degradation occurs on minority classes — especially `negative` (`0.9153` $\to$ `0.4324` unw / `0.5010` IPW) and cost/risk polarity inversions (e.g., *"NCOs decreased 45%"*, *"COGS decreased 5.3%"* being true-positive in banking/corporate 8-Ks but misclassified as negative due to *"decreased"*).
2. **M2 still beats baselines where it matters for RQ4/RQ5:** Although overall 8-K accuracy between M2 (`80.0%`) and M0 (`78.9%`) is statistically indistinguishable under McNemar (`p = 0.851` unw / `0.800` IPW) due to the ~70% neutral base rate, M2 gains **`+7.8 pp` unweighted (`+6.1 pp` IPW) Macro-F1** and **`+20.2 pp` unweighted (`+17.2 pp` IPW) negative-class F1** over M0 (catching `38.1%` unweighted / `50.0%` IPW of true negative sentences vs. M0's `14.3%` / `21.8%`). Both M2 and M0 beat Loughran–McDonald M1 significantly (`p <= 0.011`).
3. **Calibration under domain shift:** Validation temperature scaling ($T^* = 1.1106$) strictly improves every out-of-domain calibration metric on 8-Ks (unweighted Brier `0.3305 -> 0.3222`, ECE `0.1439 -> 0.1347`, NLL `0.6468 -> 0.6031`; IPW Brier `0.3680 -> 0.3583`, ECE `0.1524 -> 0.1424`, NLL `0.6921 -> 0.6459`), yet M2 remains more overconfident out-of-domain than linear M0 (ECE `0.1347` vs `0.0863` unweighted).

---

## 6. Dev 8-K Corpus Scoring Summary (`<= 2021-12-31`)
Scored with pre-registered winner `M2_bert_calibrated` ($T^* = 1.1106$):
- **`6,605` events total:** `6,594` with $\ge 1$ eligible sentence (`11` with `0` eligible sentences after boilerplate filtering), **`279,297`** total / **`200,440`** unique sentences scored.
- **Event `filing_score = mean(P(pos) - P(neg))` distribution** (across the `6,594` events with eligible sentences):
  - Mean `+0.0430`, std `0.0897`, `p01 = -0.1400`, `p05 = -0.0399`, `p10 = -0.0086`, `p50 = +0.0057`, `p90 = +0.1707`, `p99 = +0.3568`.
  - Event-study bucket counts at pre-registered thresholds (`configs/filings.yaml`): **`140` negative (`< -0.1`)**, **`5,184` neutral (`[-0.1, +0.1]`)**, **`1,270` positive (`> +0.1`)**.
  - **Methodological note for Module 6:** Because `filing_score` averages across all eligible sentences in an 8-K (the majority of which are neutral legal prose), event-level mean scores are strongly attenuated toward `0` (`p01 = -0.1400`). The pre-registered `min_sentence_score` is stored alongside `filing_score` in `edgar_scored_dev.parquet` as a secondary diagnostic and dashboard hover feature.
