# Domain 8-K Sentence Labelling Guide (`docs/domain_labels/domain_8k_to_label.csv`)

## Purpose
This guide defines the annotation protocol for the **180 blind 8-K sentences** used as the **held-out domain evaluation set for RQ3** (comparing M0 TF-IDF+LR, M1 Loughran–McDonald dictionary, and M2 fine-tuned BERT).

- **Blindness rule:** `docs/domain_labels/domain_8k_to_label.csv` contains **only** `sentence_id`, `sentence`, and an empty `label` column, in randomised row order. Do **not** inspect `domain_8k_key.csv` while labelling.
- **Isolation rule:** These labels are **never** used for training, threshold tuning, or model selection — only for final RQ3 domain evaluation.
- **Where to save:** Save your completed file as **`docs/domain_labels/domain_8k_labelled.csv`** (exact same columns, every row filled with one of the three exact lowercase labels below).
- **Provenance:** All 180 sentences in the domain evaluation set were independently hand-labelled by the author (blind to ticker, sector, item code, date, and all model predictions) following the Financial PhraseBank annotation question.

---

## Annotation Question (Aligned with Financial PhraseBank — Malo et al., 2014)

> **From an investor's perspective, is the information in this sentence likely to have a `positive`, `negative`, or `neutral` impact on the company's stock price?**

Use **strictly one** of the three exact lowercase strings in the `label` column:

| Label | When to Use | Typical 8-K Signals |
|---|---|---|
| **`positive`** | Clear favourable surprise or value-creating development for equity holders. | Earnings/revenue beat, raised guidance, dividend increase, share repurchase authorization, favourable regulatory/rate-case approval, accretive contract win, debt reduction/upgrade. |
| **`negative`** | Clear unfavourable surprise, financial distress, or value-destroying event for equity holders. | Earnings miss, lowered/withdrawn guidance, asset impairment or restructuring charges (`Item 2.05/2.06`), material contract termination (`Item 1.02`), financial restatement / non-reliance (`Item 4.02`), bankruptcy (`Item 1.03`), unexpected executive departure or regulatory penalty/litigation loss. |
| **`neutral`** | Routine disclosure, procedural/legal mechanics, factual description with no clear directional equity signal, or balanced/ambiguous facts. | Routine board appointment or scheduled retirement, entering a standard credit facility renewal without distressed terms, describing exhibit attachments, announcing conference call times, reporting GAAP-to-non-GAAP definitions, routine dividend declaration at unchanged rate. |

---

## Neutral Boilerplate & Tricky Examples

1. **Routine Exhibit / Furnishing Disclosure → `neutral`**
   - *"On October 28, 2021, the Company issued a press release announcing its financial results for the third quarter ended September 30, 2021, a copy of which is attached hereto as Exhibit 99.1."*
2. **Procedural Governance / Routine Election → `neutral`**
   - *"Effective May 1, 2019, the Board of Directors elected Jane Doe as an independent director and appointed her to serve on the Audit Committee."*
3. **Standard Credit Agreement Description (No Distress Terms) → `neutral`**
   - *"Borrowings under the Amended Credit Agreement will bear interest at a floating rate based on LIBOR plus an applicable margin determined by the Company's credit ratings."*
4. **Non-GAAP Accounting Definition → `neutral`**
   - *"Operating earnings exclude mark-to-market impacts of economic hedging activities and certain other items that management believes are not indicative of ongoing operations."*
5. **Clear Negative Example → `negative`**
   - *"As a result of the decline in wholesale power prices, the Company recorded a non-cash pre-tax goodwill impairment charge of $620 million during the fourth quarter."*
6. **Clear Positive Example → `positive`**
   - *"Based on strong commercial volume growth, management raised its full-year adjusted diluted earnings per share guidance to $4.35 to $4.55 from the prior range of $4.05 to $4.25."*

---

## Quick Checklist Before Returning `domain_8k_labelled.csv`
- All 180 rows (`S001`–`S180`) have a non-empty `label` strictly in `{positive, neutral, negative}` (lowercase, no extra spaces).
- Do not sort, delete, or modify `sentence_id` or `sentence`.
- Once returned, we will record its SHA-256 hash in `data/EDGAR_MANIFEST.sha256` and proceed to Stage 5B.
