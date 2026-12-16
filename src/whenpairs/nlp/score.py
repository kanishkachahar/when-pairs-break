"""Pre-registered validation model selection and batched SEC 8-K corpus sentiment scoring."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
import pandas as pd


class ProbScorer(Protocol):
    """Protocol for any 3-class sentiment model returning ``[P(neg), P(neu), P(pos)]``."""

    def predict_proba(self, texts: list[str]) -> np.ndarray: ...


def select_best_model_on_validation(
    val_metrics_by_model: dict[str, dict[str, Any]],
) -> str:
    """Apply pre-registered selection rule: highest PhraseBank validation Macro-F1.

    Tie-break: lower validation Brier score, then deterministic model name order.
    Fixed strictly on PhraseBank validation regardless of domain-set results.
    """
    if not val_metrics_by_model:
        raise ValueError("Cannot select model from empty validation metrics dict.")

    ranked = sorted(
        val_metrics_by_model.items(),
        key=lambda kv: (
            -round(float(kv[1]["macro_f1"]), 12),
            round(float(kv[1]["brier"]), 12),
            kv[0],
        ),
    )
    return ranked[0][0]


def build_sec_edgar_url(cik: str, accession_numbers: str) -> str:
    """Build clickable SEC EDGAR Archives index URL for the first accession in an event."""
    first_acc = str(accession_numbers).split("|")[0].strip()
    if not first_acc:
        return ""
    cik_int = str(int(str(cik)))
    acc_nd = first_acc.replace("-", "")
    return f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nd}/{first_acc}-index.htm"


def score_edgar_corpus(
    events_df: pd.DataFrame,
    sentences_df: pd.DataFrame,
    model: ProbScorer,
    model_id: str,
    batch_size: int = 256,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score all eligible 8-K sentences and aggregate to filing-event scores.

    Deduplicates unique sentences by ``sentence_sha256`` before inference so identical sentences
    receive identical probabilities and run ~30% faster.

    Filing score definition (Spec Section 2.7, p. 11):
      ``filing_score = mean(P(positive) - P(negative))`` over eligible sentences in the filing.
    Also records the single most-negative eligible sentence and its score for dashboard hover
    and secondary diagnostics.
    """
    unique_df = (
        sentences_df[["sentence_sha256", "sentence"]]
        .drop_duplicates(subset=["sentence_sha256"], keep="first")
        .reset_index(drop=True)
    )
    texts = unique_df["sentence"].astype(str).tolist()
    n_u = len(texts)

    # Sort globally by text length before chunking so every inference batch has tight padding
    order = sorted(range(n_u), key=lambda i: len(texts[i]))
    probs = np.zeros((n_u, 3), dtype=np.float64)
    chunk_size = max(batch_size, 2048)
    for start in range(0, n_u, chunk_size):
        idx_chunk = order[start : start + chunk_size]
        txt_chunk = [texts[i] for i in idx_chunk]
        probs[idx_chunk] = np.asarray(model.predict_proba(txt_chunk), dtype=np.float64)
        done = start + len(idx_chunk)
        if done % 20480 == 0 or done == n_u:
            print(f"  Scored {done:,}/{n_u:,} unique 8-K sentences with {model_id}", flush=True)
    unique_scored = pd.DataFrame(
        {
            "sentence_sha256": unique_df["sentence_sha256"].astype(str),
            "p_neg": probs[:, 0],
            "p_neu": probs[:, 1],
            "p_pos": probs[:, 2],
            "sent_score": probs[:, 2] - probs[:, 0],
        }
    )

    sent_scored = sentences_df[
        [
            "event_id",
            "cik",
            "ticker",
            "sector",
            "filing_date",
            "usable_open_date",
            "eligible_items",
            "stratum",
            "source_part",
            "sentence_idx",
            "sentence_sha256",
            "sentence",
        ]
    ].merge(unique_scored, on="sentence_sha256", how="left", validate="many_to_one")

    # Aggregate to filing-event level
    agg_rows: list[dict[str, Any]] = []
    grouped = {str(eid): grp for eid, grp in sent_scored.groupby("event_id", sort=False)}

    for ev in events_df.itertuples(index=False):
        eid = str(ev.event_id)
        grp = grouped.get(eid)
        if grp is None or grp.empty:
            n_sents = 0
            filing_score = 0.0
            mean_p_neg = float("nan")
            mean_p_neu = float("nan")
            mean_p_pos = float("nan")
            min_sent_score = 0.0
            most_neg_sent = ""
            has_elig = False
        else:
            n_sents = int(len(grp))
            scores_arr = grp["sent_score"].to_numpy(dtype=float)
            filing_score = float(np.mean(scores_arr))
            mean_p_neg = float(grp["p_neg"].mean())
            mean_p_neu = float(grp["p_neu"].mean())
            mean_p_pos = float(grp["p_pos"].mean())
            min_idx = int(np.argmin(scores_arr))
            min_sent_score = float(scores_arr[min_idx])
            most_neg_sent = str(grp["sentence"].iloc[min_idx])
            has_elig = True

        agg_rows.append(
            {
                "event_id": eid,
                "cik": str(ev.cik),
                "ticker": str(ev.ticker),
                "sector": str(ev.sector),
                "filing_date": str(ev.filing_date),
                "usable_open_date": str(ev.usable_open_date),
                "acceptance_et": str(ev.acceptance_et),
                "accession_numbers": str(ev.accession_numbers),
                "eligible_items": str(ev.eligible_items),
                "has_ex99_1": bool(ev.has_ex99_1),
                "n_filings_merged": int(ev.n_filings_merged),
                "has_eligible_sentences": has_elig,
                "n_eligible_sentences": n_sents,
                "scoring_model": model_id,
                "filing_score": filing_score,
                "mean_p_neg": mean_p_neg,
                "mean_p_neu": mean_p_neu,
                "mean_p_pos": mean_p_pos,
                "min_sentence_score": min_sent_score,
                "most_negative_sentence": most_neg_sent,
                "edgar_url": build_sec_edgar_url(str(ev.cik), str(ev.accession_numbers)),
            }
        )

    events_scored_df = pd.DataFrame(agg_rows)
    return events_scored_df, sent_scored
