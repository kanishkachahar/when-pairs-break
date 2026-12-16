"""M1 baseline: Loughran-McDonald financial sentiment lexicon with val-tuned thresholds & probs."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from whenpairs.nlp.calibration import compute_macro_f1

_ALPHA_TOKEN_RE = re.compile(r"[a-z]+")


def compute_lm_raw_scores(
    texts: list[str],
    positive_words: frozenset[str],
    negative_words: frozenset[str],
    smoothing: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute smoothed LM lexicon score ``(pos - neg) / (pos + neg + smoothing)`` per sentence."""
    n = len(texts)
    raw_scores = np.zeros(n, dtype=float)
    pos_counts = np.zeros(n, dtype=float)
    neg_counts = np.zeros(n, dtype=float)

    for i, txt in enumerate(texts):
        tokens = _ALPHA_TOKEN_RE.findall(str(txt).lower())
        n_pos = sum(1 for tok in tokens if tok in positive_words)
        n_neg = sum(1 for tok in tokens if tok in negative_words)
        pos_counts[i] = float(n_pos)
        neg_counts[i] = float(n_neg)
        raw_scores[i] = float((n_pos - n_neg) / (n_pos + n_neg + smoothing))

    return raw_scores, pos_counts, neg_counts


@dataclass
class LoughranMcDonaldModel:
    """Loughran-McDonald dictionary baseline (thresholds & prob calibrator fitted on val only)."""

    positive_words: frozenset[str]
    negative_words: frozenset[str]
    smoothing: float
    t_neg: float
    t_pos: float
    calibrator: LogisticRegression
    val_macro_f1: float

    def raw_scores(self, texts: list[str]) -> np.ndarray:
        scores, _, _ = compute_lm_raw_scores(
            texts, self.positive_words, self.negative_words, smoothing=self.smoothing
        )
        return scores

    def predict(self, texts: list[str]) -> np.ndarray:
        """Classify sentences via val-tuned thresholds ``(t_neg, t_pos)`` on raw LM score."""
        scores = self.raw_scores(texts)
        preds = np.ones(len(scores), dtype=int)  # default neutral (1)
        preds[scores <= self.t_neg] = 0  # negative
        preds[scores >= self.t_pos] = 2  # positive
        return preds

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Return val-calibrated 3-class probabilities ``[P(neg), P(neu), P(pos)]``."""
        scores = self.raw_scores(texts).reshape(-1, 1)
        return np.asarray(self.calibrator.predict_proba(scores), dtype=float)


def fit_loughran_mcdonald(
    val_texts: list[str],
    y_val: np.ndarray,
    positive_words: frozenset[str],
    negative_words: frozenset[str],
    smoothing: float = 1.0,
    seed: int = 42,
) -> LoughranMcDonaldModel:
    """Tune LM thresholds and fit 1D logistic probability calibrator strictly on PhraseBank val."""
    val_scores, _, _ = compute_lm_raw_scores(
        val_texts, positive_words, negative_words, smoothing=smoothing
    )

    # Candidate negative/positive thresholds from observed score grid plus standard levels
    neg_grid = sorted(
        set(
            [-0.75, -0.60, -0.50, -0.40, -0.33, -0.25, -0.20, -0.15, -0.10, -0.05]
            + [round(float(x), 4) for x in val_scores if x < 0]
        )
    )
    pos_grid = sorted(
        set(
            [0.05, 0.10, 0.15, 0.20, 0.25, 0.33, 0.40, 0.50, 0.60, 0.75]
            + [round(float(x), 4) for x in val_scores if x > 0]
        )
    )

    best_f1 = -1.0
    best_t_neg = -0.25
    best_t_pos = 0.25
    for tn in neg_grid:
        for tp in pos_grid:
            preds = np.ones(len(val_scores), dtype=int)
            preds[val_scores <= tn] = 0
            preds[val_scores >= tp] = 2
            f1 = compute_macro_f1(y_val, preds)
            if f1 > best_f1 + 1e-12:
                best_f1 = f1
                best_t_neg = float(tn)
                best_t_pos = float(tp)

    # 1D multinomial logistic probability calibration: raw LM score -> [P(neg), P(neu), P(pos)]
    calibrator = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    calibrator.fit(val_scores.reshape(-1, 1), y_val)

    return LoughranMcDonaldModel(
        positive_words=positive_words,
        negative_words=negative_words,
        smoothing=float(smoothing),
        t_neg=best_t_neg,
        t_pos=best_t_pos,
        calibrator=calibrator,
        val_macro_f1=float(best_f1),
    )


def summarize_m1_model(model: LoughranMcDonaldModel) -> dict[str, Any]:
    """Return JSON-serializable summary of M1 LM dictionary configuration."""
    return {
        "model_name": "M1_loughran_mcdonald",
        "n_positive_words": len(model.positive_words),
        "n_negative_words": len(model.negative_words),
        "smoothing": model.smoothing,
        "val_tuned_t_neg": model.t_neg,
        "val_tuned_t_pos": model.t_pos,
        "val_macro_f1": model.val_macro_f1,
    }
