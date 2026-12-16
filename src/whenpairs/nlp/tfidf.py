"""M0 baseline: TF-IDF (unigrams + bigrams) + Multinomial Logistic Regression."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from whenpairs.nlp.calibration import compute_macro_f1, compute_multiclass_brier


@dataclass
class TfidfLRModel:
    """Trained M0 TF-IDF + Multinomial Logistic Regression model."""

    vectorizer: TfidfVectorizer
    clf: LogisticRegression
    best_c: float
    val_macro_f1: float
    c_grid_results: list[dict[str, float]]

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Return calibrated (N, 3) class probabilities ordered [negative, neutral, positive]."""
        x_mat = self.vectorizer.transform(texts)
        probs = np.asarray(self.clf.predict_proba(x_mat), dtype=float)
        return probs

    def predict(self, texts: list[str]) -> np.ndarray:
        """Return predicted class IDs in {0, 1, 2}."""
        return np.asarray(np.argmax(self.predict_proba(texts), axis=1), dtype=int)


def fit_tfidf_lr(
    train_texts: list[str],
    y_train: np.ndarray,
    val_texts: list[str],
    y_val: np.ndarray,
    ngram_range: tuple[int, int] = (1, 2),
    c_grid: list[float] | None = None,
    seed: int = 42,
) -> TfidfLRModel:
    """Fit M0 on PhraseBank train and select C strictly by PhraseBank validation Macro-F1."""
    grid = c_grid if c_grid is not None else [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]

    vectorizer = TfidfVectorizer(
        ngram_range=ngram_range,
        lowercase=True,
        sublinear_tf=True,
        min_df=2,
        strip_accents="unicode",
    )
    x_train = vectorizer.fit_transform(train_texts)
    x_val = vectorizer.transform(val_texts)

    best_clf: LogisticRegression | None = None
    best_c = float(grid[0])
    best_f1 = -1.0
    best_brier = float("inf")
    grid_rows: list[dict[str, float]] = []

    for c_val in grid:
        clf = LogisticRegression(
            C=float(c_val),
            max_iter=2000,
            random_state=seed,
        )
        clf.fit(x_train, y_train)
        val_probs = np.asarray(clf.predict_proba(x_val), dtype=float)
        val_pred = np.argmax(val_probs, axis=1)
        val_f1 = compute_macro_f1(y_val, val_pred)
        val_brier = compute_multiclass_brier(y_val, val_probs)
        grid_rows.append(
            {
                "C": float(c_val),
                "val_macro_f1": float(val_f1),
                "val_brier": float(val_brier),
            }
        )
        if (val_f1 > best_f1 + 1e-12) or (
            abs(val_f1 - best_f1) <= 1e-12 and val_brier < best_brier
        ):
            best_f1 = val_f1
            best_brier = val_brier
            best_c = float(c_val)
            best_clf = clf

    assert best_clf is not None
    return TfidfLRModel(
        vectorizer=vectorizer,
        clf=best_clf,
        best_c=best_c,
        val_macro_f1=float(best_f1),
        c_grid_results=grid_rows,
    )


def summarize_m0_model(model: TfidfLRModel) -> dict[str, Any]:
    """Return JSON-serializable summary of M0 hyperparameters and validation tuning."""
    return {
        "model_name": "M0_tfidf_lr",
        "best_c": model.best_c,
        "vocab_size": int(len(model.vectorizer.vocabulary_)),
        "val_macro_f1": model.val_macro_f1,
        "c_grid_results": model.c_grid_results,
    }
