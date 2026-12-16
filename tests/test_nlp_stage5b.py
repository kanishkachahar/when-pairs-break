"""Unit tests for Stage 5B NLP: validation, leakage audit, M0/M1, temperature scaling, metrics."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from whenpairs.config import REPO_ROOT
from whenpairs.data.phrasebank import (
    build_phrasebank_splits,
    validate_and_load_domain_set,
)
from whenpairs.eval.leakage import audit_nlp_leakage, find_cross_set_duplicates
from whenpairs.nlp.bert_ft import fit_temperature_scaling, logits_to_proba
from whenpairs.nlp.calibration import (
    compute_equal_mass_ece,
    compute_macro_f1,
    compute_multiclass_brier,
    mcnemar_test_ipw_stratified,
    mcnemar_test_unweighted,
)
from whenpairs.nlp.lm_dict import fit_loughran_mcdonald
from whenpairs.nlp.score import score_edgar_corpus, select_best_model_on_validation
from whenpairs.nlp.tfidf import fit_tfidf_lr


def test_committed_labelled_domain_csv_matches_blind_sheet_and_manifest() -> None:
    """Validate real 180-row domain_8k_labelled.csv against blind sheet, key, and manifest."""
    labelled_path = REPO_ROOT / "docs" / "domain_labels" / "domain_8k_labelled.csv"
    blind_path = REPO_ROOT / "docs" / "domain_labels" / "domain_8k_to_label.csv"
    key_path = REPO_ROOT / "docs" / "domain_labels" / "domain_8k_key.csv"
    manifest_path = REPO_ROOT / "data" / "EDGAR_MANIFEST.sha256"

    df = validate_and_load_domain_set(labelled_path, blind_path, key_path, expected_rows=180)
    assert len(df) == 180
    assert set(df["label"].unique()).issubset({"negative", "neutral", "positive"})
    assert df["ipw_weight"].gt(0).all()
    assert "docs/domain_labels/domain_8k_labelled.csv" in manifest_path.read_text(encoding="utf-8")


def test_phrasebank_dedup_and_zero_cross_split_near_duplicate_leakage() -> None:
    """Exact duplicates are dropped and near-duplicates are grouped into one split."""
    topics = [
        "turbines",
        "deposits",
        "beverages",
        "pipelines",
        "mortgages",
        "snacks",
        "transformers",
        "cards",
        "cereals",
        "substations",
        "loans",
        "confectionery",
        "transmission",
        "treasury",
        "retail",
        "hydro",
        "commercial",
        "packaging",
        "solar",
        "wholesale",
    ]
    cities = [
        "Boston",
        "Chicago",
        "Denver",
        "Austin",
        "Seattle",
        "Miami",
        "Dallas",
        "Atlanta",
        "Phoenix",
        "Detroit",
        "Newark",
        "Tampa",
        "Omaha",
        "Raleigh",
        "Portland",
        "Cleveland",
        "Memphis",
        "Toledo",
        "Tulsa",
        "Boise",
    ]
    rows = []
    # Create 60 genuinely distinct sentences across 3 balanced classes plus 1 exact + 1 near dup
    for i in range(20):
        rows.append(
            {
                "sentence": (
                    f"{cities[i]} Alpha Corp reported strong {topics[i]} revenue growth "
                    f"of {i + 5} percent during fiscal quarter {i}."
                ),
                "label": "positive",
                "label_id": 2,
            }
        )
        rows.append(
            {
                "sentence": (
                    f"{cities[i]} Beta Holdings disclosed severe {topics[i]} impairment charges "
                    f"of {i + 10} million in division {i}."
                ),
                "label": "negative",
                "label_id": 0,
            }
        )
        rows.append(
            {
                "sentence": (
                    f"{cities[i]} Gamma Group scheduled its {topics[i]} governance meeting "
                    f"for investors on calendar day {i + 1}."
                ),
                "label": "neutral",
                "label_id": 1,
            }
        )
    # Exact duplicate of row 0
    rows.append(dict(rows[0]))
    # Near duplicate of row 0 (only 1 word appended -> high 3-shingle Jaccard >= 0.80)
    rows.append(
        {
            "sentence": (
                "Boston Alpha Corp reported strong turbines revenue growth "
                "of 5 percent during fiscal quarter 0 today."
            ),
            "label": "positive",
            "label_id": 2,
        }
    )

    splits_df, stats = build_phrasebank_splits(
        pd.DataFrame(rows),
        seed=42,
        deduplicate_before_split=True,
        group_near_duplicates=True,
    )
    assert stats["n_exact_dups_dropped"] == 1
    assert stats["n_near_dup_clusters_grouped"] >= 1

    domain_dummy = pd.DataFrame(
        [
            {
                "sentence_id": "S001",
                "sentence": "Unrelated regulatory filing on utility depreciation.",
            },
            {
                "sentence_id": "S002",
                "sentence": "Another distinct banking compliance disclosure notice.",
            },
        ]
    )
    audit = audit_nlp_leakage(splits_df, domain_dummy, num_perm=128, jaccard_threshold=0.80)
    assert audit["phrasebank_train_vs_val"]["exact_duplicate_pairs"] == 0
    assert audit["phrasebank_train_vs_test"]["exact_duplicate_pairs"] == 0
    assert audit["phrasebank_val_vs_test"]["exact_duplicate_pairs"] == 0
    assert audit["phrasebank_train_vs_val"]["near_duplicate_pairs_ge_threshold"] == 0
    assert audit["phrasebank_train_vs_test"]["near_duplicate_pairs_ge_threshold"] == 0
    assert audit["phrasebank_val_vs_test"]["near_duplicate_pairs_ge_threshold"] == 0
    assert audit["phrasebank_all_vs_domain_8k"]["near_duplicate_pairs_ge_threshold"] == 0

    # Verify detector DOES catch a planted near-duplicate across two sets
    planted = find_cross_set_duplicates(
        ["The closing of such transaction took place today in Helsinki."],
        ["A1"],
        ["Closing of such transaction took place today in Helsinki."],
        ["B1"],
        num_perm=128,
        jaccard_threshold=0.80,
    )
    assert planted["near_duplicate_pairs_ge_threshold"] == 1


def test_temperature_scaling_preserves_argmax_and_reduces_overconfident_nll() -> None:
    """Temperature scaling must preserve argmax 100% and strictly improve overconfident NLL/ECE."""
    rng = np.random.default_rng(7)
    n = 300
    y = rng.integers(0, 3, size=n)
    # Build strongly overconfident logits (80% accurate, scaled by 6.0)
    logits = rng.normal(0.0, 1.0, size=(n, 3))
    correct_mask = rng.random(n) < 0.80
    for i in range(n):
        if correct_mask[i]:
            logits[i, y[i]] += 4.5
        else:
            wrong_cls = (int(y[i]) + 1) % 3
            logits[i, wrong_cls] += 4.5
    logits *= 3.0  # artificially overconfident

    temp, nll_before, nll_after = fit_temperature_scaling(logits, y)
    assert temp > 1.0
    assert nll_after < nll_before

    p_before = logits_to_proba(logits, temperature=1.0)
    p_after = logits_to_proba(logits, temperature=temp)
    assert np.array_equal(np.argmax(p_before, axis=1), np.argmax(p_after, axis=1))

    ece_before, _ = compute_equal_mass_ece(y, p_before, n_bins=10)
    ece_after, _ = compute_equal_mass_ece(y, p_after, n_bins=10)
    assert ece_after < ece_before


def test_calibration_ipw_metrics_and_mcnemar_math() -> None:
    """Verify exact Brier, equal-mass ECE, IPW Macro-F1, and unweighted/IPW McNemar formulas."""
    y = np.array([0, 0, 1, 1, 2, 2])
    pred_a = np.array([0, 0, 1, 1, 2, 1])  # 5/6 right
    pred_b = np.array([0, 1, 1, 0, 2, 1])  # 3/6 right
    probs_a = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.7, 0.2, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.7, 0.2],
            [0.1, 0.1, 0.8],
            [0.1, 0.6, 0.3],
        ]
    )
    weights = np.array([10.0, 10.0, 50.0, 50.0, 20.0, 20.0])

    # Manual multi-class Brier check on unweighted sample 0: (0.8-1)^2 + 0.1^2 + 0.1^2 = 0.06
    brier_s0 = compute_multiclass_brier(y[:1], probs_a[:1])
    assert math.isclose(brier_s0, 0.06, abs_tol=1e-12)

    ece_u, bins_u = compute_equal_mass_ece(y, probs_a, n_bins=3)
    assert 0.0 <= ece_u <= 1.0
    assert math.isclose(float(bins_u["weight_share"].sum()), 1.0, abs_tol=1e-12)

    ece_w, bins_w = compute_equal_mass_ece(y, probs_a, n_bins=3, sample_weight=weights)
    assert 0.0 <= ece_w <= 1.0
    assert math.isclose(float(bins_w["weight_share"].sum()), 1.0, abs_tol=1e-12)

    # Permutation invariance with massive probability ties (lexicon-style zero-hit rows)
    rng_perm = np.random.default_rng(123)
    y_tied = np.array([0] * 40 + [1] * 120 + [2] * 40, dtype=int)
    p_tied = np.tile(np.array([[0.15, 0.65, 0.20]]), (200, 1))
    p_tied[:20] = np.array([0.70, 0.20, 0.10])
    p_tied[-20:] = np.array([0.10, 0.20, 0.70])
    w_tied = np.where(y_tied == 1, 50.0, 10.0)
    ece_orig, _ = compute_equal_mass_ece(y_tied, p_tied, n_bins=10)
    ece_orig_w, _ = compute_equal_mass_ece(y_tied, p_tied, n_bins=10, sample_weight=w_tied)
    for _ in range(5):
        perm = rng_perm.permutation(len(y_tied))
        ece_p, _ = compute_equal_mass_ece(y_tied[perm], p_tied[perm], n_bins=10)
        ece_pw, _ = compute_equal_mass_ece(
            y_tied[perm], p_tied[perm], n_bins=10, sample_weight=w_tied[perm]
        )
        assert math.isclose(ece_p, ece_orig, abs_tol=1e-12)
        assert math.isclose(ece_pw, ece_orig_w, abs_tol=1e-12)

    # IPW Macro-F1: cls0 TP=20,FP=0,FN=0 -> 1.0; cls1 TP=100,FP=20,FN=0 -> 200/220;
    # cls2 TP=20,FP=0,FN=20 -> 40/60
    expected_ipw_f1 = (1.0 + (200.0 / 220.0) + (40.0 / 60.0)) / 3.0
    assert math.isclose(
        compute_macro_f1(y, pred_a, sample_weight=weights), expected_ipw_f1, abs_tol=1e-12
    )

    mc_u = mcnemar_test_unweighted(y, pred_a, pred_b)
    assert mc_u["a_correct_b_wrong"] == 2
    assert mc_u["a_wrong_b_correct"] == 0
    assert math.isclose(mc_u["p_value"], 0.5, abs_tol=1e-12)  # exact binomial 2*(0.5^2)

    mc_w = mcnemar_test_ipw_stratified(
        y,
        pred_a,
        pred_b,
        sample_weight=weights,
        strata=np.array(["s0", "s0", "s1", "s1", "s2", "s2"]),
        n_pop_by_stratum={"s0": 20, "s1": 100, "s2": 40},
    )
    assert math.isclose(mc_w["acc_diff_a_minus_b_ipw"], 60.0 / 160.0, abs_tol=1e-12)
    assert mc_w["se_ipw"] > 0.0
    assert 0.0 <= mc_w["p_value"] <= 1.0


def test_m0_m1_selector_corpus_scoring_and_no_hf_trainer() -> None:
    """Verify M0, M1, val model selector, 8-K scoring aggregation, and plain PyTorch guard."""
    train_texts = [
        "Revenue increased strongly and profit beat expectations.",
        "Operating income rose sharply on higher sales growth.",
        "Strong earnings growth boosted margins and cash flow.",
        "Severe impairment loss and steep revenue decline hurt earnings.",
        "Bankruptcy default and falling profit caused major losses.",
        "Weak sales decline and litigation charges reduced income.",
        "The company filed a routine form with the commission.",
        "Annual shareholder meeting will be held next month.",
        "Board approved standard corporate governance bylaw updates.",
    ] * 4
    y_train = np.array([2, 2, 2, 0, 0, 0, 1, 1, 1] * 4)

    val_texts = [
        "Earnings increased and strong profit growth exceeded guidance.",
        "Revenue declined sharply due to impairment loss.",
        "The board announced the date of the annual meeting.",
    ] * 3
    y_val = np.array([2, 0, 1] * 3)

    m0 = fit_tfidf_lr(train_texts, y_train, val_texts, y_val, c_grid=[0.5, 1.0], seed=42)
    p0 = m0.predict_proba(val_texts)
    assert p0.shape == (len(val_texts), 3)
    assert np.allclose(p0.sum(axis=1), 1.0)

    m1 = fit_loughran_mcdonald(
        val_texts,
        y_val,
        positive_words=frozenset({"increased", "strong", "profit", "growth", "exceeded"}),
        negative_words=frozenset({"declined", "impairment", "loss"}),
        smoothing=1.0,
        seed=42,
    )
    p1 = m1.predict_proba(val_texts)
    assert p1.shape == (len(val_texts), 3)
    assert np.allclose(p1.sum(axis=1), 1.0)

    best = select_best_model_on_validation(
        {
            "M0_tfidf_lr": {"macro_f1": 0.72, "brier": 0.35},
            "M1_loughran_mcdonald": {"macro_f1": 0.55, "brier": 0.50},
            "M2_bert_calibrated": {"macro_f1": 0.88, "brier": 0.21},
        }
    )
    assert best == "M2_bert_calibrated"

    # Corpus scoring aggregation check
    events_df = pd.DataFrame(
        [
            {
                "event_id": "EV00001",
                "cik": "0000004904",
                "ticker": "AEP",
                "sector": "Utilities",
                "filing_date": "2020-05-01",
                "usable_open_date": "2020-05-01",
                "acceptance_et": "2020-05-01T08:00:00-04:00",
                "accession_numbers": "0000004904-20-000010",
                "eligible_items": "2.06",
                "has_ex99_1": False,
                "n_filings_merged": 1,
            }
        ]
    )
    sents_df = pd.DataFrame(
        [
            {
                "event_id": "EV00001",
                "cik": "0000004904",
                "ticker": "AEP",
                "sector": "Utilities",
                "filing_date": "2020-05-01",
                "usable_open_date": "2020-05-01",
                "eligible_items": "2.06",
                "stratum": "distress_restructure_nonreliance",
                "source_part": "body",
                "sentence_idx": 0,
                "sentence_sha256": "h1",
                "sentence": "Earnings increased and strong profit growth exceeded guidance.",
            },
            {
                "event_id": "EV00001",
                "cik": "0000004904",
                "ticker": "AEP",
                "sector": "Utilities",
                "filing_date": "2020-05-01",
                "usable_open_date": "2020-05-01",
                "eligible_items": "2.06",
                "stratum": "distress_restructure_nonreliance",
                "source_part": "body",
                "sentence_idx": 1,
                "sentence_sha256": "h2",
                "sentence": "Revenue declined sharply due to impairment loss.",
            },
        ]
    )
    ev_sc, st_sc = score_edgar_corpus(events_df, sents_df, model=m0, model_id="M0_tfidf_lr")
    assert len(ev_sc) == 1
    assert len(st_sc) == 2
    assert math.isclose(
        float(ev_sc["filing_score"].iloc[0]), float(st_sc["sent_score"].mean()), abs_tol=1e-12
    )
    assert (
        ev_sc["most_negative_sentence"].iloc[0]
        == "Revenue declined sharply due to impairment loss."
    )
    assert "sec.gov/Archives/edgar/data/4904/" in str(ev_sc["edgar_url"].iloc[0])

    # Guard: M2 must be a plain PyTorch loop, never Hugging Face Trainer
    bert_src = (Path(REPO_ROOT) / "src" / "whenpairs" / "nlp" / "bert_ft.py").read_text(
        encoding="utf-8"
    )
    assert "Trainer(" not in bert_src
    assert "TrainingArguments" not in bert_src
