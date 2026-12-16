"""Stage 5B: PhraseBank splits, leakage audit, M0/M1/M2 training + calibration, and dev 8-K scoring.

Strictly enforces pre-registered rules in configs/nlp.yaml:
- PhraseBank 75%-agree deduplicated (and near-duplicate grouped) BEFORE 70/15/15 stratified split.
- Domain 8-K hand-labelled set (n=180) is strictly evaluation-only (never used for training,
  hyperparameter search, threshold tuning, or temperature scaling).
- Scoring model for dev 8-Ks (and downstream RQ4/RQ5) is chosen strictly by highest PhraseBank
  validation Macro-F1, fixed regardless of domain-set results.
- M2 uses bert-base-uncased in a plain PyTorch loop (NO Hugging Face Trainer) + validation
  temperature scaling.
"""

from __future__ import annotations

import json
import os
from typing import Any

import mlflow
import numpy as np
import pandas as pd

from whenpairs.config import REPO_ROOT, enforce_dev_cutoff, load_yaml
from whenpairs.data.phrasebank import (
    build_phrasebank_splits,
    download_or_load_lm_dictionary,
    download_or_load_phrasebank_raw,
    validate_and_load_domain_set,
    write_nlp_manifest,
)
from whenpairs.eval.leakage import audit_nlp_leakage
from whenpairs.nlp.bert_ft import logits_to_proba, summarize_m2_model, train_bert_pytorch
from whenpairs.nlp.calibration import (
    evaluate_model_predictions,
    mcnemar_test_ipw_stratified,
    mcnemar_test_unweighted,
    save_reliability_plot,
)
from whenpairs.nlp.lm_dict import fit_loughran_mcdonald, summarize_m1_model
from whenpairs.nlp.score import score_edgar_corpus, select_best_model_on_validation
from whenpairs.nlp.tfidf import fit_tfidf_lr, summarize_m0_model

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def _extract_row_summary(
    dataset: str,
    weighting: str,
    model_key: str,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "weighting": weighting,
        "model": model_key,
        "n_samples": metrics["n_samples"],
        "accuracy": round(float(metrics["accuracy"]), 4),
        "macro_f1": round(float(metrics["macro_f1"]), 4),
        "f1_negative": round(float(metrics["f1_negative"]), 4),
        "f1_neutral": round(float(metrics["f1_neutral"]), 4),
        "f1_positive": round(float(metrics["f1_positive"]), 4),
        "brier": round(float(metrics["brier"]), 4),
        "ece": round(float(metrics["ece"]), 4),
        "nll": round(float(metrics["nll"]), 4),
    }


def main() -> None:
    nlp_cfg = load_yaml("nlp.yaml")
    u_cfg = load_yaml("universe.yaml")
    seed = int(nlp_cfg["seed"])
    dev_end = enforce_dev_cutoff(str(u_cfg["periods"]["development_end"])).isoformat()

    raw_nlp_dir = REPO_ROOT / "data" / "raw" / "nlp"
    proc_dir = REPO_ROOT / "data" / "processed"
    models_dir = REPO_ROOT / "data" / "models"
    figs_dir = REPO_ROOT / "docs" / "figures"
    docs_dir = REPO_ROOT / "docs"
    figs_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1) Validate hand-labelled domain 8-K set (eval-only!)
    dom_cfg = nlp_cfg["domain_set"]
    labelled_path = REPO_ROOT / str(dom_cfg["labelled_sheet_path"])
    blind_path = REPO_ROOT / str(dom_cfg["blind_sheet_path"])
    key_path = REPO_ROOT / str(dom_cfg["key_path"])
    domain_df = validate_and_load_domain_set(
        labelled_path=labelled_path,
        blind_path=blind_path,
        key_path=key_path,
        expected_rows=int(dom_cfg["target_sentences"]),
    )
    print(f"Validated domain 8-K set: {len(domain_df)} rows (eval-only).")

    # 2) Download/load PhraseBank (75%-agree) & Loughran-McDonald dictionary, build frozen splits
    pb_raw_df, pb_zip_path = download_or_load_phrasebank_raw(raw_dir=raw_nlp_dir)
    pos_words, neg_words, lm_csv_path = download_or_load_lm_dictionary(raw_dir=raw_nlp_dir)

    pb_cfg = nlp_cfg["phrasebank"]
    leak_cfg = nlp_cfg["leakage_audit"]
    pb_splits_df, pb_stats = build_phrasebank_splits(
        pb_raw_df,
        seed=seed,
        train_frac=float(pb_cfg["splits"]["train"]),
        val_frac=float(pb_cfg["splits"]["val"]),
        test_frac=float(pb_cfg["splits"]["test"]),
        deduplicate_before_split=bool(pb_cfg["deduplicate_before_split"]),
        group_near_duplicates=True,
        minhash_num_perm=int(leak_cfg["minhash_num_perm"]),
        near_duplicate_jaccard_threshold=float(leak_cfg["near_duplicate_jaccard_threshold"]),
    )
    pb_splits_path = proc_dir / "phrasebank_splits.parquet"
    pb_splits_df.to_parquet(pb_splits_path, index=False)
    print(f"PhraseBank frozen splits: {pb_stats}")

    # Freeze NLP manifest (raw zip, raw LM CSV, frozen PhraseBank splits, domain labels)
    nlp_manifest_path = write_nlp_manifest(
        tracked_files=[pb_zip_path, lm_csv_path, pb_splits_path, labelled_path, key_path],
        manifest_path=REPO_ROOT / "data" / "NLP_MANIFEST.sha256",
    )
    print(f"Wrote NLP manifest: {nlp_manifest_path}")

    # 3) Exact + MinHash LSH leakage audit
    leakage_report = audit_nlp_leakage(
        phrasebank_splits_df=pb_splits_df,
        domain_df=domain_df,
        num_perm=int(leak_cfg["minhash_num_perm"]),
        jaccard_threshold=float(leak_cfg["near_duplicate_jaccard_threshold"]),
    )
    (docs_dir / "module_5b_leakage_audit.json").write_text(
        json.dumps(leakage_report, indent=2), encoding="utf-8"
    )
    for pair_name, res in leakage_report.items():
        print(
            f"  Leakage audit [{pair_name}]: exact={res['exact_duplicate_pairs']}, "
            f"near(>=0.80)={res['near_duplicate_pairs_ge_threshold']}"
        )

    # Extract split arrays
    pb_train = pb_splits_df[pb_splits_df["split"] == "train"].reset_index(drop=True)
    pb_val = pb_splits_df[pb_splits_df["split"] == "val"].reset_index(drop=True)
    pb_test = pb_splits_df[pb_splits_df["split"] == "test"].reset_index(drop=True)

    train_texts = pb_train["sentence"].tolist()
    y_train = pb_train["label_id"].to_numpy(dtype=int)
    val_texts = pb_val["sentence"].tolist()
    y_val = pb_val["label_id"].to_numpy(dtype=int)
    test_texts = pb_test["sentence"].tolist()
    y_test = pb_test["label_id"].to_numpy(dtype=int)

    dom_texts = domain_df["sentence"].tolist()
    y_dom = domain_df["label_id"].to_numpy(dtype=int)
    w_dom = domain_df["ipw_weight"].to_numpy(dtype=float)
    strata_dom = domain_df["stratum"].to_numpy()
    n_pop_by_stratum = domain_df.groupby("stratum")["N_stratum"].first().astype(int).to_dict()

    ece_bins = int(nlp_cfg["calibration"]["ece_bins"])

    # 4) Train M0: TF-IDF + Logistic Regression
    print("\n--- Training M0 (TF-IDF + Logistic Regression) ---")
    m0_cfg = nlp_cfg["models"]["m0_tfidf_lr"]
    m0 = fit_tfidf_lr(
        train_texts=train_texts,
        y_train=y_train,
        val_texts=val_texts,
        y_val=y_val,
        ngram_range=(int(m0_cfg["ngram_range"][0]), int(m0_cfg["ngram_range"][1])),
        c_grid=[float(c) for c in m0_cfg["c_grid"]],
        seed=seed,
    )
    print(f"M0 selected C={m0.best_c} | PhraseBank val Macro-F1={m0.val_macro_f1:.4f}")

    # 5) Tune/calibrate M1: Loughran-McDonald lexicon (strictly on PhraseBank val)
    print("\n--- Fitting M1 (Loughran-McDonald Lexicon) ---")
    m1_cfg = nlp_cfg["models"]["m1_loughran_mcdonald"]
    m1 = fit_loughran_mcdonald(
        val_texts=val_texts,
        y_val=y_val,
        positive_words=pos_words,
        negative_words=neg_words,
        smoothing=float(m1_cfg["smoothing"]),
        seed=seed,
    )
    print(
        f"M1 tuned thresholds t_neg={m1.t_neg:.4f}, t_pos={m1.t_pos:.4f} | "
        f"PhraseBank val Macro-F1={m1.val_macro_f1:.4f}"
    )

    # 6) Fine-tune M2: bert-base-uncased in plain PyTorch loop + validation temperature scaling
    print("\n--- Fine-tuning M2 (bert-base-uncased, plain PyTorch loop + temperature scaling) ---")
    m2_cfg = nlp_cfg["models"]["m2_bert_pytorch"]
    m2_ckpt = models_dir / "m2_bert_best.pt"
    m2 = train_bert_pytorch(
        train_texts=train_texts,
        y_train=y_train,
        val_texts=val_texts,
        y_val=y_val,
        model_name=str(m2_cfg["model_name"]),
        max_length=int(m2_cfg["max_length"]),
        batch_size=int(m2_cfg["batch_size"]),
        learning_rate=float(m2_cfg["learning_rate"]),
        weight_decay=float(m2_cfg["weight_decay"]),
        epochs=int(m2_cfg["epochs"]),
        seed=seed,
        checkpoint_path=m2_ckpt,
    )
    print(
        f"M2 best_epoch={m2.best_epoch}, val_loss={m2.best_val_loss:.4f}, "
        f"val_macro_f1={m2.val_macro_f1:.4f}, T*={m2.temperature:.4f} "
        f"(val NLL {m2.val_nll_before_ts:.4f} -> {m2.val_nll_after_ts:.4f})"
    )

    # 7) Evaluate M0, M1, M2 (pre-TS & post-TS) on PhraseBank val, PhraseBank test, Domain 8-K
    preds_and_probs: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for split_name, texts_split in [
        ("phrasebank_val", val_texts),
        ("phrasebank_test", test_texts),
        ("domain_8k", dom_texts),
    ]:
        m0_p = m0.predict_proba(texts_split)
        m0_y = np.argmax(m0_p, axis=1)

        m1_p = m1.predict_proba(texts_split)
        m1_y = m1.predict(texts_split)

        m2_logits = m2.predict_logits(texts_split, batch_size=128)
        m2_y = np.argmax(m2_logits, axis=1)
        m2_p_raw = logits_to_proba(m2_logits, temperature=1.0)
        m2_p_cal = logits_to_proba(m2_logits, temperature=m2.temperature)

        preds_and_probs[split_name] = {
            "M0_tfidf_lr": (m0_y, m0_p),
            "M1_loughran_mcdonald": (m1_y, m1_p),
            "M2_bert_uncalibrated": (m2_y, m2_p_raw),
            "M2_bert_calibrated": (m2_y, m2_p_cal),
        }

    eval_results: dict[str, dict[str, dict[str, Any]]] = {
        "phrasebank_val": {},
        "phrasebank_test": {},
        "domain_8k_unweighted": {},
        "domain_8k_ipw": {},
    }

    pb_rows: list[dict[str, Any]] = []
    dom_rows: list[dict[str, Any]] = []

    for m_key in [
        "M0_tfidf_lr",
        "M1_loughran_mcdonald",
        "M2_bert_uncalibrated",
        "M2_bert_calibrated",
    ]:
        # PhraseBank val
        yp_v, pr_v = preds_and_probs["phrasebank_val"][m_key]
        eval_results["phrasebank_val"][m_key] = evaluate_model_predictions(
            y_val, pr_v, y_pred=yp_v, n_bins=ece_bins
        )
        # PhraseBank test
        yp_t, pr_t = preds_and_probs["phrasebank_test"][m_key]
        eval_results["phrasebank_test"][m_key] = evaluate_model_predictions(
            y_test, pr_t, y_pred=yp_t, n_bins=ece_bins
        )
        pb_rows.append(
            _extract_row_summary(
                "phrasebank_test", "unweighted", m_key, eval_results["phrasebank_test"][m_key]
            )
        )
        # Domain 8-K unweighted
        yp_d, pr_d = preds_and_probs["domain_8k"][m_key]
        eval_results["domain_8k_unweighted"][m_key] = evaluate_model_predictions(
            y_dom, pr_d, y_pred=yp_d, sample_weight=None, n_bins=ece_bins
        )
        dom_rows.append(
            _extract_row_summary(
                "domain_8k", "unweighted", m_key, eval_results["domain_8k_unweighted"][m_key]
            )
        )
        # Domain 8-K IPW-weighted
        eval_results["domain_8k_ipw"][m_key] = evaluate_model_predictions(
            y_dom, pr_d, y_pred=yp_d, sample_weight=w_dom, n_bins=ece_bins
        )
        dom_rows.append(
            _extract_row_summary(
                "domain_8k", "ipw_weighted", m_key, eval_results["domain_8k_ipw"][m_key]
            )
        )

    # 8) Pairwise McNemar comparisons (M2 vs M0, M2 vs M1, M0 vs M1)
    pairs_to_test = [
        ("M2_bert_calibrated", "M0_tfidf_lr"),
        ("M2_bert_calibrated", "M1_loughran_mcdonald"),
        ("M0_tfidf_lr", "M1_loughran_mcdonald"),
    ]
    mcnemar_rows: list[dict[str, Any]] = []
    mcnemar_detail: dict[str, dict[str, Any]] = {
        "phrasebank_test": {},
        "domain_8k_unweighted": {},
        "domain_8k_ipw": {},
    }

    for ma, mb in pairs_to_test:
        comp_id = f"{ma}_vs_{mb}"
        # PhraseBank test (exact unweighted McNemar)
        res_pb = mcnemar_test_unweighted(
            y_test,
            preds_and_probs["phrasebank_test"][ma][0],
            preds_and_probs["phrasebank_test"][mb][0],
        )
        mcnemar_detail["phrasebank_test"][comp_id] = res_pb
        mcnemar_rows.append(
            {
                "dataset": "phrasebank_test",
                "weighting": "unweighted",
                "model_a": ma,
                "model_b": mb,
                "acc_diff_a_minus_b": round(res_pb["acc_diff_a_minus_b"], 4),
                "b_a_right_b_wrong": res_pb["a_correct_b_wrong"],
                "c_a_wrong_b_right": res_pb["a_wrong_b_correct"],
                "stat": round(res_pb["chi2_cc"], 4),
                "p_value": res_pb["p_value"],
                "method": res_pb["method"],
            }
        )

        # Domain 8-K unweighted (exact McNemar)
        res_du = mcnemar_test_unweighted(
            y_dom,
            preds_and_probs["domain_8k"][ma][0],
            preds_and_probs["domain_8k"][mb][0],
        )
        mcnemar_detail["domain_8k_unweighted"][comp_id] = res_du
        mcnemar_rows.append(
            {
                "dataset": "domain_8k",
                "weighting": "unweighted",
                "model_a": ma,
                "model_b": mb,
                "acc_diff_a_minus_b": round(res_du["acc_diff_a_minus_b"], 4),
                "b_a_right_b_wrong": res_du["a_correct_b_wrong"],
                "c_a_wrong_b_right": res_du["a_wrong_b_correct"],
                "stat": round(res_du["chi2_cc"], 4),
                "p_value": res_du["p_value"],
                "method": res_du["method"],
            }
        )

        # Domain 8-K IPW-weighted (stratified-SRS Horvitz-Thompson paired z-test)
        res_dw = mcnemar_test_ipw_stratified(
            y_dom,
            preds_and_probs["domain_8k"][ma][0],
            preds_and_probs["domain_8k"][mb][0],
            sample_weight=w_dom,
            strata=strata_dom,
            n_pop_by_stratum=n_pop_by_stratum,
        )
        mcnemar_detail["domain_8k_ipw"][comp_id] = res_dw
        mcnemar_rows.append(
            {
                "dataset": "domain_8k",
                "weighting": "ipw_weighted",
                "model_a": ma,
                "model_b": mb,
                "acc_diff_a_minus_b": round(res_dw["acc_diff_a_minus_b_ipw"], 4),
                "b_a_right_b_wrong": round(res_dw["a_correct_b_wrong_weighted"], 1),
                "c_a_wrong_b_right": round(res_dw["a_wrong_b_correct_weighted"], 1),
                "stat": round(res_dw["z_stat"], 4),
                "p_value": res_dw["p_value"],
                "method": res_dw["method"],
            }
        )

    # 9) Save reliability diagrams (before vs after temperature scaling)
    rel_pb_path = save_reliability_plot(
        bins_before=eval_results["phrasebank_test"]["M2_bert_uncalibrated"]["ece_bins"],
        bins_after=eval_results["phrasebank_test"]["M2_bert_calibrated"]["ece_bins"],
        ece_before=eval_results["phrasebank_test"]["M2_bert_uncalibrated"]["ece"],
        ece_after=eval_results["phrasebank_test"]["M2_bert_calibrated"]["ece"],
        brier_before=eval_results["phrasebank_test"]["M2_bert_uncalibrated"]["brier"],
        brier_after=eval_results["phrasebank_test"]["M2_bert_calibrated"]["brier"],
        temperature=m2.temperature,
        dataset_label="Financial PhraseBank Test (75%-agree)",
        out_path=figs_dir / "m2_reliability_phrasebank_test.png",
    )
    rel_dom_u_path = save_reliability_plot(
        bins_before=eval_results["domain_8k_unweighted"]["M2_bert_uncalibrated"]["ece_bins"],
        bins_after=eval_results["domain_8k_unweighted"]["M2_bert_calibrated"]["ece_bins"],
        ece_before=eval_results["domain_8k_unweighted"]["M2_bert_uncalibrated"]["ece"],
        ece_after=eval_results["domain_8k_unweighted"]["M2_bert_calibrated"]["ece"],
        brier_before=eval_results["domain_8k_unweighted"]["M2_bert_uncalibrated"]["brier"],
        brier_after=eval_results["domain_8k_unweighted"]["M2_bert_calibrated"]["brier"],
        temperature=m2.temperature,
        dataset_label="Domain SEC 8-K Hand-Labelled Set (n=180, Unweighted)",
        out_path=figs_dir / "m2_reliability_domain_8k_unweighted.png",
    )
    rel_dom_w_path = save_reliability_plot(
        bins_before=eval_results["domain_8k_ipw"]["M2_bert_uncalibrated"]["ece_bins"],
        bins_after=eval_results["domain_8k_ipw"]["M2_bert_calibrated"]["ece_bins"],
        ece_before=eval_results["domain_8k_ipw"]["M2_bert_uncalibrated"]["ece"],
        ece_after=eval_results["domain_8k_ipw"]["M2_bert_calibrated"]["ece"],
        brier_before=eval_results["domain_8k_ipw"]["M2_bert_uncalibrated"]["brier"],
        brier_after=eval_results["domain_8k_ipw"]["M2_bert_calibrated"]["brier"],
        temperature=m2.temperature,
        dataset_label="Domain SEC 8-K Hand-Labelled Set (n=180, IPW-Weighted)",
        out_path=figs_dir / "m2_reliability_domain_8k_ipw.png",
    )

    # 10) Pre-registered model selection strictly by PhraseBank val Macro-F1
    candidate_val_metrics = {
        "M0_tfidf_lr": eval_results["phrasebank_val"]["M0_tfidf_lr"],
        "M1_loughran_mcdonald": eval_results["phrasebank_val"]["M1_loughran_mcdonald"],
        "M2_bert_calibrated": eval_results["phrasebank_val"]["M2_bert_calibrated"],
    }
    selected_model_key = select_best_model_on_validation(candidate_val_metrics)
    model_registry: dict[str, Any] = {
        "M0_tfidf_lr": m0,
        "M1_loughran_mcdonald": m1,
        "M2_bert_calibrated": m2,
    }
    selected_model = model_registry[selected_model_key]
    print(
        f"\n>>> PRE-REGISTERED MODEL SELECTION (PhraseBank val Macro-F1): {selected_model_key} "
        f"(val_macro_f1={candidate_val_metrics[selected_model_key]['macro_f1']:.4f})"
    )

    # 11) Score all dev 8-K sentences & events (<= 2021-12-31) using the validation-selected model
    print("\n--- Scoring Dev 8-K Corpus (<= 2021-12-31) ---")
    events_df = pd.read_parquet(proc_dir / "edgar_8k_dev.parquet")
    sentences_df = pd.read_parquet(proc_dir / "edgar_sentences_dev.parquet")
    assert str(events_df["filing_date"].max()) <= dev_end
    assert str(events_df["usable_open_date"].max()) <= dev_end

    events_scored_df, sent_scored_df = score_edgar_corpus(
        events_df=events_df,
        sentences_df=sentences_df,
        model=selected_model,
        model_id=selected_model_key,
        batch_size=256,
    )
    events_scored_path = proc_dir / "edgar_scored_dev.parquet"
    sent_scored_path = proc_dir / "edgar_sentence_scores_dev.parquet"
    events_scored_df.to_parquet(events_scored_path, index=False)
    sent_scored_df.to_parquet(sent_scored_path, index=False)

    # Save domain-set per-sentence predictions for Streamlit NLP tab inspection
    dom_pred_df = domain_df[["sentence_id", "stratum", "ipw_weight", "label", "sentence"]].copy()
    for m_key in ["M0_tfidf_lr", "M1_loughran_mcdonald", "M2_bert_calibrated"]:
        yp, pr = preds_and_probs["domain_8k"][m_key]
        dom_pred_df[f"{m_key}_pred"] = [["negative", "neutral", "positive"][int(i)] for i in yp]
        dom_pred_df[f"{m_key}_score"] = pr[:, 2] - pr[:, 0]
        dom_pred_df[f"{m_key}_conf"] = np.max(pr, axis=1)
    dom_pred_df.to_csv(docs_dir / "module_5b_domain_predictions.csv", index=False)

    # 12) Save CSV tables & comprehensive JSON summary
    pb_table = pd.DataFrame(pb_rows)
    dom_table = pd.DataFrame(dom_rows)
    mcnemar_table = pd.DataFrame(mcnemar_rows)
    pb_table.to_csv(docs_dir / "module_5b_phrasebank_results.csv", index=False)
    dom_table.to_csv(docs_dir / "module_5b_domain_results.csv", index=False)
    mcnemar_table.to_csv(docs_dir / "module_5b_mcnemar_results.csv", index=False)

    has_elig = events_scored_df["has_eligible_sentences"]
    valid_scores = events_scored_df.loc[has_elig, "filing_score"]
    scoring_summary = {
        "selected_model": selected_model_key,
        "dev_cutoff": dev_end,
        "total_events": int(len(events_scored_df)),
        "events_with_eligible_sentences": int(has_elig.sum()),
        "events_without_eligible_sentences": int((~has_elig).sum()),
        "total_sentences_scored": int(len(sent_scored_df)),
        "unique_sentences_scored": int(sent_scored_df["sentence_sha256"].nunique()),
        "filing_score_mean": float(valid_scores.mean()),
        "filing_score_std": float(valid_scores.std()),
        "filing_score_quantiles": {
            q_lbl: float(valid_scores.quantile(q_val))
            for q_lbl, q_val in [
                ("p01", 0.01),
                ("p05", 0.05),
                ("p10", 0.10),
                ("p25", 0.25),
                ("p50", 0.50),
                ("p75", 0.75),
                ("p90", 0.90),
                ("p95", 0.95),
                ("p99", 0.99),
            ]
        },
        "events_below_neg_0_1": int((valid_scores < -0.1).sum()),
        "events_above_pos_0_1": int((valid_scores > 0.1).sum()),
        "events_neutral_band": int(((valid_scores >= -0.1) & (valid_scores <= 0.1)).sum()),
    }

    full_summary = {
        "seed": seed,
        "phrasebank_split_stats": pb_stats,
        "leakage_audit_counts": {
            k: {
                "exact": v["exact_duplicate_pairs"],
                "near_ge_0_80": v["near_duplicate_pairs_ge_threshold"],
            }
            for k, v in leakage_report.items()
        },
        "models_meta": {
            "M0_tfidf_lr": summarize_m0_model(m0),
            "M1_loughran_mcdonald": summarize_m1_model(m1),
            "M2_bert_pytorch": summarize_m2_model(m2),
        },
        "pre_registered_selection": {
            "rule": "best_phrasebank_validation_macro_f1",
            "fixed_regardless_of_domain_set": True,
            "val_macro_f1_by_model": {
                k: round(float(v["macro_f1"]), 4) for k, v in candidate_val_metrics.items()
            },
            "selected_model": selected_model_key,
        },
        "evaluation": eval_results,
        "mcnemar": mcnemar_detail,
        "figures": {
            "phrasebank_test": str(rel_pb_path.relative_to(REPO_ROOT)),
            "domain_8k_unweighted": str(rel_dom_u_path.relative_to(REPO_ROOT)),
            "domain_8k_ipw": str(rel_dom_w_path.relative_to(REPO_ROOT)),
        },
        "dev_8k_scoring_summary": scoring_summary,
        "manifests": {
            "nlp_manifest": str(nlp_manifest_path.relative_to(REPO_ROOT)),
        },
    }
    (docs_dir / "module_5b_nlp_summary.json").write_text(
        json.dumps(full_summary, indent=2), encoding="utf-8"
    )

    # 13) Log Stage 5B models & metrics to MLflow SQLite backend (not strategy selection trials)
    mlflow.set_tracking_uri(f"sqlite:///{REPO_ROOT / 'mlruns' / 'mlflow.db'}")
    mlflow.set_experiment("when_pairs_break_nlp_stage5b")
    for m_key in ["M0_tfidf_lr", "M1_loughran_mcdonald", "M2_bert_calibrated"]:
        with mlflow.start_run(run_name=m_key):
            mlflow.set_tag("stage", "5B_nlp")
            mlflow.set_tag("is_strategy_selection_trial", "false")
            mlflow.set_tag("selected_for_8k_scoring", str(m_key == selected_model_key).lower())
            mlflow.log_param("model_key", m_key)
            mlflow.log_param("seed", seed)
            if m_key == "M0_tfidf_lr":
                mlflow.log_param("best_c", m0.best_c)
            elif m_key == "M1_loughran_mcdonald":
                mlflow.log_param("t_neg", m1.t_neg)
                mlflow.log_param("t_pos", m1.t_pos)
            else:
                mlflow.log_param("hf_backbone", m2.model_name)
                mlflow.log_param("best_epoch", m2.best_epoch)
                mlflow.log_param("temperature_T", round(m2.temperature, 6))
                mlflow.log_param("device", m2.device.type)
            for ds_key in [
                "phrasebank_val",
                "phrasebank_test",
                "domain_8k_unweighted",
                "domain_8k_ipw",
            ]:
                res_m = eval_results[ds_key][m_key]
                mlflow.log_metric(f"{ds_key}_macro_f1", float(res_m["macro_f1"]))
                mlflow.log_metric(f"{ds_key}_brier", float(res_m["brier"]))
                mlflow.log_metric(f"{ds_key}_ece", float(res_m["ece"]))
                mlflow.log_metric(f"{ds_key}_accuracy", float(res_m["accuracy"]))

    print("\n=== PHRASEBANK TEST RESULTS ===")
    print(pb_table.to_string(index=False))
    print("\n=== DOMAIN 8-K RESULTS (UNWEIGHTED & IPW) ===")
    print(dom_table.to_string(index=False))
    print("\n=== MCNEMAR PAIRWISE COMPARISONS ===")
    print(mcnemar_table.to_string(index=False))
    print("\n=== DEV 8-K SCORING SUMMARY ===")
    print(json.dumps(scoring_summary, indent=2))


if __name__ == "__main__":
    main()
