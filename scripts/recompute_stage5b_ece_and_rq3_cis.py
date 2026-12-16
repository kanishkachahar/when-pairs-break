"""Recompute Stage 5B tie-safe ECEs and B=10,000 RQ3 bootstrap CIs from saved M2 checkpoint."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from whenpairs.config import REPO_ROOT, load_yaml
from whenpairs.data.phrasebank import download_or_load_lm_dictionary, validate_and_load_domain_set
from whenpairs.nlp.bert_ft import BertSentimentModel, logits_to_proba, resolve_torch_device
from whenpairs.nlp.calibration import (
    bootstrap_rq3_metric_differences,
    evaluate_model_predictions,
    save_reliability_plot,
)
from whenpairs.nlp.lm_dict import fit_loughran_mcdonald
from whenpairs.nlp.tfidf import fit_tfidf_lr

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def _row_summary(dataset: str, weighting: str, m_key: str, m: dict[str, Any]) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "weighting": weighting,
        "model": m_key,
        "n_samples": m["n_samples"],
        "accuracy": round(float(m["accuracy"]), 4),
        "macro_f1": round(float(m["macro_f1"]), 4),
        "f1_negative": round(float(m["f1_negative"]), 4),
        "f1_neutral": round(float(m["f1_neutral"]), 4),
        "f1_positive": round(float(m["f1_positive"]), 4),
        "brier": round(float(m["brier"]), 4),
        "ece": round(float(m["ece"]), 4),
        "nll": round(float(m["nll"]), 4),
    }


def main() -> None:
    nlp_cfg = load_yaml("nlp.yaml")
    seed = int(nlp_cfg["seed"])
    ece_bins = int(nlp_cfg["calibration"]["ece_bins"])
    docs_dir = REPO_ROOT / "docs"
    figs_dir = docs_dir / "figures"

    pb_df = pd.read_parquet(REPO_ROOT / "data" / "processed" / "phrasebank_splits.parquet")
    tr = pb_df[pb_df["split"] == "train"].reset_index(drop=True)
    va = pb_df[pb_df["split"] == "val"].reset_index(drop=True)
    te = pb_df[pb_df["split"] == "test"].reset_index(drop=True)

    dom_df = validate_and_load_domain_set(
        labelled_path=REPO_ROOT / "docs" / "domain_labels" / "domain_8k_labelled.csv",
        blind_path=REPO_ROOT / "docs" / "domain_labels" / "domain_8k_to_label.csv",
        key_path=REPO_ROOT / "docs" / "domain_labels" / "domain_8k_key.csv",
    )

    pos_w, neg_w, _ = download_or_load_lm_dictionary()
    m0 = fit_tfidf_lr(
        tr["sentence"].tolist(),
        tr["label_id"].to_numpy(dtype=int),
        va["sentence"].tolist(),
        va["label_id"].to_numpy(dtype=int),
        ngram_range=(1, 2),
        c_grid=[float(c) for c in nlp_cfg["models"]["m0_tfidf_lr"]["c_grid"]],
        seed=seed,
    )
    m1 = fit_loughran_mcdonald(
        va["sentence"].tolist(),
        va["label_id"].to_numpy(dtype=int),
        positive_words=pos_w,
        negative_words=neg_w,
        smoothing=float(nlp_cfg["models"]["m1_loughran_mcdonald"]["smoothing"]),
        seed=seed,
    )

    ckpt = torch.load(
        REPO_ROOT / "data" / "models" / "m2_bert_best.pt",
        map_location="cpu",
        weights_only=True,
    )
    device = resolve_torch_device()
    tok = AutoTokenizer.from_pretrained(ckpt["model_name"])
    mdl = AutoModelForSequenceClassification.from_pretrained(ckpt["model_name"], num_labels=3)
    mdl.load_state_dict(ckpt["state_dict"])
    mdl.to(device)
    mdl.eval()
    m2 = BertSentimentModel(
        model=mdl,
        tokenizer=tok,
        device=device,
        model_name=str(ckpt["model_name"]),
        max_length=int(ckpt["max_length"]),
        temperature=float(ckpt["temperature"]),
        best_epoch=int(ckpt["best_epoch"]),
        best_val_loss=float(ckpt["best_val_loss"]),
        val_macro_f1=float(ckpt["val_macro_f1"]),
        val_nll_before_ts=0.0,
        val_nll_after_ts=0.0,
        epoch_history=[],
        train_seconds=0.0,
        seed=seed,
    )

    val_texts, y_val = va["sentence"].tolist(), va["label_id"].to_numpy(dtype=int)
    test_texts, y_test = te["sentence"].tolist(), te["label_id"].to_numpy(dtype=int)
    dom_texts = dom_df["sentence"].tolist()
    y_dom = dom_df["label_id"].to_numpy(dtype=int)
    w_dom = dom_df["ipw_weight"].to_numpy(dtype=float)
    strata_dom = dom_df["stratum"].to_numpy()

    preds_probs: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for split_name, texts in [
        ("phrasebank_val", val_texts),
        ("phrasebank_test", test_texts),
        ("domain_8k", dom_texts),
    ]:
        p0 = m0.predict_proba(texts)
        y0 = np.argmax(p0, axis=1)
        p1 = m1.predict_proba(texts)
        y1 = m1.predict(texts)
        l2 = m2.predict_logits(texts, batch_size=128)
        y2 = np.argmax(l2, axis=1)
        p2_raw = logits_to_proba(l2, temperature=1.0)
        p2_cal = logits_to_proba(l2, temperature=m2.temperature)
        preds_probs[split_name] = {
            "M0_tfidf_lr": (y0, p0),
            "M1_loughran_mcdonald": (y1, p1),
            "M2_bert_uncalibrated": (y2, p2_raw),
            "M2_bert_calibrated": (y2, p2_cal),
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
        yv, pv = preds_probs["phrasebank_val"][m_key]
        eval_results["phrasebank_val"][m_key] = evaluate_model_predictions(
            y_val, pv, y_pred=yv, n_bins=ece_bins
        )
        yt, pt = preds_probs["phrasebank_test"][m_key]
        eval_results["phrasebank_test"][m_key] = evaluate_model_predictions(
            y_test, pt, y_pred=yt, n_bins=ece_bins
        )
        pb_rows.append(
            _row_summary(
                "phrasebank_test", "unweighted", m_key, eval_results["phrasebank_test"][m_key]
            )
        )
        yd, pd_ = preds_probs["domain_8k"][m_key]
        eval_results["domain_8k_unweighted"][m_key] = evaluate_model_predictions(
            y_dom, pd_, y_pred=yd, sample_weight=None, n_bins=ece_bins
        )
        dom_rows.append(
            _row_summary(
                "domain_8k", "unweighted", m_key, eval_results["domain_8k_unweighted"][m_key]
            )
        )
        eval_results["domain_8k_ipw"][m_key] = evaluate_model_predictions(
            y_dom, pd_, y_pred=yd, sample_weight=w_dom, n_bins=ece_bins
        )
        dom_rows.append(
            _row_summary("domain_8k", "ipw_weighted", m_key, eval_results["domain_8k_ipw"][m_key])
        )

    # Regenerate reliability plots with tie-safe bins
    save_reliability_plot(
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
    save_reliability_plot(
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
    save_reliability_plot(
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

    # B=10,000 paired sentence bootstrap CIs for RQ3
    pairs = [
        ("M2_bert_calibrated", "M1_loughran_mcdonald"),
        ("M2_bert_calibrated", "M0_tfidf_lr"),
        ("M0_tfidf_lr", "M1_loughran_mcdonald"),
    ]
    ci_rows: list[dict[str, Any]] = []
    for ds_label, weighting, split_key, y_arr, w_arr, st_arr in [
        ("phrasebank_test", "unweighted", "phrasebank_test", y_test, None, None),
        ("domain_8k", "unweighted", "domain_8k", y_dom, None, None),
        ("domain_8k", "ipw_weighted", "domain_8k", y_dom, w_dom, strata_dom),
    ]:
        probs_map = {
            k: preds_probs[split_key][k][1]
            for k in ("M0_tfidf_lr", "M1_loughran_mcdonald", "M2_bert_calibrated")
        }
        preds_map = {
            k: preds_probs[split_key][k][0]
            for k in ("M0_tfidf_lr", "M1_loughran_mcdonald", "M2_bert_calibrated")
        }
        res_list = bootstrap_rq3_metric_differences(
            y_true=y_arr,
            probs_by_model=probs_map,
            preds_by_model=preds_map,
            model_pairs=pairs,
            sample_weight=w_arr,
            strata=st_arr,
            n_resamples=10000,
            n_bins=ece_bins,
            seed=seed,
        )
        for r in res_list:
            ci_rows.append({"dataset": ds_label, "weighting": weighting, **r})

    pb_df_out = pd.DataFrame(pb_rows)
    dom_df_out = pd.DataFrame(dom_rows)
    ci_df_out = pd.DataFrame(ci_rows)

    pb_df_out.to_csv(docs_dir / "module_5b_phrasebank_results.csv", index=False)
    dom_df_out.to_csv(docs_dir / "module_5b_domain_results.csv", index=False)
    ci_df_out.to_csv(docs_dir / "module_5b_rq3_bootstrap_cis.csv", index=False)

    summary_path = docs_dir / "module_5b_nlp_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["ece_tie_handling"] = "atomic_tie_blocks_permutation_invariant"
    summary["evaluation"] = eval_results
    summary["rq3_bootstrap_cis_10000"] = ci_rows
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== UPDATED PHRASEBANK TEST RESULTS (TIE-SAFE ECE) ===")
    print(pb_df_out.to_string(index=False))
    print("\n=== UPDATED DOMAIN 8-K RESULTS (TIE-SAFE ECE) ===")
    print(dom_df_out.to_string(index=False))
    print("\n=== RQ3 BOOTSTRAP 95% CIs (B = 10,000) ===")
    print(
        ci_df_out[
            [
                "dataset",
                "weighting",
                "model_a",
                "model_b",
                "metric",
                "diff_a_minus_b",
                "ci_low_95",
                "ci_high_95",
                "excludes_zero",
                "verdict",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
