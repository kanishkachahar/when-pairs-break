"""Calibration metrics (Macro-F1, Brier, equal-mass ECE, McNemar) and reliability plots."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import confusion_matrix, f1_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from whenpairs.data.phrasebank import LABEL_NAMES  # noqa: E402


def compute_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> float:
    """Compute 3-class Macro-F1 (supports Horvitz-Thompson IPW ``sample_weight``)."""
    return float(
        f1_score(
            y_true,
            y_pred,
            labels=[0, 1, 2],
            average="macro",
            sample_weight=sample_weight,
            zero_division=0,
        )
    )


def compute_multiclass_brier(
    y_true: np.ndarray,
    probs: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> float:
    """Compute multi-class Brier score in [0, 2]: mean_i sum_c (p_ic - y_ic)^2."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(probs, dtype=float)
    one_hot = np.eye(3, dtype=float)[y_arr]
    sq_err = np.sum((p_arr - one_hot) ** 2, axis=1)
    if sample_weight is None:
        return float(np.mean(sq_err))
    w = np.asarray(sample_weight, dtype=float)
    return float(np.sum(w * sq_err) / np.sum(w))


def compute_equal_mass_ece(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
    sample_weight: np.ndarray | None = None,
    y_pred: np.ndarray | None = None,
) -> tuple[float, pd.DataFrame]:
    """Compute permutation-invariant top-label ECE using up to ``n_bins`` equal-mass bins.

    Observations with identical confidence (within ``1e-12``) are grouped into the same bin
    before assigning equal-mass quantile bins, preventing arbitrary tie-splitting that would
    depend on input row order (e.g., lexicon models outputting tied base-rate probabilities).

    Returns ``(ece, bins_df)`` where ``bins_df`` contains per-bin confidence, empirical accuracy,
    sample count, and normalized weight share for reliability diagrams.
    """
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(probs, dtype=float)
    pred_arr = np.argmax(p_arr, axis=1) if y_pred is None else np.asarray(y_pred, dtype=int)
    conf = np.round(np.max(p_arr, axis=1), 12)
    correct = (pred_arr == y_arr).astype(float)
    w = (
        np.ones(len(y_arr), dtype=float)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=float)
    )
    total_w = float(np.sum(w))
    if total_w <= 0.0:
        raise ValueError("Total sample weight must be positive.")

    # Group identical confidences into atomic tie-blocks ordered by confidence value
    uniq_conf, inv = np.unique(conf, return_inverse=True)
    blk_w = np.bincount(inv, weights=w)
    blk_cum = np.cumsum(blk_w) / total_w
    blk_mid = blk_cum - 0.5 * (blk_w / total_w)
    blk_bin = np.minimum(n_bins - 1, np.floor(blk_mid * n_bins).astype(int))
    sample_bin = blk_bin[inv]

    rows: list[dict[str, Any]] = []
    ece = 0.0
    for b_ord, b_id in enumerate(np.unique(sample_bin), start=1):
        mask = sample_bin == b_id
        wb = float(np.sum(w[mask]))
        w_share = wb / total_w
        mean_conf = float(np.sum(w[mask] * conf[mask]) / wb)
        emp_acc = float(np.sum(w[mask] * correct[mask]) / wb)
        gap = abs(emp_acc - mean_conf)
        ece += w_share * gap
        rows.append(
            {
                "bin": b_ord,
                "n_samples": int(np.sum(mask)),
                "weight_share": w_share,
                "mean_confidence": mean_conf,
                "empirical_accuracy": emp_acc,
                "abs_gap": gap,
            }
        )

    return float(ece), pd.DataFrame(rows)


def compute_confusion_matrix_df(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> pd.DataFrame:
    """Return 3x3 confusion matrix DataFrame indexed by true label and columned by predicted."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2], sample_weight=sample_weight)
    return pd.DataFrame(cm, index=list(LABEL_NAMES), columns=list(LABEL_NAMES))


def evaluate_model_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    y_pred: np.ndarray | None = None,
    sample_weight: np.ndarray | None = None,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute Macro-F1, per-class F1, accuracy, NLL, Brier, ECE, and confusion matrix."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
    p_arr = p_arr / np.sum(p_arr, axis=1, keepdims=True)
    pred_arr = np.argmax(p_arr, axis=1) if y_pred is None else np.asarray(y_pred, dtype=int)
    w = None if sample_weight is None else np.asarray(sample_weight, dtype=float)

    macro_f1 = compute_macro_f1(y_arr, pred_arr, sample_weight=w)
    per_class = f1_score(
        y_arr, pred_arr, labels=[0, 1, 2], average=None, sample_weight=w, zero_division=0
    )
    brier = compute_multiclass_brier(y_arr, p_arr, sample_weight=w)
    ece, bins_df = compute_equal_mass_ece(
        y_arr, p_arr, n_bins=n_bins, sample_weight=w, y_pred=pred_arr
    )
    nll_vec = -np.log(p_arr[np.arange(len(y_arr)), y_arr])
    nll = float(np.mean(nll_vec) if w is None else np.sum(w * nll_vec) / np.sum(w))
    acc_vec = (pred_arr == y_arr).astype(float)
    acc = float(np.mean(acc_vec) if w is None else np.sum(w * acc_vec) / np.sum(w))
    cm_df = compute_confusion_matrix_df(y_arr, pred_arr, sample_weight=w)

    return {
        "n_samples": int(len(y_arr)),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "f1_negative": float(per_class[0]),
        "f1_neutral": float(per_class[1]),
        "f1_positive": float(per_class[2]),
        "brier": brier,
        "ece": ece,
        "nll": nll,
        "ece_bins": bins_df.to_dict(orient="records"),
        "confusion_matrix": cm_df.to_dict(orient="index"),
    }


def mcnemar_test_unweighted(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test comparing accuracy of Model A vs. Model B."""
    y_arr = np.asarray(y_true, dtype=int)
    a_ok = np.asarray(pred_a, dtype=int) == y_arr
    b_ok = np.asarray(pred_b, dtype=int) == y_arr

    both_ok = int(np.sum(a_ok & b_ok))
    a_only = int(np.sum(a_ok & ~b_ok))
    b_only = int(np.sum(~a_ok & b_ok))
    both_wrong = int(np.sum(~a_ok & ~b_ok))
    n_disc = a_only + b_only

    if n_disc == 0:
        p_exact = 1.0
        chi2_cc = 0.0
    else:
        p_exact = float(stats.binomtest(min(a_only, b_only), n_disc, 0.5).pvalue)
        chi2_cc = (
            float(((abs(a_only - b_only) - 1.0) ** 2) / n_disc)
            if abs(a_only - b_only) >= 1
            else 0.0
        )

    return {
        "both_correct": both_ok,
        "a_correct_b_wrong": a_only,
        "a_wrong_b_correct": b_only,
        "both_wrong": both_wrong,
        "n_discordant": n_disc,
        "acc_diff_a_minus_b": float((a_only - b_only) / len(y_arr)),
        "chi2_cc": chi2_cc,
        "p_value": p_exact,
        "method": "exact_binomial_mcnemar",
    }


def mcnemar_test_ipw_stratified(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    sample_weight: np.ndarray,
    strata: np.ndarray | None = None,
    n_pop_by_stratum: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Survey-adjusted IPW paired accuracy test (Horvitz-Thompson stratified-SRS variance).

    Computes the exact IPW-weighted accuracy difference ``Delta = (b_w - c_w) / sum(w)`` and
    tests ``H0: Delta = 0`` using finite-population stratified-SRS variance rather than treating
    the raw population weight sum (~200k) as the sample size in a naive chi-squared table.
    """
    y_arr = np.asarray(y_true, dtype=int)
    a_ok = (np.asarray(pred_a, dtype=int) == y_arr).astype(float)
    b_ok = (np.asarray(pred_b, dtype=int) == y_arr).astype(float)
    w = np.asarray(sample_weight, dtype=float)
    total_w = float(np.sum(w))
    d = a_ok - b_ok  # +1 if A right & B wrong, -1 if B right & A wrong, 0 otherwise

    b_w = float(np.sum(w * ((a_ok == 1.0) & (b_ok == 0.0))))
    c_w = float(np.sum(w * ((a_ok == 0.0) & (b_ok == 1.0))))
    delta = float(np.sum(w * d) / total_w)

    if strata is not None:
        strata_arr = np.asarray(strata)
        var_total = 0.0
        for st in np.unique(strata_arr):
            mask = strata_arr == st
            n_h = int(np.sum(mask))
            if n_h <= 1:
                continue
            d_h = d[mask]
            s2_h = float(np.var(d_h, ddof=1))
            n_pop_h = (
                float(n_pop_by_stratum[str(st)])
                if (n_pop_by_stratum is not None and str(st) in n_pop_by_stratum)
                else float(np.sum(w[mask]))
            )
            fpc = max(0.0, 1.0 - (n_h / n_pop_h)) if n_pop_h > 0 else 1.0
            var_total += (n_pop_h**2) * fpc * (s2_h / n_h)
        var_delta = var_total / (total_w**2)
    else:
        var_delta = float(np.sum((w**2) * ((d - delta) ** 2)) / (total_w**2))

    se = math.sqrt(max(0.0, var_delta))
    if se <= 1e-15:
        z_stat = 0.0
        p_val = 1.0
    else:
        z_stat = delta / se
        p_val = float(2.0 * stats.norm.sf(abs(z_stat)))

    return {
        "a_correct_b_wrong_weighted": b_w,
        "a_wrong_b_correct_weighted": c_w,
        "acc_diff_a_minus_b_ipw": delta,
        "se_ipw": se,
        "z_stat": z_stat,
        "p_value": p_val,
        "method": "stratified_srs_horvitz_thompson_paired_z",
    }


def bootstrap_rq3_metric_differences(
    y_true: np.ndarray,
    probs_by_model: dict[str, np.ndarray],
    preds_by_model: dict[str, np.ndarray],
    model_pairs: list[tuple[str, str]],
    sample_weight: np.ndarray | None = None,
    strata: np.ndarray | None = None,
    n_resamples: int = 10000,
    n_bins: int = 10,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Compute paired sentence-level bootstrap 95% CIs for Macro-F1, Brier, and ECE differences.

    Uses stratified sentence resampling when ``strata`` is provided (matching the stratified
    domain-set design) and standard sentence resampling otherwise. Classifies each metric
    comparison strictly per Spec Section 2.11: a model is called better only if the 95% CI
    of the difference strictly excludes 0.
    """
    y_arr = np.asarray(y_true, dtype=int)
    w_arr = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
    n = len(y_arr)
    rng = np.random.default_rng(seed)

    if strata is not None:
        strata_arr = np.asarray(strata)
        st_indices = [np.where(strata_arr == s)[0] for s in np.unique(strata_arr)]
        draws = np.empty((n_resamples, n), dtype=int)
        for b in range(n_resamples):
            draws[b] = np.concatenate(
                [rng.choice(idx, size=len(idx), replace=True) for idx in st_indices]
            )
    else:
        draws = rng.integers(0, n, size=(n_resamples, n))

    # Precompute point estimates
    point_f1 = {
        m: compute_macro_f1(y_arr, preds_by_model[m], sample_weight=w_arr) for m in probs_by_model
    }
    point_brier = {
        m: compute_multiclass_brier(y_arr, probs_by_model[m], sample_weight=w_arr)
        for m in probs_by_model
    }
    point_ece = {
        m: compute_equal_mass_ece(
            y_arr, probs_by_model[m], n_bins=n_bins, sample_weight=w_arr, y_pred=preds_by_model[m]
        )[0]
        for m in probs_by_model
    }

    # Precompute per-model bootstrap replicates once for efficiency
    boot_f1: dict[str, np.ndarray] = {m: np.empty(n_resamples) for m in probs_by_model}
    boot_brier: dict[str, np.ndarray] = {m: np.empty(n_resamples) for m in probs_by_model}
    boot_ece: dict[str, np.ndarray] = {m: np.empty(n_resamples) for m in probs_by_model}

    # Vectorize per-sample Brier squared errors so bootstrap Brier is instant
    one_hot = np.eye(3, dtype=float)[y_arr]
    brier_vec = {
        m: np.sum((np.asarray(p, dtype=float) - one_hot) ** 2, axis=1)
        for m, p in probs_by_model.items()
    }

    for b in range(n_resamples):
        ix = draws[b]
        yb = y_arr[ix]
        wb = None if w_arr is None else w_arr[ix]
        wb_sum = float(np.sum(wb)) if wb is not None else float(n)
        for m in probs_by_model:
            pb_m = probs_by_model[m][ix]
            pred_m = preds_by_model[m][ix]
            boot_f1[m][b] = compute_macro_f1(yb, pred_m, sample_weight=wb)
            bv = brier_vec[m][ix]
            boot_brier[m][b] = (
                float(np.sum(wb * bv) / wb_sum) if wb is not None else float(np.mean(bv))
            )
            boot_ece[m][b], _ = compute_equal_mass_ece(
                yb, pb_m, n_bins=n_bins, sample_weight=wb, y_pred=pred_m
            )

    rows: list[dict[str, Any]] = []
    for ma, mb in model_pairs:
        specs = [
            ("macro_f1", point_f1[ma] - point_f1[mb], boot_f1[ma] - boot_f1[mb], True),
            ("brier", point_brier[ma] - point_brier[mb], boot_brier[ma] - boot_brier[mb], False),
            ("ece", point_ece[ma] - point_ece[mb], boot_ece[ma] - boot_ece[mb], False),
        ]
        for metric_name, pt_diff, diff_arr, higher_better in specs:
            ci_lo = float(np.quantile(diff_arr, 0.025))
            ci_hi = float(np.quantile(diff_arr, 0.975))
            if higher_better:
                verdict = (
                    f"{ma}_better"
                    if ci_lo > 0.0
                    else (f"{mb}_better" if ci_hi < 0.0 else "inconclusive")
                )
            else:
                verdict = (
                    f"{ma}_better"
                    if ci_hi < 0.0
                    else (f"{mb}_better" if ci_lo > 0.0 else "inconclusive")
                )
            rows.append(
                {
                    "model_a": ma,
                    "model_b": mb,
                    "metric": metric_name,
                    "higher_is_better": higher_better,
                    "diff_a_minus_b": float(pt_diff),
                    "ci_low_95": ci_lo,
                    "ci_high_95": ci_hi,
                    "excludes_zero": bool((ci_lo > 0.0) or (ci_hi < 0.0)),
                    "verdict": verdict,
                    "n_resamples": int(n_resamples),
                }
            )
    return rows


def save_reliability_plot(
    bins_before: list[dict[str, Any]],
    bins_after: list[dict[str, Any]],
    ece_before: float,
    ece_after: float,
    brier_before: float,
    brier_after: float,
    temperature: float,
    dataset_label: str,
    out_path: Path,
) -> Path:
    """Save 2-panel reliability diagram comparing M2 before and after temperature scaling."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)

    panels = [
        (
            axes[0],
            bins_before,
            (
                f"Before Temperature Scaling (T = 1.00)\n"
                f"ECE = {ece_before:.4f}, Brier = {brier_before:.4f}"
            ),
        ),
        (
            axes[1],
            bins_after,
            (
                f"After Temperature Scaling (T = {temperature:.3f})\n"
                f"ECE = {ece_after:.4f}, Brier = {brier_after:.4f}"
            ),
        ),
    ]
    for ax, bins_list, subtitle in panels:
        df_b = pd.DataFrame(bins_list)
        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="#64748b",
            linewidth=1.2,
            label="Perfect calibration",
        )
        if not df_b.empty:
            ax.plot(
                df_b["mean_confidence"],
                df_b["empirical_accuracy"],
                marker="o",
                linewidth=2.0,
                markersize=6,
                color="#2563eb",
                label="Equal-mass bins (10)",
            )
            for row in df_b.itertuples(index=False):
                ax.vlines(
                    row.mean_confidence,
                    min(row.mean_confidence, row.empirical_accuracy),
                    max(row.mean_confidence, row.empirical_accuracy),
                    color="#ef4444",
                    alpha=0.45,
                    linewidth=1.5,
                )
        ax.set_xlim(0.30, 1.02)
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("Mean Predicted Confidence")
        ax.set_title(subtitle, fontsize=10)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="lower right", fontsize=8)

    axes[0].set_ylabel("Empirical Accuracy")
    fig.suptitle(
        f"M2 (bert-base-uncased) Reliability Diagram — {dataset_label}", fontsize=12, y=0.99
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path
