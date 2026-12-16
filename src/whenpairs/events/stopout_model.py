"""RQ4: Walk-forward nested logistic regression testing incremental 8-K sentiment for stop-outs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from whenpairs.data.edgar import is_filing_usable_for_close_signal
from whenpairs.data.universe import EntityRecord

RQ4_SPEC_DECISION_RULE_VERBATIM = (
    "Supported if the log-loss improvement CI excludes 0; inconclusive if the interval is wide "
    "or there are fewer than 30 filing-linked stop-outs"
)

BASELINE_FEATURES = ("abs_entry_z", "spread_std", "half_life_days")
EXTENDED_FEATURES = (
    "abs_entry_z",
    "spread_std",
    "half_life_days",
    "has_filing_5d",
    "min_filing_score_5d",
)


def build_rq4_trade_features(
    trades_df: pd.DataFrame,
    formation_df: pd.DataFrame,
    scored_filings_df: pd.DataFrame,
    entity_table: dict[str, EntityRecord],
    spy_calendar: pd.DatetimeIndex,
    lookback_trading_days: int = 5,
) -> pd.DataFrame:
    """Build strictly causal RQ4 feature matrix per trade entry.

    Baseline features ``x``: ``abs_entry_z``, ``spread_std`` (formation), ``half_life_days``.
    Extended features ``s`` (Spec Section 2.6 verbatim):
      - ``has_filing_5d``: 1 if either leg has an eligible usable filing within the previous
        ``k = 5`` trading days (strictly ``usable_open_date <= signal_date``), else 0.
      - ``min_filing_score_5d``: most negative filing score among them (0.0 if none).
    """
    if trades_df.empty:
        return pd.DataFrame()

    ent_to_cik = {eid: str(meta.cik).zfill(10) for eid, meta in entity_table.items()}
    form_lookup = (
        formation_df[["window", "pair", "spread_std", "half_life_days"]]
        .drop_duplicates(subset=["window", "pair"], keep="first")
        .copy()
    )

    # Index eligible filings by CIK
    filings_by_cik: dict[str, list[tuple[pd.Timestamp, float]]] = {}
    for row in scored_filings_df.itertuples(index=False):
        cik10 = str(row.cik).zfill(10)
        filings_by_cik.setdefault(cik10, []).append(
            (pd.Timestamp(row.usable_open_date), float(row.filing_score))
        )

    merged = trades_df.merge(
        form_lookup,
        on=["window", "pair"],
        how="left",
        suffixes=("", "_form"),
        validate="many_to_one",
    )

    has_filing_list: list[int] = []
    min_score_list: list[float] = []
    n_filings_list: list[int] = []

    for row in merged.itertuples(index=False):
        sig_dt = pd.Timestamp(row.signal_date)
        cik_a = ent_to_cik.get(str(row.entity_a))
        cik_b = ent_to_cik.get(str(row.entity_b))
        matched_scores: list[float] = []
        for c in (cik_a, cik_b):
            if not c or c not in filings_by_cik:
                continue
            for u_dt, fsc in filings_by_cik[c]:
                if is_filing_usable_for_close_signal(
                    u_dt, sig_dt, spy_calendar, lookback_trading_days=lookback_trading_days
                ):
                    assert u_dt <= sig_dt, "Look-ahead violation in RQ4 feature join!"
                    matched_scores.append(fsc)
        if matched_scores:
            has_filing_list.append(1)
            min_score_list.append(float(min(matched_scores)))
            n_filings_list.append(len(matched_scores))
        else:
            has_filing_list.append(0)
            min_score_list.append(0.0)
            n_filings_list.append(0)

    out = pd.DataFrame(
        {
            "window": merged["window"].astype(str),
            "sector": merged["sector"].astype(str),
            "pair": merged["pair"].astype(str),
            "entity_a": merged["entity_a"].astype(str),
            "entity_b": merged["entity_b"].astype(str),
            "signal_date": pd.to_datetime(merged["signal_date"]),
            "entry_date": pd.to_datetime(merged["entry_date"]),
            "exit_reason": merged["exit_reason"].astype(str),
            "is_stop_out": merged["is_stop_out"].astype(int),
            "abs_entry_z": merged["entry_z"].abs().astype(float),
            "spread_std": merged["spread_std"].astype(float),
            "half_life_days": merged["half_life_days"].astype(float),
            "has_filing_5d": np.array(has_filing_list, dtype=int),
            "min_filing_score_5d": np.array(min_score_list, dtype=float),
            "n_filings_5d": np.array(n_filings_list, dtype=int),
        }
    )
    return out


def run_walkforward_rq4(
    features_df: pd.DataFrame,
    windows_order: list[str],
    min_train_windows: int = 2,
    min_filing_stopouts: int = 30,
    n_bootstrap: int = 10000,
    seed: int = 42,
    reg_c: float = 1.0,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Fit expanding walk-forward nested logistic regressions and window-block bootstrap CIs.

    Window ``w`` is predicted strictly by models fitted on trades in windows ``< w`` (with
    feature standardization fitted on training windows only). Evaluates OOS ``delta_log_loss``
    (``ext - base``, negative = improvement) and ``delta_auc`` (``ext - base``, positive =
    improvement) using block bootstrap resampling entire trading windows (Spec Section 2.11).
    """
    if features_df.empty:
        return {
            "n_total_trades": 0,
            "n_total_stop_outs": 0,
            "n_filing_linked_trades": 0,
            "n_filing_linked_stop_outs": 0,
            "verdict": "inconclusive",
            "reason": "no_trades",
            "spec_decision_rule_verbatim": RQ4_SPEC_DECISION_RULE_VERBATIM,
        }, pd.DataFrame()

    n_total = int(len(features_df))
    n_total_so = int(features_df["is_stop_out"].sum())
    n_filing_trades = int((features_df["has_filing_5d"] == 1).sum())
    n_filing_so = int(
        ((features_df["has_filing_5d"] == 1) & (features_df["is_stop_out"] == 1)).sum()
    )

    win_rank = {w: i for i, w in enumerate(windows_order)}
    df = features_df.copy()
    df["_w_idx"] = df["window"].map(win_rank)

    oos_parts: list[pd.DataFrame] = []
    for w_idx, _w_label in enumerate(windows_order):
        if w_idx < min_train_windows:
            continue
        tr = df[df["_w_idx"] < w_idx]
        te = df[df["_w_idx"] == w_idx]
        if tr.empty or te.empty:
            continue
        if tr["is_stop_out"].nunique() < 2:
            continue

        y_tr = tr["is_stop_out"].to_numpy(dtype=int)

        # Baseline model (price features only)
        scaler_b = StandardScaler()
        xb_tr = scaler_b.fit_transform(tr[list(BASELINE_FEATURES)].to_numpy(dtype=float))
        xb_te = scaler_b.transform(te[list(BASELINE_FEATURES)].to_numpy(dtype=float))
        clf_b = LogisticRegression(C=reg_c, max_iter=2000, random_state=seed)
        clf_b.fit(xb_tr, y_tr)
        p_base = clf_b.predict_proba(xb_te)[:, 1]

        # Extended model (price + 8-K filing features)
        scaler_e = StandardScaler()
        xe_tr = scaler_e.fit_transform(tr[list(EXTENDED_FEATURES)].to_numpy(dtype=float))
        xe_te = scaler_e.transform(te[list(EXTENDED_FEATURES)].to_numpy(dtype=float))
        clf_e = LogisticRegression(C=reg_c, max_iter=2000, random_state=seed)
        clf_e.fit(xe_tr, y_tr)
        p_ext = clf_e.predict_proba(xe_te)[:, 1]

        te_out = te.drop(columns=["_w_idx"]).copy()
        te_out["p_base"] = np.clip(p_base, 1e-12, 1.0 - 1e-12)
        te_out["p_ext"] = np.clip(p_ext, 1e-12, 1.0 - 1e-12)
        oos_parts.append(te_out)

    oos_df = pd.concat(oos_parts, ignore_index=True) if oos_parts else pd.DataFrame()

    if oos_df.empty or oos_df["is_stop_out"].nunique() < 2:
        return {
            "n_total_trades": n_total,
            "n_total_stop_outs": n_total_so,
            "n_filing_linked_trades": n_filing_trades,
            "n_filing_linked_stop_outs": n_filing_so,
            "n_oos_trades": int(len(oos_df)),
            "n_oos_filing_linked_stop_outs": 0,
            "verdict": "inconclusive",
            "reason": "insufficient_oos_trades_or_single_class",
            "spec_decision_rule_verbatim": RQ4_SPEC_DECISION_RULE_VERBATIM,
        }, oos_df

    y_oos = oos_df["is_stop_out"].to_numpy(dtype=int)
    pb_oos = oos_df["p_base"].to_numpy(dtype=float)
    pe_oos = oos_df["p_ext"].to_numpy(dtype=float)

    ll_base = float(log_loss(y_oos, pb_oos, labels=[0, 1]))
    ll_ext = float(log_loss(y_oos, pe_oos, labels=[0, 1]))
    delta_ll = ll_ext - ll_base  # < 0 means extended improves (lower log-loss)

    auc_base = float(roc_auc_score(y_oos, pb_oos))
    auc_ext = float(roc_auc_score(y_oos, pe_oos))
    delta_auc = auc_ext - auc_base  # > 0 means extended improves (higher AUC)

    n_oos_filing_so = int(((oos_df["has_filing_5d"] == 1) & (oos_df["is_stop_out"] == 1)).sum())

    # Block bootstrap by trading window (Spec Section 2.11 verbatim)
    oos_windows = sorted(oos_df["window"].unique().tolist())
    n_win = len(oos_windows)
    win_indices = [np.where(oos_df["window"].to_numpy() == wl)[0] for wl in oos_windows]

    # Per-sample log-loss vectors for fast exact block bootstrap
    ll_vec_b = -(y_oos * np.log(pb_oos) + (1 - y_oos) * np.log(1.0 - pb_oos))
    ll_vec_e = -(y_oos * np.log(pe_oos) + (1 - y_oos) * np.log(1.0 - pe_oos))

    rng = np.random.default_rng(seed)
    boot_dll = np.empty(n_bootstrap, dtype=np.float64)
    boot_dauc = np.full(n_bootstrap, np.nan, dtype=np.float64)

    for b in range(n_bootstrap):
        sampled_w = rng.integers(0, n_win, size=n_win)
        idx = np.concatenate([win_indices[i] for i in sampled_w])
        boot_dll[b] = float(np.mean(ll_vec_e[idx] - ll_vec_b[idx]))
        yb = y_oos[idx]
        if yb.min() != yb.max():
            boot_dauc[b] = float(roc_auc_score(yb, pe_oos[idx]) - roc_auc_score(yb, pb_oos[idx]))

    dll_ci_lo, dll_ci_hi = float(np.quantile(boot_dll, 0.025)), float(np.quantile(boot_dll, 0.975))
    valid_auc = boot_dauc[np.isfinite(boot_dauc)]
    dauc_ci_lo = float(np.quantile(valid_auc, 0.025)) if len(valid_auc) > 0 else float("nan")
    dauc_ci_hi = float(np.quantile(valid_auc, 0.975)) if len(valid_auc) > 0 else float("nan")

    # Pooled statsmodels Logit likelihood-ratio diagnostic (clearly marked in-sample diagnostic)
    lr_diag: dict[str, Any] = {}
    try:
        scaler_full = StandardScaler()
        x_base_std = pd.DataFrame(
            scaler_full.fit_transform(oos_df[list(BASELINE_FEATURES)]),
            columns=list(BASELINE_FEATURES),
        )
        x_ext_std = x_base_std.copy()
        x_ext_std["has_filing_5d"] = oos_df["has_filing_5d"].to_numpy(dtype=float)
        x_ext_std["min_filing_score_5d"] = oos_df["min_filing_score_5d"].to_numpy(dtype=float)

        fit_b = sm.Logit(y_oos, sm.add_constant(x_base_std)).fit(disp=False)
        fit_e = sm.Logit(y_oos, sm.add_constant(x_ext_std)).fit(disp=False)
        lr_stat = float(2.0 * (fit_e.llf - fit_b.llf))
        lr_p = float(stats.chi2.sf(max(0.0, lr_stat), df=2))
        lr_diag = {
            "note": ("Pooled in-sample diagnostic only; RQ4 verdict uses walk-forward OOS CIs."),
            "lr_chi2_df2": lr_stat,
            "lr_pvalue": lr_p,
            "coef_has_filing_5d": float(fit_e.params["has_filing_5d"]),
            "pval_has_filing_5d": float(fit_e.pvalues["has_filing_5d"]),
            "coef_min_filing_score_5d": float(fit_e.params["min_filing_score_5d"]),
            "pval_min_filing_score_5d": float(fit_e.pvalues["min_filing_score_5d"]),
        }
    except Exception as exc:  # noqa: BLE001
        lr_diag = {"error": str(exc)}

    # Verbatim Spec p. 16 classification
    if n_filing_so < min_filing_stopouts or n_oos_filing_so < min_filing_stopouts:
        verdict = "inconclusive"
        reason = f"fewer_than_{min_filing_stopouts}_filing_linked_stop_outs"
    elif dll_ci_hi < 0.0:
        verdict = "supported"
        reason = "oos_log_loss_improvement_ci_excludes_zero"
    elif dll_ci_lo > 0.0:
        verdict = "not_supported"
        reason = "oos_log_loss_worsening_ci_excludes_zero"
    else:
        verdict = "inconclusive"
        reason = "oos_log_loss_diff_ci_includes_zero"

    summary = {
        "n_total_trades": n_total,
        "n_total_stop_outs": n_total_so,
        "n_filing_linked_trades": n_filing_trades,
        "n_filing_linked_stop_outs": n_filing_so,
        "n_oos_trades": int(len(oos_df)),
        "n_oos_stop_outs": int(y_oos.sum()),
        "n_oos_filing_linked_stop_outs": n_oos_filing_so,
        "n_oos_windows": n_win,
        "min_filing_stopouts_required": int(min_filing_stopouts),
        "oos_log_loss_baseline": ll_base,
        "oos_log_loss_extended": ll_ext,
        "delta_log_loss_ext_minus_base": delta_ll,
        "delta_log_loss_ci_95": [dll_ci_lo, dll_ci_hi],
        "oos_auc_baseline": auc_base,
        "oos_auc_extended": auc_ext,
        "delta_auc_ext_minus_base": delta_auc,
        "delta_auc_ci_95": [dauc_ci_lo, dauc_ci_hi],
        "bootstrap_resamples": int(n_bootstrap),
        "bootstrap_method": "block_bootstrap_by_trading_window",
        "pooled_lr_diagnostic": lr_diag,
        "verdict": verdict,
        "reason": reason,
        "spec_decision_rule_verbatim": RQ4_SPEC_DECISION_RULE_VERBATIM,
    }
    return summary, oos_df
