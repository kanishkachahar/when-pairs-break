"""Descriptive event study [-5, +20] trading days around SEC 8-K filings on selected/open pairs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from whenpairs.backtest.signals import PairSpec, compute_zscore_value, pair_specs_from_formation_df  # noqa: E402
from whenpairs.data.calendar import WalkForwardWindow  # noqa: E402
from whenpairs.data.universe import EntityRecord  # noqa: E402


def classify_filing_group(
    filing_score: float,
    neg_thresh: float = -0.1,
    pos_thresh: float = 0.1,
) -> str:
    """Bucket a filing score into negative / positive / neutral per configs/filings.yaml."""
    if filing_score < neg_thresh:
        return "negative"
    if filing_score > pos_thresh:
        return "positive"
    return "neutral"


def build_event_study_panel(
    formation_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    scored_filings_df: pd.DataFrame,
    windows: list[WalkForwardWindow],
    close_df: pd.DataFrame,
    is_ffilled_df: pd.DataFrame,
    entity_table: dict[str, EntityRecord],
    spy_calendar: pd.DatetimeIndex,
    rule: str = "naive",
    window_start: int = -5,
    window_end: int = 20,
    neg_thresh: float = -0.1,
    pos_thresh: float = 0.1,
    z_stop: float = 3.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build pair-filing event-study panel across trading days ``[window_start, window_end]``.

    Scope: eligible scored 8-Ks (``has_eligible_sentences == True``) on stocks belonging to
    surviving pairs under ``rule`` during each active trading window, flagging pairs that were
    open on the filing's ``usable_open_date``. Uses strictly formation-window mean/std and
    real (non-forward-filled) closes.

    Returns ``(obs_df, paths_df)`` where:
    - ``obs_df`` has one row per ``(window, pair, event_id)`` with filing group, open indicator,
      and 20-day stop-out indicators.
    - ``paths_df`` has columns ``obs_id, event_id, group, is_open_at_filing, rel_day, abs_z``.
    """
    ent_to_cik = {eid: str(meta.cik).zfill(10) for eid, meta in entity_table.items()}
    cal_pos = {pd.Timestamp(d): idx for idx, d in enumerate(spy_calendar)}
    n_cal = len(spy_calendar)

    # Index eligible filings by CIK
    filings_by_cik: dict[str, list[dict[str, Any]]] = {}
    elig_filings = scored_filings_df[scored_filings_df["has_eligible_sentences"]].copy()
    for row in elig_filings.itertuples(index=False):
        cik10 = str(row.cik).zfill(10)
        u_dt = pd.Timestamp(row.usable_open_date)
        if u_dt not in cal_pos:
            continue
        filings_by_cik.setdefault(cik10, []).append(
            {
                "event_id": str(row.event_id),
                "cik": cik10,
                "usable_open_date": u_dt,
                "filing_score": float(row.filing_score),
                "group": classify_filing_group(
                    float(row.filing_score), neg_thresh=neg_thresh, pos_thresh=pos_thresh
                ),
            }
        )

    # Index realized trades by (window, pair)
    trades_by_wp: dict[tuple[str, str], list[tuple[pd.Timestamp, pd.Timestamp, bool]]] = {}
    if not trades_df.empty:
        for tr in trades_df.itertuples(index=False):
            key = (str(tr.window), str(tr.pair))
            trades_by_wp.setdefault(key, []).append(
                (pd.Timestamp(tr.entry_date), pd.Timestamp(tr.exit_date), bool(tr.is_stop_out))
            )

    # Pre-extract close & real-price arrays for fast path lookups
    close_arr_map: dict[str, np.ndarray] = {}
    real_mask_map: dict[str, np.ndarray] = {}
    for col in close_df.columns:
        c_ser = close_df[col].reindex(spy_calendar).to_numpy(dtype=float)
        ff_ser = (
            is_ffilled_df[col].reindex(spy_calendar).fillna(False).to_numpy(dtype=bool)
            if col in is_ffilled_df.columns
            else np.zeros(n_cal, dtype=bool)
        )
        close_arr_map[str(col)] = c_ser
        real_mask_map[str(col)] = (~ff_ser) & np.isfinite(c_ser) & (c_ser > 0.0)

    obs_rows: list[dict[str, Any]] = []
    path_rows: list[dict[str, Any]] = []
    obs_counter = 0

    for w in windows:
        pairs: list[PairSpec] = pair_specs_from_formation_df(
            formation_df, window_label=w.label, rule=rule
        )
        w_start_idx = int(spy_calendar.searchsorted(w.trade_start, side="left"))
        w_end_idx = int(spy_calendar.searchsorted(w.trade_end, side="right")) - 1
        if w_end_idx < w_start_idx:
            continue

        for pair in pairs:
            tka, tkb = pair.price_ticker_a, pair.price_ticker_b
            if tka not in close_arr_map or tkb not in close_arr_map:
                continue
            ca_arr, rb_a = close_arr_map[tka], real_mask_map[tka]
            cb_arr, rb_b = close_arr_map[tkb], real_mask_map[tkb]

            cik_a = ent_to_cik.get(pair.entity_a)
            cik_b = ent_to_cik.get(pair.entity_b)
            wp_trades = trades_by_wp.get((w.label, pair.pair), [])

            for leg_label, c in (("A", cik_a), ("B", cik_b)):
                if not c or c not in filings_by_cik:
                    continue
                for flg in filings_by_cik[c]:
                    u_dt = flg["usable_open_date"]
                    if not (w.trade_start <= u_dt <= w.trade_end):
                        continue
                    idx0 = cal_pos[u_dt]
                    idx20_end = min(w_end_idx, idx0 + window_end)
                    end20_dt = spy_calendar[idx20_end]

                    # Check open-at-filing & realized stop-out within [0, +20]
                    is_open = False
                    open_trade_stopped = False
                    any_trade_stopped_20d = False
                    for ent_dt, ext_dt, is_so in wp_trades:
                        if ent_dt <= u_dt <= ext_dt:
                            is_open = True
                            if is_so:
                                open_trade_stopped = True
                        if ent_dt <= end20_dt and ext_dt >= u_dt and is_so:
                            any_trade_stopped_20d = True

                    obs_id = obs_counter
                    obs_counter += 1
                    hit_z_stop_20d = False
                    abs_z_day0 = float("nan")
                    n_valid_days = 0

                    for rel_d in range(window_start, window_end + 1):
                        t_idx = idx0 + rel_d
                        if t_idx < w_start_idx or t_idx > w_end_idx or t_idx < 0 or t_idx >= n_cal:
                            continue
                        if not (rb_a[t_idx] and rb_b[t_idx]):
                            continue
                        zt = compute_zscore_value(float(ca_arr[t_idx]), float(cb_arr[t_idx]), pair)
                        if not np.isfinite(zt):
                            continue
                        az = abs(float(zt))
                        n_valid_days += 1
                        if rel_d == 0:
                            abs_z_day0 = az
                        if rel_d >= 0 and az >= z_stop:
                            hit_z_stop_20d = True
                        path_rows.append(
                            {
                                "obs_id": obs_id,
                                "event_id": flg["event_id"],
                                "group": flg["group"],
                                "is_open_at_filing": is_open,
                                "rel_day": rel_d,
                                "abs_z": az,
                            }
                        )

                    obs_rows.append(
                        {
                            "obs_id": obs_id,
                            "window": w.label,
                            "sector": pair.sector,
                            "pair": pair.pair,
                            "filing_leg": leg_label,
                            "event_id": flg["event_id"],
                            "cik": c,
                            "usable_open_date": u_dt,
                            "filing_score": flg["filing_score"],
                            "group": flg["group"],
                            "is_open_at_filing": is_open,
                            "open_trade_stopped_out": open_trade_stopped,
                            "realized_trade_stopped_20d": any_trade_stopped_20d,
                            "hit_z_stop_20d": hit_z_stop_20d,
                            "abs_z_day0": abs_z_day0,
                            "n_valid_days": n_valid_days,
                        }
                    )

    obs_df = pd.DataFrame(obs_rows)
    paths_df = pd.DataFrame(path_rows)
    return obs_df, paths_df


def bootstrap_event_study(
    obs_df: pd.DataFrame,
    paths_df: pd.DataFrame,
    scope: str = "all_selected",
    window_start: int = -5,
    window_end: int = 20,
    n_resamples: int = 10000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cluster-bootstrap mean ``|z|`` paths and stop-out rates resampling unique filings.

    Resampling at the ``event_id`` (unique company-filing) level accounts for cross-pair
    dependence when one company's 8-K impacts several pairs simultaneously.
    """
    if obs_df.empty:
        sub_obs = pd.DataFrame(columns=["group", "event_id", "is_open_at_filing"])
        sub_paths = pd.DataFrame(columns=["group", "event_id", "rel_day", "abs_z"])
    elif scope == "open_at_filing":
        sub_obs = obs_df[obs_df["is_open_at_filing"]].copy()
        sub_paths = (
            paths_df[paths_df["is_open_at_filing"]].copy()
            if not paths_df.empty
            else pd.DataFrame(columns=["group", "event_id", "rel_day", "abs_z"])
        )
    else:
        sub_obs = obs_df.copy()
        sub_paths = (
            paths_df.copy()
            if not paths_df.empty
            else pd.DataFrame(columns=["group", "event_id", "rel_day", "abs_z"])
        )

    rel_days = list(range(window_start, window_end + 1))
    n_days = len(rel_days)
    day_to_col = {d: i for i, d in enumerate(rel_days)}
    rng = np.random.default_rng(seed)

    path_summary_rows: list[dict[str, Any]] = []
    stopout_summary_rows: list[dict[str, Any]] = []

    for grp in ("negative", "neutral", "positive"):
        g_obs = sub_obs[sub_obs["group"] == grp]
        g_paths = sub_paths[sub_paths["group"] == grp]
        unique_events = sorted(g_obs["event_id"].unique().tolist())
        n_ev = len(unique_events)
        n_pair_obs = int(len(g_obs))

        if n_ev == 0:
            for d in rel_days:
                path_summary_rows.append(
                    {
                        "scope": scope,
                        "group": grp,
                        "rel_day": d,
                        "n_filings": 0,
                        "n_pair_obs": 0,
                        "mean_abs_z": float("nan"),
                        "ci_low_95": float("nan"),
                        "ci_high_95": float("nan"),
                    }
                )
            stopout_summary_rows.append(
                {
                    "scope": scope,
                    "group": grp,
                    "n_filings": 0,
                    "n_pair_obs": 0,
                    "hit_z_stop_20d_rate": float("nan"),
                    "hit_z_stop_20d_ci_low": float("nan"),
                    "hit_z_stop_20d_ci_high": float("nan"),
                    "realized_stop_out_rate": float("nan"),
                    "realized_stop_out_ci_low": float("nan"),
                    "realized_stop_out_ci_high": float("nan"),
                }
            )
            continue

        ev_to_idx = {eid: i for i, eid in enumerate(unique_events)}

        # Pre-aggregate per-filing sums & counts for vectorized cluster bootstrap (exact!)
        z_sum = np.zeros((n_ev, n_days), dtype=np.float64)
        z_cnt = np.zeros((n_ev, n_days), dtype=np.float64)
        if not g_paths.empty:
            ev_ix = g_paths["event_id"].map(ev_to_idx).to_numpy(dtype=int)
            d_ix = g_paths["rel_day"].map(day_to_col).to_numpy(dtype=int)
            az_vals = g_paths["abs_z"].to_numpy(dtype=float)
            np.add.at(z_sum, (ev_ix, d_ix), az_vals)
            np.add.at(z_cnt, (ev_ix, d_ix), 1.0)

        obs_ev_ix = g_obs["event_id"].map(ev_to_idx).to_numpy(dtype=int)
        obs_cnt_ev = np.bincount(obs_ev_ix, minlength=n_ev).astype(np.float64)
        zstop_ev = np.bincount(
            obs_ev_ix, weights=g_obs["hit_z_stop_20d"].to_numpy(dtype=float), minlength=n_ev
        )
        real_col = (
            "open_trade_stopped_out" if scope == "open_at_filing" else "realized_trade_stopped_20d"
        )
        real_ev = np.bincount(
            obs_ev_ix, weights=g_obs[real_col].to_numpy(dtype=float), minlength=n_ev
        )

        # Point estimates
        tot_z_cnt = z_cnt.sum(axis=0)
        pt_mean_z = np.where(tot_z_cnt > 0, z_sum.sum(axis=0) / np.maximum(tot_z_cnt, 1.0), np.nan)
        pt_zstop = float(zstop_ev.sum() / obs_cnt_ev.sum())
        pt_real = float(real_ev.sum() / obs_cnt_ev.sum())

        # Vectorized cluster bootstrap draws (chunked to keep peak RAM small)
        boot_z = np.full((n_resamples, n_days), np.nan, dtype=np.float64)
        boot_zstop = np.empty(n_resamples, dtype=np.float64)
        boot_real = np.empty(n_resamples, dtype=np.float64)

        chunk = 1000
        for start in range(0, n_resamples, chunk):
            bs = min(chunk, n_resamples - start)
            draws = rng.integers(0, n_ev, size=(bs, n_ev))
            # Convert draw indices to multiplicity counts (bs, n_ev)
            mult = np.zeros((bs, n_ev), dtype=np.float64)
            row_ids = np.repeat(np.arange(bs), n_ev)
            np.add.at(mult, (row_ids, draws.ravel()), 1.0)

            s_z = mult @ z_sum
            c_z = mult @ z_cnt
            boot_z[start : start + bs] = np.where(c_z > 0, s_z / np.maximum(c_z, 1.0), np.nan)

            denom = mult @ obs_cnt_ev
            boot_zstop[start : start + bs] = (mult @ zstop_ev) / np.maximum(denom, 1.0)
            boot_real[start : start + bs] = (mult @ real_ev) / np.maximum(denom, 1.0)

        for d_i, d in enumerate(rel_days):
            col_vals = boot_z[:, d_i]
            valid = col_vals[np.isfinite(col_vals)]
            ci_lo = float(np.quantile(valid, 0.025)) if len(valid) > 0 else float("nan")
            ci_hi = float(np.quantile(valid, 0.975)) if len(valid) > 0 else float("nan")
            path_summary_rows.append(
                {
                    "scope": scope,
                    "group": grp,
                    "rel_day": d,
                    "n_filings": n_ev,
                    "n_pair_obs": int(tot_z_cnt[d_i]),
                    "mean_abs_z": float(pt_mean_z[d_i]),
                    "ci_low_95": ci_lo,
                    "ci_high_95": ci_hi,
                }
            )

        stopout_summary_rows.append(
            {
                "scope": scope,
                "group": grp,
                "n_filings": n_ev,
                "n_pair_obs": n_pair_obs,
                "hit_z_stop_20d_rate": pt_zstop,
                "hit_z_stop_20d_ci_low": float(np.quantile(boot_zstop, 0.025)),
                "hit_z_stop_20d_ci_high": float(np.quantile(boot_zstop, 0.975)),
                "realized_stop_out_rate": pt_real,
                "realized_stop_out_ci_low": float(np.quantile(boot_real, 0.025)),
                "realized_stop_out_ci_high": float(np.quantile(boot_real, 0.975)),
            }
        )

    return pd.DataFrame(path_summary_rows), pd.DataFrame(stopout_summary_rows)


def save_event_study_plot(
    paths_summary_df: pd.DataFrame,
    out_path: Path,
    title: str = "Event Study [-5, +20]: Mean |z| Around Eligible 8-K Filings (Dev)",
) -> Path:
    """Save publication-quality event-study trajectory figure with 95% filing-bootstrap CIs."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub = paths_summary_df[paths_summary_df["scope"] == "all_selected"]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    colors = {"negative": "#dc2626", "neutral": "#64748b", "positive": "#16a34a"}
    labels = {
        "negative": "Negative (< -0.1)",
        "neutral": "Neutral ([-0.1, +0.1])",
        "positive": "Positive (> +0.1)",
    }

    for grp in ("negative", "neutral", "positive"):
        g = sub[sub["group"] == grp].sort_values("rel_day")
        if g.empty:
            continue
        n_f = int(g["n_filings"].iloc[0])
        ax.plot(
            g["rel_day"],
            g["mean_abs_z"],
            color=colors[grp],
            linewidth=2.0,
            label=f"{labels[grp]} (n={n_f} filings)",
        )
        ax.fill_between(
            g["rel_day"],
            g["ci_low_95"],
            g["ci_high_95"],
            color=colors[grp],
            alpha=0.16,
        )

    ax.axvline(0, color="#0f172a", linestyle="--", linewidth=1.2, label="Usable filing day (d=0)")
    ax.set_xlabel("Trading Days Relative to Usable 8-K Filing Date")
    ax.set_ylabel("Mean |z-score|")
    ax.set_title(title, fontsize=11)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path
