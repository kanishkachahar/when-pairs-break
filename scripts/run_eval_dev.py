"""Run Module 4 development evaluation: stationary block bootstrap (L=20), DSR (N=72 & N_eff).

NOTE: All outputs are strictly DEVELOPMENT-PERIOD diagnostics (2011-01-03 to 2021-12-31),
never held-out results.

Outputs:
- data/processed/backtest_dev/trial_excess_returns_72.parquet (git-ignored): T x 72 matrix
  of daily excess returns across all 72 logged selection trials (36 v1.0 + 36 v1.1).
- docs/module_4_rq1_rq2_dev.csv (git-tracked): dev RQ1 & RQ2 summary table.
- docs/module_4_eval_dev.json (git-tracked): full dev metrics, bootstrap CIs, DSR, N_eff,
  and replay parity verification.
- MLflow design-decision run (is_selection_trial=false) recording the 2026-12-15 RQ4/RQ5
  trade-set and DSR(N_raw) gate decisions.
"""

from __future__ import annotations

import itertools
import json

import mlflow
import numpy as np
import pandas as pd

from whenpairs.backtest.engine import BacktestConfig
from whenpairs.backtest.walkforward import run_walkforward_backtest
from whenpairs.config import REPO_ROOT, enforce_dev_cutoff, load_yaml
from whenpairs.data.calendar import generate_walkforward_windows
from whenpairs.eval.bootstrap import (
    paired_block_bootstrap_sharpe_diff,
    stationary_block_bootstrap_sharpe,
)
from whenpairs.eval.deflated_sharpe import compute_deflated_sharpe, estimate_effective_trials
from whenpairs.eval.metrics import classify_three_way_outcome, compute_strategy_metrics


def _build_72_trial_excess_returns(
    formation_df: pd.DataFrame,
    windows: list,
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    is_ff_df: pd.DataFrame,
    tbill_s: pd.Series,
    spy_cal: pd.DatetimeIndex,
    s_cfg: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Replay all 36 v1.0 (pre-fix) + 36 v1.1 (post-fix) trials to assemble exact T x 72 matrix."""
    rules = [str(r) for r in s_cfg["cointegration"]["selection_rules"]]
    z_in_list = [float(x) for x in s_cfg["grid"]["z_in"]]
    z_out_list = [float(x) for x in s_cfg["grid"]["z_out"]]
    z_stop_list = [float(x) for x in s_cfg["grid"]["z_stop"]]
    time_stop_mult = float(s_cfg["grid"]["time_stop_half_life_mult"])
    max_open = int(s_cfg["sizing"]["max_open_pairs"])
    slot_weight = float(s_cfg["sizing"]["slot_weight"])
    primary_cost = float(s_cfg["execution"]["primary_cost_bps_per_side"])
    borrow_rate = float(s_cfg["execution"]["borrow_annual_rate"])

    cols: dict[str, np.ndarray] = {}
    dates_ref: pd.DatetimeIndex | None = None
    v10_rows: list[dict] = []
    v11_rows: list[dict] = []

    for ver_label, reset_flag, bucket in [
        ("v1.0", False, v10_rows),
        ("v1.1", True, v11_rows),
    ]:
        for rule in rules:
            for z_in, z_out, z_stop in itertools.product(z_in_list, z_out_list, z_stop_list):
                cfg = BacktestConfig(
                    z_in=z_in,
                    z_out=z_out,
                    z_stop=z_stop,
                    time_stop_mult=time_stop_mult,
                    max_open_pairs=max_open,
                    slot_weight=slot_weight,
                    cost_bps_per_side=primary_cost,
                    borrow_annual_rate=borrow_rate,
                    delisting_scenario="last_price",
                    enable_time_stop_reset=reset_flag,
                )
                res = run_walkforward_backtest(
                    formation_df=formation_df,
                    windows=windows,
                    rule=rule,
                    open_df=open_df,
                    close_df=close_df,
                    is_ffilled_df=is_ff_df,
                    tbill_daily=tbill_s,
                    spy_calendar=spy_cal,
                    config=cfg,
                )
                if dates_ref is None:
                    dates_ref = pd.DatetimeIndex(res.daily_df["date"])
                key = f"{ver_label}_{rule}_zin{z_in}_zout{z_out}_zstop{z_stop}"
                cols[key] = res.daily_df["excess_return"].to_numpy(dtype=float)
                bucket.append(
                    {
                        "trial_key": key,
                        "rule": rule,
                        "z_in": z_in,
                        "z_out": z_out,
                        "z_stop": z_stop,
                        "n_trades": int(res.summary["n_trades"]),
                        "daily_sharpe": float(res.summary["daily_sharpe"]),
                        "ann_sharpe": float(res.summary["ann_sharpe"]),
                        "end_equity": float(res.summary["end_equity"]),
                    }
                )

    assert dates_ref is not None
    mat_df = pd.DataFrame(cols, index=dates_ref)
    return mat_df, pd.DataFrame(v10_rows), pd.DataFrame(v11_rows)


def main() -> None:
    u_cfg = load_yaml("universe.yaml")
    s_cfg = load_yaml("strategy.yaml")
    seed = int(u_cfg["seed"])
    dev_start = str(u_cfg["periods"]["development_start"])
    dev_end = enforce_dev_cutoff(str(u_cfg["periods"]["development_end"])).isoformat()

    eval_cfg = s_cfg["evaluation"]
    block_len = float(eval_cfg["bootstrap_block_len"])
    n_resamples = int(eval_cfg["bootstrap_resamples"])
    dsr_thresh = float(eval_cfg["dsr_threshold"])

    proc_dir = REPO_ROOT / "data" / "processed"
    bt_dir = proc_dir / "backtest_dev"
    docs_dir = REPO_ROOT / "docs"

    spy_cal = pd.DatetimeIndex(pd.read_parquet(proc_dir / "spy_calendar.parquet")["date"])
    open_df = pd.read_parquet(proc_dir / "open_prices_dev.parquet")
    close_df = pd.read_parquet(proc_dir / "close_prices_dev.parquet")
    is_ff_df = pd.read_parquet(proc_dir / "is_ffilled_dev.parquet")
    tbill_s = pd.read_parquet(proc_dir / "tbill_daily_dev.parquet").iloc[:, 0]
    formation_df = pd.read_parquet(proc_dir / "pairs_formation_dev.parquet")

    wf_cfg = u_cfg["walkforward"]
    windows = generate_walkforward_windows(
        start=dev_start,
        end=dev_end,
        formation_months=int(wf_cfg["formation_months"]),
        trading_months=int(wf_cfg["trading_months"]),
        step_months=int(wf_cfg["step_months"]),
        allow_heldout=False,
    )

    # 1) Build exact T x 72 trial excess-return matrix and verify exact parity with archived grids
    trial_mat, v10_df, v11_df = _build_72_trial_excess_returns(
        formation_df=formation_df,
        windows=windows,
        open_df=open_df,
        close_df=close_df,
        is_ff_df=is_ff_df,
        tbill_s=tbill_s,
        spy_cal=spy_cal,
        s_cfg=s_cfg,
    )
    arch_v10 = pd.read_csv(
        docs_dir / "superseded" / "module_3_pre_timestop_reset" / "module_3_grid_results.csv"
    )
    curr_v11 = pd.read_csv(docs_dir / "module_3_grid_results.csv")
    np.testing.assert_allclose(
        v10_df["ann_sharpe"].to_numpy(), arch_v10["ann_sharpe"].to_numpy(), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_array_equal(v10_df["n_trades"].to_numpy(), arch_v10["n_trades"].to_numpy())
    np.testing.assert_allclose(
        v11_df["ann_sharpe"].to_numpy(), curr_v11["ann_sharpe"].to_numpy(), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_array_equal(v11_df["n_trades"].to_numpy(), curr_v11["n_trades"].to_numpy())

    trial_mat_path = bt_dir / "trial_excess_returns_72.parquet"
    trial_mat.to_parquet(trial_mat_path)

    all_trial_daily_srs = np.concatenate(
        [v10_df["daily_sharpe"].to_numpy(dtype=float), v11_df["daily_sharpe"].to_numpy(dtype=float)]
    )
    eff_res = estimate_effective_trials(trial_mat)

    # 2) Load winning-setting daily & trade ledgers for naive, bh, by
    daily_by_rule: dict[str, pd.DataFrame] = {}
    trades_by_rule: dict[str, pd.DataFrame] = {}
    for rule in ("bh", "naive", "by"):
        daily_by_rule[rule] = pd.read_parquet(bt_dir / f"daily_{rule}.parquet")
        trades_by_rule[rule] = pd.read_parquet(bt_dir / f"trades_{rule}.parquet")

    # 3) Per-rule metrics, stationary block bootstrap CIs (L=20, B=10,000), and DSR (N=72 & N_eff)
    rq1_rows: list[dict] = []
    for rule in ("bh", "naive", "by"):
        ddf = daily_by_rule[rule]
        tdf = trades_by_rule[rule]
        ex = ddf["excess_return"].to_numpy(dtype=float)

        m = compute_strategy_metrics(ddf, tdf)
        boot = stationary_block_bootstrap_sharpe(
            ex, block_len=block_len, n_resamples=n_resamples, seed=seed, annualize=True
        )
        dsr = compute_deflated_sharpe(
            excess_returns=ex,
            trial_daily_sharpes=all_trial_daily_srs,
            trial_excess_returns_matrix=trial_mat,
            n_trials_raw=72,
        )
        # Primary RQ1 gate uses conservative DSR(N_raw = 72) > 0.95 (per 2026-12-15 decision)
        verdict_raw = classify_three_way_outcome(
            ci_low=boot.ci_low,
            ci_high=boot.ci_high,
            dsr=dsr.dsr_raw,
            dsr_threshold=dsr_thresh,
            require_dsr=True,
        )
        verdict_eff = classify_three_way_outcome(
            ci_low=boot.ci_low,
            ci_high=boot.ci_high,
            dsr=dsr.dsr_effective,
            dsr_threshold=dsr_thresh,
            require_dsr=True,
        )
        rq1_rows.append(
            {
                "dataset_split": "development_2011_2021",
                "comparison": f"RQ1_{rule}",
                "rule": rule,
                "n_trades": int(m["n_trades"]),
                "n_stop_outs": int(m["n_stop_outs"]),
                "cagr": m["cagr"],
                "ann_vol": m["ann_vol"],
                "ann_sortino": m["ann_sortino"],
                "max_drawdown": m["max_drawdown"],
                "ann_turnover": m["ann_turnover"],
                "ann_cost_drag": m["ann_cost_drag"],
                "daily_sharpe": dsr.daily_sharpe,
                "point_ann_sharpe": boot.point_estimate,
                "ci_low_95": boot.ci_low,
                "ci_high_95": boot.ci_high,
                "boot_se": boot.std_error,
                "boot_p_two_sided": boot.p_value_two_sided,
                "skewness": dsr.skewness,
                "pearson_kurtosis": dsr.pearson_kurtosis,
                "n_trials_raw": dsr.n_trials_raw,
                "n_trials_effective": dsr.n_trials_effective,
                "sr0_raw_daily": dsr.sr0_raw,
                "sr0_eff_daily": dsr.sr0_effective,
                "dsr_raw_72": dsr.dsr_raw,
                "dsr_effective": dsr.dsr_effective,
                "dev_verdict_primary_raw_gate": verdict_raw,
                "dev_verdict_eff_gate": verdict_eff,
            }
        )

    # 4) Paired stationary block bootstrap differences for RQ2 (BH-naive, BY-naive, BH-BY)
    rq2_rows: list[dict] = []
    for label, r_a, r_b in [
        ("BH - naive", "bh", "naive"),
        ("BY - naive", "by", "naive"),
        ("BH - BY", "bh", "by"),
    ]:
        ex_a = daily_by_rule[r_a]["excess_return"].to_numpy(dtype=float)
        ex_b = daily_by_rule[r_b]["excess_return"].to_numpy(dtype=float)
        pboot = paired_block_bootstrap_sharpe_diff(
            ex_a, ex_b, block_len=block_len, n_resamples=n_resamples, seed=seed, annualize=True
        )
        verdict = classify_three_way_outcome(
            ci_low=pboot.ci_low,
            ci_high=pboot.ci_high,
            require_dsr=False,
        )
        rq2_rows.append(
            {
                "dataset_split": "development_2011_2021",
                "comparison": f"RQ2_{label.replace(' ', '')}",
                "pair_diff": label,
                "point_ann_sharpe_diff": pboot.point_estimate,
                "ci_low_95": pboot.ci_low,
                "ci_high_95": pboot.ci_high,
                "boot_se": pboot.std_error,
                "boot_p_two_sided": pboot.p_value_two_sided,
                "dev_verdict": verdict,
            }
        )

    rq1_df = pd.DataFrame(rq1_rows)
    rq2_df = pd.DataFrame(rq2_rows)
    rq1_df.to_csv(docs_dir / "module_4_rq1_dev.csv", index=False)
    rq2_df.to_csv(docs_dir / "module_4_rq2_dev.csv", index=False)

    # 5) Log 2026-12-15 design decisions in MLflow (is_selection_trial=false so N stays 72)
    db_path = (REPO_ROOT / "mlruns" / "mlflow.db").resolve()
    mlflow.set_tracking_uri(f"sqlite:///{db_path.as_posix()}")
    mlflow.set_experiment("whenpairs_dev_module3")
    with mlflow.start_run(run_name="design_decision_2026_12_15_rq4_rq5_and_dsr_gate"):
        mlflow.set_tags(
            {
                "stage": "design_decision",
                "is_selection_trial": "false",
                "decision_date": "2026-12-15",
            }
        )
        mlflow.log_params(
            {
                "rq1_rq2_primary_rule": "bh",
                "rq4_rq5_primary_rule": "naive",
                "rq4_rq5_secondary_rule": "bh",
                "fixed_setting": "1.5_0.5_3.0",
                "dsr_primary_gate": "raw_N",
                "effective_n_method": "eigenvalue_participation_ratio",
            }
        )
        mlflow.log_metrics(
            {
                "n_trials_raw": float(eff_res.n_raw),
                "n_trials_effective": float(eff_res.n_effective),
                "mean_offdiag_corr": float(eff_res.mean_offdiag_corr),
                "trial_daily_sr_variance": float(np.var(all_trial_daily_srs, ddof=1)),
            }
        )

    payload = {
        "warning": (
            "DEVELOPMENT DATA ONLY (2011-01-03 to 2021-12-31). Never report as held-out results."
        ),
        "selected_setting": {"z_in": 1.5, "z_out": 0.5, "z_stop": 3.0},
        "bootstrap_config": {"block_len": block_len, "n_resamples": n_resamples, "seed": seed},
        "trial_matrix_audit": {
            "n_obs_days": int(len(trial_mat)),
            "n_trials_raw": int(eff_res.n_raw),
            "n_trials_effective": float(eff_res.n_effective),
            "mean_offdiag_corr": float(eff_res.mean_offdiag_corr),
            "min_eigenvalue": float(eff_res.min_eigenvalue),
            "max_eigenvalue": float(eff_res.max_eigenvalue),
            "trial_daily_sr_variance": float(np.var(all_trial_daily_srs, ddof=1)),
            "v10_replay_exact_match": True,
            "v11_replay_exact_match": True,
        },
        "rq1_dev_table": rq1_rows,
        "rq2_dev_table": rq2_rows,
    }
    (docs_dir / "module_4_eval_dev.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    print("=== EFFECTIVE TRIALS DIAGNOSTIC (72 LOGGED DEV TRIALS) ===")
    print(json.dumps(payload["trial_matrix_audit"], indent=2))
    print("\n=== DEVELOPMENT RQ1 TABLE (2011-2021, NOT HELD-OUT) ===")
    print(
        rq1_df[
            [
                "rule",
                "n_trades",
                "point_ann_sharpe",
                "ci_low_95",
                "ci_high_95",
                "daily_sharpe",
                "skewness",
                "pearson_kurtosis",
                "dsr_raw_72",
                "dsr_effective",
                "dev_verdict_primary_raw_gate",
            ]
        ].to_string(index=False)
    )
    print("\n=== DEVELOPMENT RQ2 PAIRED DIFFERENCES (2011-2021, NOT HELD-OUT) ===")
    print(
        rq2_df[
            [
                "pair_diff",
                "point_ann_sharpe_diff",
                "ci_low_95",
                "ci_high_95",
                "boot_p_two_sided",
                "dev_verdict",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
