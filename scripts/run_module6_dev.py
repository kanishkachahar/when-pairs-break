"""Module 6 Dev Runner: Event Study [-5, +20], RQ4 Walk-Forward Stop-Out Model, RQ5 Veto & Placebo.

All outputs are strictly development-period (<= 2021-12-31) and clearly labelled as such.
Logs the pre-P&L Option A episode-disarm design decision in MLflow before running the 5 tau
selection trials (bringing cumulative selection trials for the veto strategy to N = 72 + 5 = 77).
"""

from __future__ import annotations

import argparse
import json
import os

import mlflow
import pandas as pd

from whenpairs.backtest.engine import BacktestConfig
from whenpairs.backtest.walkforward import run_walkforward_backtest
from whenpairs.config import REPO_ROOT, enforce_dev_cutoff, load_yaml
from whenpairs.data.calendar import generate_walkforward_windows
from whenpairs.data.universe import load_entity_table_from_audit
from whenpairs.events.event_study import (
    bootstrap_event_study,
    build_event_study_panel,
    save_event_study_plot,
)
from whenpairs.events.stopout_model import build_rq4_trade_features, run_walkforward_rq4
from whenpairs.veto.placebo import (
    UNDERPOWERED_DIAGNOSTIC_LABEL,
    default_placebo_workers,
    run_matched_placebo,
    save_placebo_distribution_plot,
)
from whenpairs.veto.veto import FilingVetoIndex, run_veto_tau_grid

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def main() -> None:
    parser = argparse.ArgumentParser(description="Module 6 dev runner.")
    parser.add_argument(
        "--placebo-only",
        action="store_true",
        help=(
            "Re-run only the 1,000-rep matched placebo at selected tau "
            "without logging new MLflow trials."
        ),
    )
    args = parser.parse_args()

    u_cfg = load_yaml("universe.yaml")
    s_cfg = load_yaml("strategy.yaml")
    f_cfg = load_yaml("filings.yaml")

    dev_start = str(u_cfg["periods"]["development_start"])
    dev_end = enforce_dev_cutoff(str(u_cfg["periods"]["development_end"])).isoformat()

    proc_dir = REPO_ROOT / "data" / "processed"
    bt_dir = proc_dir / "backtest_dev"
    docs_dir = REPO_ROOT / "docs"
    figs_dir = docs_dir / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)

    # Load strictly development-period frozen datasets
    open_df = pd.read_parquet(proc_dir / "open_prices_dev.parquet")
    close_df = pd.read_parquet(proc_dir / "close_prices_dev.parquet")
    is_ffilled_df = pd.read_parquet(proc_dir / "is_ffilled_dev.parquet")
    tbill_df = pd.read_parquet(proc_dir / "tbill_daily_dev.parquet")
    tbill_daily = tbill_df.iloc[:, 0]
    spy_cal = pd.DatetimeIndex(pd.read_parquet(proc_dir / "spy_calendar.parquet")["date"])
    formation_df = pd.read_parquet(proc_dir / "pairs_formation_dev.parquet")
    scored_filings_df = pd.read_parquet(proc_dir / "edgar_scored_dev.parquet")
    entity_table = load_entity_table_from_audit(docs_dir / "p2_2_clean_audit_tickers.csv")

    assert str(scored_filings_df["filing_date"].max()) <= dev_end
    assert str(scored_filings_df["usable_open_date"].max()) <= dev_end

    wf_cfg = u_cfg["walkforward"]
    windows = generate_walkforward_windows(
        start=dev_start,
        end=dev_end,
        formation_months=int(wf_cfg["formation_months"]),
        trading_months=int(wf_cfg["trading_months"]),
        step_months=int(wf_cfg["step_months"]),
        allow_heldout=False,
    )
    windows_order = [w.label for w in windows]

    # Fixed BH-selected setting (1.5, 0.5, 3.0) per dated 2026-12-15 decision
    fixed_set = s_cfg["rq4_rq5_trade_set"]["fixed_grid_setting_from_bh"]
    cfg_primary = BacktestConfig(
        z_in=float(fixed_set["z_in"]),
        z_out=float(fixed_set["z_out"]),
        z_stop=float(fixed_set["z_stop"]),
        time_stop_mult=float(s_cfg["grid"]["time_stop_half_life_mult"]),
        max_open_pairs=int(s_cfg["sizing"]["max_open_pairs"]),
        slot_weight=float(s_cfg["sizing"]["slot_weight"]),
        cost_bps_per_side=float(s_cfg["execution"]["primary_cost_bps_per_side"]),
        borrow_annual_rate=float(s_cfg["execution"]["borrow_annual_rate"]),
        delisting_scenario="last_price",
        enable_time_stop_reset=True,
        enable_veto_episode_disarm=True,
    )

    if not args.placebo_only:
        # Log pre-P&L Option A veto/placebo design decision in MLflow before running any veto trials
        mlruns_db = (REPO_ROOT / "mlruns" / "mlflow.db").resolve()
        mlflow.set_tracking_uri(f"sqlite:///{mlruns_db.as_posix()}")
        mlflow.set_experiment("whenpairs_dev_module3")
        with mlflow.start_run(run_name="design_decision_2026_12_15_veto_option_a"):
            mlflow.set_tags(
                {
                    "stage": "design_decision",
                    "is_selection_trial": "false",
                    "decision_date": "2026-12-15",
                }
            )
            mlflow.log_params(
                {
                    "veto_reentry_rule": "option_a_episode_disarm",
                    "placebo_reentry_rule": "option_a_episode_disarm",
                    "min_vetoed_count_basis": "distinct_vetoed_episodes_in_dynamic_backtest",
                    "min_vetoed_episodes": int(s_cfg["veto"]["min_vetoed_trades"]),
                    "below_20_verdict": "inconclusive",
                    "below_20_diagnostic_label": UNDERPOWERED_DIAGNOSTIC_LABEL,
                }
            )

    # Run unvetoed base backtests (naive primary for RQ4/RQ5, bh secondary) for cached states
    print("--- Running Base Unvetoed Backtests (naive primary, bh secondary) ---")
    base_naive = run_walkforward_backtest(
        formation_df=formation_df,
        windows=windows,
        rule="naive",
        open_df=open_df,
        close_df=close_df,
        is_ffilled_df=is_ffilled_df,
        tbill_daily=tbill_daily,
        spy_calendar=spy_cal,
        config=cfg_primary,
    )
    base_bh = run_walkforward_backtest(
        formation_df=formation_df,
        windows=windows,
        rule="bh",
        open_df=open_df,
        close_df=close_df,
        is_ffilled_df=is_ffilled_df,
        tbill_daily=tbill_daily,
        spy_calendar=spy_cal,
        config=cfg_primary,
    )
    print(
        f"Base naive: trades={base_naive.summary['n_trades']}, "
        f"stop_outs={base_naive.summary['n_stop_outs']}, "
        f"ann_sharpe={base_naive.summary['ann_sharpe']:.4f}"
    )

    if not args.placebo_only:
        # =========================================================================
        # 1) DESCRIPTIVE EVENT STUDY [-5, +20] (Cluster Bootstrap Resampling Filings)
        # =========================================================================
        print("\n--- Running Event Study [-5, +20] (B = 10,000 filing-cluster resamples) ---")
        es_cfg = f_cfg["event_study"]
        es_obs_df, es_paths_df = build_event_study_panel(
            formation_df=formation_df,
            trades_df=base_naive.trades_df,
            scored_filings_df=scored_filings_df,
            windows=windows,
            close_df=close_df,
            is_ffilled_df=is_ffilled_df,
            entity_table=entity_table,
            spy_calendar=spy_cal,
            rule="naive",
            window_start=int(es_cfg["window_start_day"]),
            window_end=int(es_cfg["window_end_day"]),
            neg_thresh=float(es_cfg["negative_threshold"]),
            pos_thresh=float(es_cfg["positive_threshold"]),
            z_stop=cfg_primary.z_stop,
        )
        es_path_all, es_so_all = bootstrap_event_study(
            es_obs_df,
            es_paths_df,
            scope="all_selected",
            window_start=int(es_cfg["window_start_day"]),
            window_end=int(es_cfg["window_end_day"]),
            n_resamples=int(es_cfg["bootstrap_resamples"]),
            seed=42,
        )
        es_path_open, es_so_open = bootstrap_event_study(
            es_obs_df,
            es_paths_df,
            scope="open_at_filing",
            window_start=int(es_cfg["window_start_day"]),
            window_end=int(es_cfg["window_end_day"]),
            n_resamples=int(es_cfg["bootstrap_resamples"]),
            seed=42,
        )
        es_paths_summary = pd.concat([es_path_all, es_path_open], ignore_index=True)
        es_stopouts_summary = pd.concat([es_so_all, es_so_open], ignore_index=True)

        es_paths_summary.to_csv(docs_dir / "module_6_event_study_paths_dev.csv", index=False)
        es_stopouts_summary.to_csv(docs_dir / "module_6_event_study_stopouts_dev.csv", index=False)
        save_event_study_plot(es_paths_summary, figs_dir / "module_6_event_study.png")

        print("=== EVENT STUDY STOP-OUT RATES (DEV) ===")
        print(es_stopouts_summary.to_string(index=False))

        # =========================================================================
        # 2) RQ4: WALK-FORWARD NESTED LOGISTIC REGRESSION (naive primary + bh secondary)
        # =========================================================================
        print(
            "\n--- Running RQ4 Walk-Forward Stop-Out Model (B = 10,000 window block bootstrap) ---"
        )
        lookback_d = int(s_cfg["veto"]["lookback_trading_days"])
        min_so_rq4 = int(s_cfg["rq4_rq5_trade_set"]["min_filing_linked_stop_outs_rq4"])

        rq4_feat_naive = build_rq4_trade_features(
            trades_df=base_naive.trades_df,
            formation_df=formation_df,
            scored_filings_df=scored_filings_df,
            entity_table=entity_table,
            spy_calendar=spy_cal,
            lookback_trading_days=lookback_d,
        )
        rq4_naive_summary, rq4_naive_oos = run_walkforward_rq4(
            features_df=rq4_feat_naive,
            windows_order=windows_order,
            min_train_windows=2,
            min_filing_stopouts=min_so_rq4,
            n_bootstrap=10000,
            seed=42,
        )

        rq4_feat_bh = build_rq4_trade_features(
            trades_df=base_bh.trades_df,
            formation_df=formation_df,
            scored_filings_df=scored_filings_df,
            entity_table=entity_table,
            spy_calendar=spy_cal,
            lookback_trading_days=lookback_d,
        )
        rq4_bh_summary, _ = run_walkforward_rq4(
            features_df=rq4_feat_bh,
            windows_order=windows_order,
            min_train_windows=2,
            min_filing_stopouts=min_so_rq4,
            n_bootstrap=10000,
            seed=42,
        )

        rq4_payload = {
            "period": "development_only_2010_2021",
            "primary_naive_at_1.5_0.5_3.0": rq4_naive_summary,
            "secondary_bh_at_1.5_0.5_3.0": rq4_bh_summary,
        }
        (docs_dir / "module_6_rq4_dev.json").write_text(
            json.dumps(rq4_payload, indent=2), encoding="utf-8"
        )
        rq4_naive_oos.to_parquet(bt_dir / "rq4_oos_predictions_naive_dev.parquet", index=False)

        print("=== RQ4 DEVELOPMENT SUMMARY (naive primary) ===")
        print(json.dumps(rq4_naive_summary, indent=2))

    # =========================================================================
    # 3) RQ5: ENTRY VETO GRID (5 tau trials logged to MLflow) & MATCHED PLACEBO x1000
    # =========================================================================
    lookback_d = int(s_cfg["veto"]["lookback_trading_days"])
    print("\n--- Running RQ5 Entry Veto Grid (Option A Episode Disarm) ---")
    veto_index = FilingVetoIndex.from_dataframes(
        scored_filings_df=scored_filings_df,
        entity_table=entity_table,
        spy_calendar=spy_cal,
    )
    tau_grid = [float(t) for t in s_cfg["veto"]["tau_grid"]]
    min_vetoed = int(s_cfg["veto"]["min_vetoed_trades"])
    log_ml = not args.placebo_only

    veto_grid_naive, veto_res_naive, veto_dec_naive = run_veto_tau_grid(
        formation_df=formation_df,
        windows=windows,
        rule="naive",
        open_df=open_df,
        close_df=close_df,
        is_ffilled_df=is_ffilled_df,
        tbill_daily=tbill_daily,
        spy_calendar=spy_cal,
        config=cfg_primary,
        veto_index=veto_index,
        tau_grid=tau_grid,
        lookback_trading_days=lookback_d,
        min_vetoed_episodes=min_vetoed,
        log_to_mlflow=log_ml,
    )
    veto_grid_bh, _veto_res_bh, veto_dec_bh = run_veto_tau_grid(
        formation_df=formation_df,
        windows=windows,
        rule="bh",
        open_df=open_df,
        close_df=close_df,
        is_ffilled_df=is_ffilled_df,
        tbill_daily=tbill_daily,
        spy_calendar=spy_cal,
        config=cfg_primary,
        veto_index=veto_index,
        tau_grid=tau_grid,
        lookback_trading_days=lookback_d,
        min_vetoed_episodes=min_vetoed,
        log_to_mlflow=log_ml,
    )

    veto_grid_all = pd.concat([veto_grid_naive, veto_grid_bh], ignore_index=True)
    veto_grid_all.to_csv(docs_dir / "module_6_veto_grid_dev.csv", index=False)

    print("=== RQ5 VETO GRID (DEV, OPTION A EPISODE DISARM) ===")
    print(veto_grid_naive.to_string(index=False))
    print("Veto decision (naive):", json.dumps(veto_dec_naive, indent=2))

    # Count cumulative selection trials in MLflow (72 prior + 5 naive veto tau trials = 77)
    mlruns_db = (REPO_ROOT / "mlruns" / "mlflow.db").resolve()
    mlflow.set_tracking_uri(f"sqlite:///{mlruns_db.as_posix()}")
    exp = mlflow.get_experiment_by_name("whenpairs_dev_module3")
    assert exp is not None
    all_runs = mlflow.search_runs(experiment_ids=[exp.experiment_id])
    total_sel_trials = int((all_runs["tags.is_selection_trial"] == "true").sum())

    # Run 1,000-rep matched placebo on winning tau (or tau=-0.1 if underpowered diagnostic)
    underpowered = bool(veto_dec_naive["underpowered_below_20_gate"])
    target_tau = float(veto_dec_naive["diagnostic_tau_if_underpowered"])
    target_veto_res = veto_res_naive[target_tau]

    n_workers = default_placebo_workers()
    print(
        f"\n--- Running RQ5 Matched Placebo (1,000 reps, {n_workers} workers) at tau={target_tau} "
        f"[underpowered={underpowered}] ---"
    )
    placebo_summary, placebo_df = run_matched_placebo(
        base_result=base_naive,
        veto_result=target_veto_res,
        formation_df=formation_df,
        windows=windows,
        rule="naive",
        open_df=open_df,
        close_df=close_df,
        is_ffilled_df=is_ffilled_df,
        tbill_daily=tbill_daily,
        spy_calendar=spy_cal,
        config=cfg_primary,
        n_reps=int(s_cfg["veto"]["placebo_repetitions"]),
        bootstrap_resamples=int(s_cfg["evaluation"]["bootstrap_resamples"]),
        bootstrap_block_len=int(s_cfg["evaluation"]["bootstrap_block_len"]),
        seed=42,
        underpowered_below_20_gate=underpowered,
        n_workers=n_workers,
    )
    placebo_summary["period"] = "development_only_2010_2021"
    placebo_summary["evaluated_tau"] = target_tau
    placebo_summary["veto_grid_decision"] = veto_dec_naive
    placebo_summary["secondary_bh_decision"] = veto_dec_bh
    placebo_summary["cumulative_selection_trials_in_mlflow"] = total_sel_trials

    (docs_dir / "module_6_placebo_dev.json").write_text(
        json.dumps(placebo_summary, indent=2), encoding="utf-8"
    )
    placebo_df.to_csv(docs_dir / "module_6_placebo_reps_dev.csv", index=False)

    # Save veto equity curve & vetoed episodes for dashboard Tab 3 ("Base vs veto vs placebo")
    target_veto_res.daily_df.to_parquet(bt_dir / "daily_veto_naive_dev.parquet", index=False)
    target_veto_res.trades_df.to_parquet(bt_dir / "trades_veto_naive_dev.parquet", index=False)
    target_veto_res.vetoed_signals_df.to_parquet(
        bt_dir / "vetoed_episodes_naive_dev.parquet", index=False
    )

    if not placebo_df.empty:
        save_placebo_distribution_plot(
            placebo_df, placebo_summary, figs_dir / "module_6_placebo_dist.png"
        )

    print("\n=== RQ5 MATCHED PLACEBO SUMMARY (DEV) ===")
    print(json.dumps(placebo_summary, indent=2))


if __name__ == "__main__":
    main()
