"""Run Module 3 development walk-forward backtest: 36-trial MLflow grid + sensitivities.

Outputs:
- mlruns/ (git-ignored): 36 selection trials (is_selection_trial=true) + 7 sensitivity runs
  (is_selection_trial=false).
- data/processed/backtest_dev/ (git-ignored): daily equity & trade ledgers for winning setting
  across naive, bh, and by.
- docs/module_3_grid_results.csv (git-tracked): full 36-row grid table (12 settings x 3 rules).
- docs/module_3_primary_decision.json (git-tracked): pre-registered BH->naive fallback check,
  winning parameters, MLflow selection trial count N, and max single-stock exposure diagnostic.
- docs/module_3_cost_sensitivity.csv & docs/module_3_delisting_sensitivity.csv (git-tracked).
"""

from __future__ import annotations

import json

import pandas as pd

from whenpairs.backtest.walkforward import run_dev_grid_and_sensitivities
from whenpairs.config import REPO_ROOT, enforce_dev_cutoff, load_yaml
from whenpairs.data.calendar import generate_walkforward_windows


def main() -> None:
    u_cfg = load_yaml("universe.yaml")
    dev_start = str(u_cfg["periods"]["development_start"])
    dev_end = enforce_dev_cutoff(str(u_cfg["periods"]["development_end"])).isoformat()

    proc_dir = REPO_ROOT / "data" / "processed"
    spy_cal = pd.DatetimeIndex(pd.read_parquet(proc_dir / "spy_calendar.parquet")["date"])
    open_df = pd.read_parquet(proc_dir / "open_prices_dev.parquet")
    close_df = pd.read_parquet(proc_dir / "close_prices_dev.parquet")
    is_ff_df = pd.read_parquet(proc_dir / "is_ffilled_dev.parquet")
    tbill_df = pd.read_parquet(proc_dir / "tbill_daily_dev.parquet")
    tbill_s = tbill_df.iloc[:, 0]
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

    out = run_dev_grid_and_sensitivities(
        formation_df=formation_df,
        windows=windows,
        open_df=open_df,
        close_df=close_df,
        is_ffilled_df=is_ff_df,
        tbill_daily=tbill_s,
        spy_calendar=spy_cal,
    )

    # Save git-tracked summary tables under docs/
    docs_dir = REPO_ROOT / "docs"
    out["grid_df"].to_csv(docs_dir / "module_3_grid_results.csv", index=False)
    out["rule_comparison_df"].to_csv(docs_dir / "module_3_rule_comparison.csv", index=False)
    out["cost_sensitivity_df"].to_csv(docs_dir / "module_3_cost_sensitivity.csv", index=False)
    out["delisting_sensitivity_df"].to_csv(
        docs_dir / "module_3_delisting_sensitivity.csv", index=False
    )

    winner_res = out["winner_result"]
    decision_payload = {
        **out["decision"],
        "winner_max_single_stock_abs_net_exp": float(
            winner_res.summary["max_single_stock_abs_net_exp"]
        ),
        "winner_n_stop_outs": int(winner_res.summary["n_stop_outs"]),
        "winner_stop_out_rate": float(winner_res.summary["stop_out_rate"]),
        "winner_n_delistings": int(winner_res.summary["n_delistings"]),
        "winner_exit_reason_counts": winner_res.trades_df["exit_reason"].value_counts().to_dict()
        if not winner_res.trades_df.empty
        else {},
        "bh_trade_counts_by_setting": out["grid_df"][out["grid_df"]["rule"] == "bh"][
            ["z_in", "z_out", "z_stop", "n_trades", "ann_sharpe"]
        ].to_dict(orient="records"),
    }
    (docs_dir / "module_3_primary_decision.json").write_text(
        json.dumps(decision_payload, indent=2), encoding="utf-8"
    )

    # Save full git-ignored daily & trade ledgers for downstream Modules 4-6 & Streamlit dashboard
    bt_dir = proc_dir / "backtest_dev"
    bt_dir.mkdir(parents=True, exist_ok=True)
    for rule_name, r_obj in out["rule_results_at_winner"].items():
        r_obj.daily_df.to_parquet(bt_dir / f"daily_{rule_name}.parquet", index=False)
        r_obj.trades_df.to_parquet(bt_dir / f"trades_{rule_name}.parquet", index=False)

    print("=== PRIMARY RULE & GRID SELECTION DECISION ===")
    print(json.dumps(out["decision"], indent=2))
    print("\n=== BH TRADE COUNTS ACROSS ALL 12 SETTINGS ===")
    print(
        out["grid_df"][out["grid_df"]["rule"] == "bh"][
            [
                "z_in",
                "z_out",
                "z_stop",
                "n_trades",
                "n_stop_outs",
                "ann_sharpe",
                "cagr",
                "max_drawdown",
                "ann_turnover",
            ]
        ].to_string(index=False)
    )
    print("\n=== RULE COMPARISON AT WINNING SETTING ===")
    print(
        out["rule_comparison_df"][
            [
                "rule",
                "n_trades",
                "n_stop_outs",
                "ann_sharpe",
                "cagr",
                "max_drawdown",
                "ann_turnover",
                "zero_pair_windows",
                "max_single_stock_abs_net_exp",
            ]
        ].to_string(index=False)
    )
    print("\n=== COST SENSITIVITY (WINNING RULE & SETTING) ===")
    print(out["cost_sensitivity_df"].to_string(index=False))
    print("\n=== DELISTING SENSITIVITY (WINNING RULE & SETTING) ===")
    print(out["delisting_sensitivity_df"].to_string(index=False))


if __name__ == "__main__":
    main()
