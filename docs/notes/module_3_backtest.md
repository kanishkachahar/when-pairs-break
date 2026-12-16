*Written before the held-out run; held-out results are in README §2.1.*

# Module 3 Note: Walk-Forward Backtest Engine (`src/whenpairs/backtest/`)

## 1. What This Module Does
Module 3 simulates walk-forward pairs trading across the 22 non-overlapping 6-month trading windows (`2011-01-03` to `2021-12-31`, `2,769` trading days) using the frozen Manifest v1.1 development prices, `fred_DTB3` daily T-bill returns, and Module 2 formation outputs (`data/processed/pairs_formation_dev.parquet`).

- **`signals.py`**: Computes trading-window spreads and z-scores strictly from frozen formation moments (`PairSpec`, `compute_trading_zscores`), enforces `signal_allowed = (~is_ffilled_a) & (~is_ffilled_b) & real_a & real_b`, and evaluates close-of-day entry/exit rules (`evaluate_entry_signal`, `evaluate_exit_signal`).
- **`engine.py`**: Simulates one 6-month trading window (`run_window_backtest`) with strict next-open fills, fixed-slot sizing (`1/20` of equity per slot; idle cash earns `fred_DTB3`), `10 bps/side` primary execution costs, `1%` annual short borrow (`0.01/252` daily on short leg notional), stop-loss lockout for the remainder of the window, post-`EXIT_TIME_STOP` disarm/reset rule, halt-vs-delisting separation, one-sided adverse delisting stress bounds, independent shared-leg slots with max single-stock net exposure tracking, and an `entry_veto_fn` hook for Module 5 (`veto/`).
- **`walkforward.py`**: Chains all 22 windows (`run_walkforward_backtest`), executes all **36 grid selection trials** (`12` parameter settings $\times$ `3` selection rules) logged in local MLflow (`mlruns/mlflow.db`, tagged `is_selection_trial=true`), tracks cumulative selection trials across engine versions (**`N = 72`** = `36` superseded pre-fix + `36` post-fix), evaluates the pre-registered BH $\to$ naive primary-rule fallback (`select_primary_rule_and_grid_winner`), and runs cost (`0, 5, 10, 20` bps/side) and delisting (`last_price, -30%, -100%`) sensitivities on the winning setting (tagged `is_selection_trial=false`).

---

## 2. Exact Accounting, Execution & Governance Rules

1. **Next-Open Execution & Forward-Fill Ban:**
   - Signals are evaluated strictly at day $t$ close (only when both legs have real, positive, non-forward-filled closes) and execute at day $t+1$ open (only when both legs have real, positive, non-forward-filled opens).
   - No signal, no reset, and no fill ever occur on a forward-filled (`is_ffilled == True`) or halted (`NaN`) day.
2. **Fixed-Slot Sizing, Costs, Borrow & Cash:**
   - Opening a pair deploys gross notional $N_0 = 0.05 \cdot E_{\text{open}}$ across leg A ($+d \cdot w_A N_0$) and leg B ($+d \cdot w_B N_0$), with $|w_A| + |w_B| = 1$ and $d \in \{+1, -1\}$.
   - Entry and exit each incur $(c / 10{,}000) \cdot \text{gross notional}$ ($c = 10$ bps primary).
   - Daily short borrow $(0.01 / 252) \cdot |\text{short leg market value}|$ is accrued on every held session (zero borrow on exit day because the short is covered at open).
   - Idle cash $\max(0, E_{\text{session\_start}} - \text{active\_gross\_open})$ earns `fred_DTB3` daily return $r_{f,t}$. Zero-pair windows earn exact compounded T-bill return.
   - Daily mark-to-market trade PnLs telescope identically to closed trade open-to-open net PnLs ($\sum_t \text{daily\_trade\_pnl}_t = \sum_k \text{trade\_net\_pnl}_k$ verified to `1e-12`).
3. **Stop-Loss Lockout, Time-Stop Disarm/Reset & RQ4 Outcome Definition:**
   - **Stop-loss lockout:** After `EXIT_STOP_LOSS` ($|z_t| \ge z_{\text{stop}}$), the pair is **locked out for the remainder of that 6-month trading window**.
   - **Post-`EXIT_TIME_STOP` disarm/reset (`v1.1_time_stop_reset`, applied identically to `naive`, `bh`, `by`):** After `EXIT_TIME_STOP`, the pair is **disarmed until the spread resets** on a real (non-forward-filled) close day — meaning either $|z_t| \le z_{\text{out}}$ OR $z_t$ changes sign versus the stopped trade's `entry_z` ($z_t \cdot z_{\text{entry}} < 0$). Only once reset can a new entry trigger. This eliminates the pre-fix mechanics bug where one persistent divergence (e.g., `CMS/XEL` in `W03`) churned into 8 consecutive artificial trades.
   - **RQ4 `"stop-out"` definition:** Strictly `exit_reason == "EXIT_STOP_LOSS"` (`is_stop_out == True` in `trades_df`). `EXIT_TIME_STOP`, `EXIT_WINDOW_END`, `EXIT_MEAN_REVERT`, and `EXIT_DELISTED` are recorded separately and are **never** counted as stop-outs.
4. **Halt vs. Delisting & One-Sided Adverse Delisting Scenarios:**
   - An open leg with `NaN` close is treated as a **permanent delisting** if and only if the date is strictly after that ticker's last real observation in the frozen data (`date > last_real_obs_date[ticker]`).
   - An **interior `NaN` gap** (trading halt $> 5$ days) is **not** a delisting: the position is held with zero haircut, marked at its last real price, generates no signals or fills while halted, continues counting trading days toward the time stop, and resumes cleanly (executing any queued exit) at the first real open after the halt.
   - **Adverse delisting scenarios (`last_price`, `-0.30`, `-1.00`):** Per the spec (*"$-30\%$ and $-100\%$ of that leg's value"*), the scenarios are deliberately **one-sided worst-case stress bounds** rather than price-only haircuts, because missing exits include takeovers (bad for **short** legs) as well as distress delistings (bad for **long** legs):
     - `last_price`: close delisted leg at its last real close (extra delisting loss $= 0$).
     - `-0.30` / `-1.00`: close delisted leg at its last real close and book an adverse loss of $0.30 \cdot |V_{\text{last}}|$ or $1.00 \cdot |V_{\text{last}}|$ **whether the delisted leg is long or short**.
   - **Important survivorship limitation:** Because Yahoo Finance deletes entire delisted series rather than truncating them, there are **`0` empirical delistings** in the development backtest. Consequently, **the delisting scenarios do not bound survivorship bias from tickers missing entirely**; that limitation is reported separately via the per-sector coverage tables (`Utilities 13.69%`, `Financials_Banks 14.57%`, `Consumer_Staples 17.30%`) and the dropped `Energy` survivorship case study (`36.36%` ticker / `59.37%` pair missing).
5. **Pre-Registered Primary-Rule Fallback (Exact Spec Wording):**
   > *"Primary selection rule: BH, specified in advance. Naive and BY are reported for RQ2. If BH gives fewer than 50 trades over the development period, the primary rule switches to naive. Log that decision before the freeze."*
   > *"Grid selection: the setting with the highest development Sharpe at 10 bp per side and 1% annual borrow, with at least 50 trades. Tie-break: lower turnover."*
   Operationalized directly in `select_primary_rule_and_grid_winner`: if at least one of the 12 BH grid settings achieves $\ge 50$ development trades, BH stays primary and selects its highest-Sharpe qualifying setting; otherwise primary switches to `naive`.
6. **MLflow Trial Accounting (`N = 72` for Deflated Sharpe Ratio):**
   - Pre-fix `v1.0` run (`36` grid trials, archived in `docs/superseded/module_3_pre_timestop_reset/`) and post-fix `v1.1_time_stop_reset` run (`36` grid trials) are **both** retained in `mlruns/mlflow.db` with tag `is_selection_trial=true`, giving **`N = 72`** honest cumulative selection trials for the Deflated Sharpe Ratio.
   - Cost (`4`) and delisting (`3`) sensitivity runs on the winning setting are logged with tag `is_selection_trial=false` and do not increment $N$.

---

## 3. Empirical Development Results (`2011-01-03` to `2021-12-31`, `v1.1_time_stop_reset`)

Saved artifacts: [module_3_grid_results.csv](../module_3_grid_results.csv), [module_3_primary_decision.json](../module_3_primary_decision.json), [module_3_rule_comparison.csv](../module_3_rule_comparison.csv), [module_3_cost_sensitivity.csv](../module_3_cost_sensitivity.csv), [module_3_delisting_sensitivity.csv](../module_3_delisting_sensitivity.csv). Superseded pre-fix tables archived in `docs/superseded/module_3_pre_timestop_reset/`.

- **Primary-rule decision (pre-freeze):** `2` of `12` BH grid settings achieved $\ge 50$ trades (`z_in=1.5, z_out=0.5, z_stop=3.0` with `54` trades; `z_in=1.5, z_out=0.5, z_stop=4.0` with `62` trades), so **`fallback_triggered = false`** and **`bh` remains primary**.
- **Winning setting:** **`bh`, `z_in = 1.5, z_out = 0.5, z_stop = 3.0`** — `54` trades (`27` `EXIT_TIME_STOP`, `17` `EXIT_MEAN_REVERT`, `10` `EXIT_STOP_LOSS` / `18.5%` stop-out rate, `0` `EXIT_WINDOW_END`, `0` `EXIT_DELISTED`), `ann_sharpe = -0.185` (`daily_sharpe = -0.01163`), `CAGR = +0.51%`, `max_dd = -0.42%`, `ann_turnover = 0.49×`, `max_single_stock_abs_net_exp = 9.80%`, `11` zero-pair windows, cumulative MLflow `N = 72`.
- **Rule comparison at `(1.5, 0.5, 3.0)`:**
  - `naive`: `2,065` trades (`850` time stop, `590` mean revert, `571` stop-loss / `27.7%`, `54` window-end), `ann_sharpe = -0.916`, `CAGR = -1.13%`, `max_dd = -12.72%`, `turnover = 18.86×`, `max_single_stock_net_exp = 34.17%`.
  - `bh`: `54` trades (`27` time stop, `17` mean revert, `10` stop-loss / `18.5%`), `ann_sharpe = -0.185`, `CAGR = +0.51%`, `max_dd = -0.42%`, `turnover = 0.49×`, `max_single_stock_net_exp = 9.80%`.
  - `by`: `19` trades (`9` mean revert, `9` time stop, `1` stop-loss / `5.3%`), `ann_sharpe = +0.474`, `CAGR = +0.56%`, `max_dd = -0.14%`, `turnover = 0.17×`, `max_single_stock_net_exp = 6.02%`.
- **Cost sensitivity on `bh (1.5, 0.5, 3.0)`:** `0 bps` → Sharpe `+0.191` (`CAGR +0.56%`); `5 bps` → `+0.003` (`+0.54%`); `10 bps` → `-0.185` (`+0.51%`); `20 bps` → `-0.552` (`+0.46%`).
- **Delisting sensitivity on `bh (1.5, 0.5, 3.0)`:** `0` empirical delistings across `last_price`, `-30%`, and `-100%` (identical Sharpe `-0.185`, end equity `1.057654`); synthetic long/short adverse loss tests pass in `tests/test_backtest_engine.py`.

---

## 4. Changelog Entry: Time-Stop Churn Bug Fix (`v1.0` $\to$ `v1.1_time_stop_reset`)
- **Bug found:** In the initial Module 3 run, `EXIT_TIME_STOP` had no reset requirement, allowing persistent divergences (notably `CMS/XEL` in `W03_201101_201112`) to exit on day 7 open and immediately re-enter the same un-reverted spread the next morning up to 8 consecutive times.
- **Fix applied:** Added `time_stop_disarmed` state in `engine.py` disarming any pair after `EXIT_TIME_STOP` until a real close day satisfies $|z_t| \le z_{\text{out}}$ or $z_t \cdot z_{\text{entry}} < 0$, applied identically to `naive`, `bh`, and `by`, covered by `test_time_stop_disarm_prevents_cms_xel_churn_and_resets_on_reversion_or_sign_flip`.
- **Audit trail:** Pre-fix 36-trial results preserved under `docs/superseded/module_3_pre_timestop_reset/`; all `72` selection trials (`36 + 36`) retained in `mlruns/mlflow.db` for DSR.
