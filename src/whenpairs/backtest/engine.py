"""Fixed-slot pairs backtest engine with next-open fills, halt/delisting rules, and veto hook."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from whenpairs.backtest.signals import (
    PairSpec,
    SignalAction,
    compute_zscore_value,
    evaluate_entry_signal,
    evaluate_exit_signal,
)
from whenpairs.data.calendar import WalkForwardWindow

# Optional entry veto hook: (pair, signal_date) -> True to veto entry, False to allow
EntryVetoFn = Callable[[PairSpec, pd.Timestamp], bool]


@dataclass(frozen=True)
class BacktestConfig:
    """Strategy and execution parameters for one backtest run."""

    z_in: float = 2.0
    z_out: float = 0.0
    z_stop: float = 3.0
    time_stop_mult: float = 2.0
    max_open_pairs: int = 20
    slot_weight: float = 0.05
    cost_bps_per_side: float = 10.0
    borrow_annual_rate: float = 0.01
    delisting_scenario: str = "last_price"  # "last_price", "-0.30", "-1.00"
    enable_time_stop_reset: bool = True  # False replays superseded v1.0 mechanics for trial audit
    enable_veto_episode_disarm: bool = True  # Option A: disarm vetoed pair until spread resets

    def delisting_adverse_fraction(self) -> float:
        """Return non-negative adverse loss fraction applied to delisted leg |value|."""
        s = str(self.delisting_scenario).strip()
        if s == "last_price":
            return 0.0
        if s in {"-0.30", "-0.3", "-30%"}:
            return 0.30
        if s in {"-1.00", "-1.0", "-1", "-100%"}:
            return 1.00
        raise ValueError(
            f"Unsupported delisting_scenario '{self.delisting_scenario}'. "
            "Expected 'last_price', '-0.30', or '-1.00'."
        )


@dataclass
class _OpenPosition:
    """Mutable live position state for one active pair slot."""

    pair: PairSpec
    direction: int  # +1 long spread (+w_A, +w_B), -1 short spread (-w_A, -w_B)
    signal_date: pd.Timestamp
    entry_date: pd.Timestamp
    entry_z: float
    entry_open_a: float
    entry_open_b: float
    shares_a: float
    shares_b: float
    last_mark_a: float
    last_mark_b: float
    entry_gross_notional: float
    holding_days: int = 0
    cum_gross_pnl: float = 0.0
    cum_costs: float = 0.0
    cum_borrow: float = 0.0
    pending_exit: SignalAction | None = None
    pending_exit_signal_date: pd.Timestamp | None = None
    pending_exit_z: float = float("nan")
    had_interior_halt: bool = False


@dataclass(frozen=True)
class _PendingEntry:
    """Queued entry order generated at close t for execution at open t+1."""

    pair: PairSpec
    direction: int
    signal_date: pd.Timestamp
    signal_z: float


@dataclass
class BacktestResult:
    """Outputs of a single-window or multi-window walk-forward backtest."""

    daily_df: pd.DataFrame
    trades_df: pd.DataFrame
    vetoed_signals_df: pd.DataFrame
    summary: dict[str, Any] = field(default_factory=dict)


def compute_last_real_obs_dates(
    close_df: pd.DataFrame,
    is_ffilled_df: pd.DataFrame,
) -> dict[str, pd.Timestamp]:
    """Return the last real (non-forward-filled, positive) observation date per ticker."""
    last_dates: dict[str, pd.Timestamp] = {}
    for col in close_df.columns:
        c = close_df[col]
        ff = (
            is_ffilled_df[col].reindex(close_df.index).fillna(False).astype(bool)
            if col in is_ffilled_df.columns
            else pd.Series(False, index=close_df.index, dtype=bool)
        )
        real_mask = (~ff) & c.notna() & (c > 0.0)
        if bool(real_mask.any()):
            last_dates[str(col)] = pd.Timestamp(close_df.index[real_mask].max())
    return last_dates


def _is_real_price(val: float, is_ff: bool) -> bool:
    return (not is_ff) and bool(np.isfinite(val)) and (val > 0.0)


def _lookup_val(df: pd.DataFrame, dt: pd.Timestamp, col: str) -> float:
    if col not in df.columns or dt not in df.index:
        return float("nan")
    return float(df.at[dt, col])


def _lookup_ff(df: pd.DataFrame, dt: pd.Timestamp, col: str) -> bool:
    if col not in df.columns or dt not in df.index:
        return False
    val = df.at[dt, col]
    return bool(val) if pd.notna(val) else False


def run_window_backtest(
    pairs: list[PairSpec],
    window: WalkForwardWindow,
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    is_ffilled_df: pd.DataFrame,
    tbill_daily: pd.Series,
    spy_calendar: pd.DatetimeIndex,
    config: BacktestConfig,
    start_equity: float = 1.0,
    last_real_obs_dates: dict[str, pd.Timestamp] | None = None,
    entry_veto_fn: EntryVetoFn | None = None,
) -> BacktestResult:
    """Simulate one 6-month walk-forward trading window with strict next-open execution.

    Key guarantees:
    - Zero signals and zero fills on any forward-filled (``is_ffilled == True``) or halted day.
    - Halt vs. delisting: an open leg with NaN close is a delisting ONLY when
      ``date > last_real_obs_dates[ticker]``; an interior halt (>5d NaN) is held with no haircut,
      marked at its last real price, keeps counting trading days toward the time stop, and
      resumes cleanly at the first real open after the halt.
    - Adverse delisting scenarios (``-0.30`` / ``-1.00``): book a one-sided worst-case loss equal
      to ``30%`` / ``100%`` of the delisted leg's absolute value at its last real close, regardless
      of whether the delisted leg is long or short.
    - Stop-loss lockout: after ``EXIT_STOP_LOSS``, the pair is locked out for the rest of the
      trading window.
    - RQ4 stop-out flag: ``is_stop_out == True`` strictly for ``EXIT_STOP_LOSS`` only.
    - Exact accounting: daily equity change equals sum of daily trade PnL + idle cash T-bill
      income; closed trade net PnLs reconcile to daily trade PnL to floating-point precision.
    """
    trade_dates = spy_calendar[
        (spy_calendar >= window.trade_start) & (spy_calendar <= window.trade_end)
    ]
    n_days = len(trade_dates)
    if n_days == 0:
        return BacktestResult(
            daily_df=pd.DataFrame(),
            trades_df=pd.DataFrame(),
            vetoed_signals_df=pd.DataFrame(),
            summary={
                "window": window.label,
                "n_days": 0,
                "n_trades": 0,
                "end_equity": start_equity,
            },
        )

    last_real_map = (
        last_real_obs_dates
        if last_real_obs_dates is not None
        else compute_last_real_obs_dates(close_df, is_ffilled_df)
    )
    adverse_frac = config.delisting_adverse_fraction()
    cost_rate = config.cost_bps_per_side / 10_000.0
    daily_borrow_rate = config.borrow_annual_rate / 252.0

    # Zero-pair window fast path: 100% idle cash accruing T-bill
    if not pairs:
        equity = float(start_equity)
        daily_rows: list[dict[str, Any]] = []
        for dt in trade_dates:
            rf = float(tbill_daily.get(dt, 0.0)) if dt in tbill_daily.index else 0.0
            if not np.isfinite(rf):
                rf = 0.0
            cash_inc = equity * rf
            new_eq = equity + cash_inc
            ret = (new_eq / equity - 1.0) if equity > 0.0 else 0.0
            daily_rows.append(
                {
                    "date": dt,
                    "window": window.label,
                    "equity": new_eq,
                    "daily_return": ret,
                    "tbill_return": rf,
                    "excess_return": ret - rf,
                    "n_open_pairs": 0,
                    "gross_exposure": 0.0,
                    "idle_cash_weight": 1.0,
                    "turnover": 0.0,
                    "daily_trade_pnl": 0.0,
                    "daily_costs": 0.0,
                    "daily_borrow": 0.0,
                    "daily_delisting_loss": 0.0,
                    "daily_cash_income": cash_inc,
                    "max_single_stock_abs_net_exp": 0.0,
                }
            )
            equity = new_eq
        return BacktestResult(
            daily_df=pd.DataFrame(daily_rows),
            trades_df=_empty_trades_df(),
            vetoed_signals_df=_empty_vetoed_df(),
            summary={
                "window": window.label,
                "n_days": n_days,
                "n_pairs_eligible": 0,
                "n_trades": 0,
                "n_stop_outs": 0,
                "n_delistings": 0,
                "n_vetoed": 0,
                "n_vetoed_signal_days": 0,
                "zero_pair_window": True,
                "start_equity": float(start_equity),
                "end_equity": equity,
                "max_single_stock_abs_net_exp": 0.0,
            },
        )

    # Pre-extract 1D NumPy arrays aligned to trade_dates for O(1) bit-exact lookups
    used_tickers = sorted({p.price_ticker_a for p in pairs} | {p.price_ticker_b for p in pairs})
    open_arrs: dict[str, np.ndarray] = {}
    close_arrs: dict[str, np.ndarray] = {}
    ff_arrs: dict[str, np.ndarray] = {}
    nan_vec = np.full(n_days, np.nan, dtype=np.float64)
    false_vec = np.zeros(n_days, dtype=bool)
    for tk in used_tickers:
        open_arrs[tk] = (
            open_df[tk].reindex(trade_dates).to_numpy(dtype=np.float64)
            if tk in open_df.columns
            else nan_vec
        )
        close_arrs[tk] = (
            close_df[tk].reindex(trade_dates).to_numpy(dtype=np.float64)
            if tk in close_df.columns
            else nan_vec
        )
        ff_arrs[tk] = (
            is_ffilled_df[tk].reindex(trade_dates).fillna(False).to_numpy(dtype=bool)
            if tk in is_ffilled_df.columns
            else false_vec
        )
    tbill_arr = tbill_daily.reindex(trade_dates).fillna(0.0).to_numpy(dtype=np.float64)

    equity = float(start_equity)
    open_positions: dict[str, _OpenPosition] = {}
    locked_out_pairs: set[str] = set()
    # Maps pair_id -> entry_z of the position that exited via EXIT_TIME_STOP.
    # Disarmed until a real close has |z| <= z_out or z changes sign vs entry_z.
    time_stop_disarmed: dict[str, float] = {}
    # Maps pair_id -> signal_z of an entry blocked by entry_veto_fn (Option A episode disarm).
    # Disarmed until a real close has |z| <= z_out or z changes sign vs blocked signal_z.
    veto_disarmed: dict[str, float] = {}
    vetoed_signal_days_count = 0
    pending_entries: list[_PendingEntry] = []

    daily_rows = []
    trade_rows: list[dict[str, Any]] = []
    vetoed_rows: list[dict[str, Any]] = []

    def _record_closed_trade(
        pos: _OpenPosition,
        exit_date: pd.Timestamp,
        exit_reason: SignalAction,
        exit_price_a: float,
        exit_price_b: float,
        exit_z: float,
        delist_loss: float = 0.0,
        delisted_leg: str = "",
    ) -> None:
        net_pnl = pos.cum_gross_pnl - pos.cum_costs - pos.cum_borrow - delist_loss
        ret_on_notional = (
            net_pnl / pos.entry_gross_notional if pos.entry_gross_notional > 0.0 else 0.0
        )
        trade_rows.append(
            {
                "window": window.label,
                "sector": pos.pair.sector,
                "pair": pos.pair.pair,
                "entity_a": pos.pair.entity_a,
                "entity_b": pos.pair.entity_b,
                "direction": pos.direction,
                "signal_date": pos.signal_date,
                "entry_date": pos.entry_date,
                "exit_signal_date": pos.pending_exit_signal_date
                if pos.pending_exit_signal_date is not None
                else exit_date,
                "exit_date": exit_date,
                "exit_reason": str(exit_reason.value),
                "is_stop_out": bool(exit_reason == SignalAction.EXIT_STOP_LOSS),
                "holding_days": int(pos.holding_days),
                "half_life_days": float(pos.pair.half_life_days),
                "beta": float(pos.pair.beta),
                "entry_z": float(pos.entry_z),
                "exit_z": float(exit_z),
                "entry_open_a": float(pos.entry_open_a),
                "entry_open_b": float(pos.entry_open_b),
                "exit_price_a": float(exit_price_a),
                "exit_price_b": float(exit_price_b),
                "entry_gross_notional": float(pos.entry_gross_notional),
                "gross_pnl": float(pos.cum_gross_pnl),
                "costs": float(pos.cum_costs),
                "borrow": float(pos.cum_borrow),
                "delisting_loss": float(delist_loss),
                "delisted_leg": delisted_leg,
                "had_interior_halt": bool(pos.had_interior_halt),
                "net_pnl": float(net_pnl),
                "return_on_slot": float(ret_on_notional),
            }
        )

    for day_idx, dt in enumerate(trade_dates):
        prev_equity = equity
        day_trade_pnl = 0.0
        day_costs = 0.0
        day_borrow = 0.0
        day_delist_loss = 0.0
        day_traded_notional = 0.0

        # ------------------------------------------------------------------
        # PHASE 1: OPEN — delistings, pending exits, then pending entries
        # ------------------------------------------------------------------
        # 1a) Check permanent delistings on open positions
        to_remove: list[str] = []
        for pid, pos in open_positions.items():
            tka, tkb = pos.pair.price_ticker_a, pos.pair.price_ticker_b
            ca, ffa = float(close_arrs[tka][day_idx]), bool(ff_arrs[tka][day_idx])
            cb, ffb = float(close_arrs[tkb][day_idx]), bool(ff_arrs[tkb][day_idx])
            oa = float(open_arrs[tka][day_idx])
            ob = float(open_arrs[tkb][day_idx])

            last_a = last_real_map.get(tka)
            last_b = last_real_map.get(tkb)
            delist_a = (not _is_real_price(ca, ffa)) and (last_a is None or dt > last_a)
            delist_b = (not _is_real_price(cb, ffb)) and (last_b is None or dt > last_b)

            if delist_a or delist_b:
                # Adverse-to-position worst-case loss on delisted leg(s)
                d_loss = 0.0
                d_legs: list[str] = []
                if delist_a:
                    exit_a = pos.last_mark_a
                    d_loss += adverse_frac * abs(pos.shares_a * pos.last_mark_a)
                    d_legs.append(pos.pair.entity_a)
                else:
                    exit_a = oa if _is_real_price(oa, ffa) else pos.last_mark_a

                if delist_b:
                    exit_b = pos.last_mark_b
                    d_loss += adverse_frac * abs(pos.shares_b * pos.last_mark_b)
                    d_legs.append(pos.pair.entity_b)
                else:
                    exit_b = ob if _is_real_price(ob, ffb) else pos.last_mark_b

                overnight = pos.shares_a * (exit_a - pos.last_mark_a) + pos.shares_b * (
                    exit_b - pos.last_mark_b
                )
                exit_gross = abs(pos.shares_a * exit_a) + abs(pos.shares_b * exit_b)
                exit_cost = cost_rate * exit_gross

                pos.cum_gross_pnl += overnight
                pos.cum_costs += exit_cost
                day_trade_pnl += overnight - exit_cost - d_loss
                day_costs += exit_cost
                day_delist_loss += d_loss
                day_traded_notional += exit_gross

                _record_closed_trade(
                    pos=pos,
                    exit_date=dt,
                    exit_reason=SignalAction.EXIT_DELISTED,
                    exit_price_a=exit_a,
                    exit_price_b=exit_b,
                    exit_z=float("nan"),
                    delist_loss=d_loss,
                    delisted_leg=",".join(d_legs),
                )
                to_remove.append(pid)

        for pid in to_remove:
            del open_positions[pid]

        # 1b) Execute pending exits at OPEN (strictly on real non-ffilled opens)
        to_remove = []
        for pid, pos in open_positions.items():
            if pos.pending_exit is None:
                continue
            tka, tkb = pos.pair.price_ticker_a, pos.pair.price_ticker_b
            oa, ffa = float(open_arrs[tka][day_idx]), bool(ff_arrs[tka][day_idx])
            ob, ffb = float(open_arrs[tkb][day_idx]), bool(ff_arrs[tkb][day_idx])
            if _is_real_price(oa, ffa) and _is_real_price(ob, ffb):
                overnight = pos.shares_a * (oa - pos.last_mark_a) + pos.shares_b * (
                    ob - pos.last_mark_b
                )
                exit_gross = abs(pos.shares_a * oa) + abs(pos.shares_b * ob)
                exit_cost = cost_rate * exit_gross

                pos.cum_gross_pnl += overnight
                pos.cum_costs += exit_cost
                day_trade_pnl += overnight - exit_cost
                day_costs += exit_cost
                day_traded_notional += exit_gross

                if pos.pending_exit == SignalAction.EXIT_STOP_LOSS:
                    locked_out_pairs.add(pid)
                elif (
                    pos.pending_exit == SignalAction.EXIT_TIME_STOP
                    and config.enable_time_stop_reset
                ):
                    time_stop_disarmed[pid] = pos.entry_z

                _record_closed_trade(
                    pos=pos,
                    exit_date=dt,
                    exit_reason=pos.pending_exit,
                    exit_price_a=oa,
                    exit_price_b=ob,
                    exit_z=pos.pending_exit_z,
                )
                to_remove.append(pid)
            else:
                # Interior halt or forward-filled open: hold position and defer exit
                pos.had_interior_halt = True

        for pid in to_remove:
            del open_positions[pid]

        # Equity available at OPEN after exits settle
        equity_at_open = prev_equity + day_trade_pnl

        # 1c) Execute pending entries at OPEN with 20-slot cap & pre-registered tie-breaker
        if pending_entries and equity_at_open > 0.0:
            eligible_entries: list[_PendingEntry] = []
            for pe in pending_entries:
                pid = pe.pair.pair
                if (
                    pid in open_positions
                    or pid in locked_out_pairs
                    or pid in time_stop_disarmed
                    or pid in veto_disarmed
                ):
                    continue
                tka, tkb = pe.pair.price_ticker_a, pe.pair.price_ticker_b
                oa, ffa = float(open_arrs[tka][day_idx]), bool(ff_arrs[tka][day_idx])
                ob, ffb = float(open_arrs[tkb][day_idx]), bool(ff_arrs[tkb][day_idx])
                if _is_real_price(oa, ffa) and _is_real_price(ob, ffb):
                    eligible_entries.append(pe)

            eligible_entries.sort(
                key=lambda e: (
                    e.pair.pvalue,
                    e.pair.half_life_days,
                    e.pair.entity_a,
                    e.pair.entity_b,
                )
            )

            avail_slots = max(0, config.max_open_pairs - len(open_positions))
            for pe in eligible_entries[:avail_slots]:
                tka, tkb = pe.pair.price_ticker_a, pe.pair.price_ticker_b
                oa = float(open_arrs[tka][day_idx])
                ob = float(open_arrs[tkb][day_idx])
                notional = config.slot_weight * equity_at_open
                shares_a = (notional * pe.direction * pe.pair.weight_a) / oa
                shares_b = (notional * pe.direction * pe.pair.weight_b) / ob
                entry_gross = abs(shares_a * oa) + abs(shares_b * ob)
                entry_cost = cost_rate * entry_gross

                day_trade_pnl -= entry_cost
                day_costs += entry_cost
                day_traded_notional += entry_gross

                open_positions[pe.pair.pair] = _OpenPosition(
                    pair=pe.pair,
                    direction=pe.direction,
                    signal_date=pe.signal_date,
                    entry_date=dt,
                    entry_z=pe.signal_z,
                    entry_open_a=oa,
                    entry_open_b=ob,
                    shares_a=shares_a,
                    shares_b=shares_b,
                    last_mark_a=oa,
                    last_mark_b=ob,
                    entry_gross_notional=entry_gross,
                    holding_days=0,
                    cum_gross_pnl=0.0,
                    cum_costs=entry_cost,
                    cum_borrow=0.0,
                )

        # Gross exposure deployed across active slots at session start (measured at open marks)
        active_gross_open = sum(
            abs(p.shares_a * p.last_mark_a) + abs(p.shares_b * p.last_mark_b)
            for p in open_positions.values()
        )
        # Equity base for idle cash at session start (after entry costs)
        session_start_equity = prev_equity + day_trade_pnl
        idle_cash = max(0.0, session_start_equity - active_gross_open)

        # ------------------------------------------------------------------
        # PHASE 2: CLOSE — mark-to-market, short borrow, cash accrual
        # ------------------------------------------------------------------
        for pos in open_positions.values():
            tka, tkb = pos.pair.price_ticker_a, pos.pair.price_ticker_b
            ca, ffa = float(close_arrs[tka][day_idx]), bool(ff_arrs[tka][day_idx])
            cb, ffb = float(close_arrs[tkb][day_idx]), bool(ff_arrs[tkb][day_idx])

            real_a = _is_real_price(ca, ffa)
            real_b = _is_real_price(cb, ffb)
            if not (real_a and real_b):
                pos.had_interior_halt = True

            mark_a = ca if real_a else pos.last_mark_a
            mark_b = cb if real_b else pos.last_mark_b

            mtm = pos.shares_a * (mark_a - pos.last_mark_a) + pos.shares_b * (
                mark_b - pos.last_mark_b
            )
            short_notional = (-pos.shares_a * mark_a if pos.shares_a < 0.0 else 0.0) + (
                -pos.shares_b * mark_b if pos.shares_b < 0.0 else 0.0
            )
            borrow_fee = daily_borrow_rate * short_notional

            pos.last_mark_a = mark_a
            pos.last_mark_b = mark_b
            pos.holding_days += 1
            pos.cum_gross_pnl += mtm
            pos.cum_borrow += borrow_fee

            day_trade_pnl += mtm - borrow_fee
            day_borrow += borrow_fee

        # Final-day sweep: if any open position was unable to exit at final open (e.g. halted),
        # force-close at final day's close/last_mark so every window ends strictly flat.
        if day_idx == n_days - 1 and open_positions:
            for pid in list(open_positions.keys()):
                pos = open_positions.pop(pid)
                exit_gross = abs(pos.shares_a * pos.last_mark_a) + abs(
                    pos.shares_b * pos.last_mark_b
                )
                exit_cost = cost_rate * exit_gross
                pos.cum_costs += exit_cost
                day_trade_pnl -= exit_cost
                day_costs += exit_cost
                day_traded_notional += exit_gross
                _record_closed_trade(
                    pos=pos,
                    exit_date=dt,
                    exit_reason=SignalAction.EXIT_WINDOW_END,
                    exit_price_a=pos.last_mark_a,
                    exit_price_b=pos.last_mark_b,
                    exit_z=float("nan"),
                )

        # Idle cash T-bill return
        rf = float(tbill_arr[day_idx])
        if not np.isfinite(rf):
            rf = 0.0
        cash_inc = idle_cash * rf
        equity = prev_equity + day_trade_pnl + cash_inc
        daily_ret = (equity / prev_equity - 1.0) if prev_equity > 0.0 else 0.0

        # Close-of-day exposure diagnostics (including max single-stock net exposure)
        net_by_entity: dict[str, float] = {}
        gross_close = 0.0
        for pos in open_positions.values():
            va = pos.shares_a * pos.last_mark_a
            vb = pos.shares_b * pos.last_mark_b
            gross_close += abs(va) + abs(vb)
            net_by_entity[pos.pair.entity_a] = net_by_entity.get(pos.pair.entity_a, 0.0) + va
            net_by_entity[pos.pair.entity_b] = net_by_entity.get(pos.pair.entity_b, 0.0) + vb

        max_single_net = (
            max(abs(v) for v in net_by_entity.values()) / equity
            if (net_by_entity and equity > 0.0)
            else 0.0
        )
        gross_exp_w = (gross_close / equity) if equity > 0.0 else 0.0
        idle_w = (idle_cash / session_start_equity) if session_start_equity > 0.0 else 1.0
        turnover_day = (day_traded_notional / prev_equity) if prev_equity > 0.0 else 0.0

        daily_rows.append(
            {
                "date": dt,
                "window": window.label,
                "equity": equity,
                "daily_return": daily_ret,
                "tbill_return": rf,
                "excess_return": daily_ret - rf,
                "n_open_pairs": len(open_positions),
                "gross_exposure": gross_exp_w,
                "idle_cash_weight": idle_w,
                "turnover": turnover_day,
                "daily_trade_pnl": day_trade_pnl,
                "daily_costs": day_costs,
                "daily_borrow": day_borrow,
                "daily_delisting_loss": day_delist_loss,
                "daily_cash_income": cash_inc,
                "max_single_stock_abs_net_exp": max_single_net,
            }
        )

        # ------------------------------------------------------------------
        # PHASE 3: CLOSE SIGNALS — queue orders strictly for next trading open
        # ------------------------------------------------------------------
        pending_entries = []
        if day_idx == n_days - 2:
            # Second-to-last day: queue forced window-end exits for final open, no new entries
            for pos in open_positions.values():
                if pos.pending_exit is None:
                    tka, tkb = pos.pair.price_ticker_a, pos.pair.price_ticker_b
                    ca, ffa = float(close_arrs[tka][day_idx]), bool(ff_arrs[tka][day_idx])
                    cb, ffb = float(close_arrs[tkb][day_idx]), bool(ff_arrs[tkb][day_idx])
                    sig_ok = _is_real_price(ca, ffa) and _is_real_price(cb, ffb)
                    zt = compute_zscore_value(ca, cb, pos.pair) if sig_ok else float("nan")
                    # Preserve stop-loss/mean-revert/time-stop label if triggered on T-2
                    act = evaluate_exit_signal(
                        zscore=zt,
                        signal_allowed=sig_ok,
                        direction=pos.direction,
                        holding_days=pos.holding_days,
                        time_stop_days=pos.pair.time_stop_days(config.time_stop_mult),
                        z_out=config.z_out,
                        z_stop=config.z_stop,
                    )
                    pos.pending_exit = (
                        act if act != SignalAction.NONE else SignalAction.EXIT_WINDOW_END
                    )
                    pos.pending_exit_signal_date = dt
                    pos.pending_exit_z = zt
        elif day_idx < n_days - 2:
            # Evaluate exits on open positions
            for pos in open_positions.values():
                if pos.pending_exit is not None:
                    continue
                tka, tkb = pos.pair.price_ticker_a, pos.pair.price_ticker_b
                ca, ffa = float(close_arrs[tka][day_idx]), bool(ff_arrs[tka][day_idx])
                cb, ffb = float(close_arrs[tkb][day_idx]), bool(ff_arrs[tkb][day_idx])
                sig_ok = _is_real_price(ca, ffa) and _is_real_price(cb, ffb)
                zt = compute_zscore_value(ca, cb, pos.pair) if sig_ok else float("nan")
                act = evaluate_exit_signal(
                    zscore=zt,
                    signal_allowed=sig_ok,
                    direction=pos.direction,
                    holding_days=pos.holding_days,
                    time_stop_days=pos.pair.time_stop_days(config.time_stop_mult),
                    z_out=config.z_out,
                    z_stop=config.z_stop,
                )
                if act != SignalAction.NONE:
                    pos.pending_exit = act
                    pos.pending_exit_signal_date = dt
                    pos.pending_exit_z = zt

            # Evaluate entries on flat, non-locked pairs (handling time-stop & veto episode disarm)
            raw_candidates: list[tuple[PairSpec, int, float]] = []
            for pair in pairs:
                pid = pair.pair
                if pid in open_positions or pid in locked_out_pairs:
                    continue
                tka, tkb = pair.price_ticker_a, pair.price_ticker_b
                ca, ffa = float(close_arrs[tka][day_idx]), bool(ff_arrs[tka][day_idx])
                cb, ffb = float(close_arrs[tkb][day_idx]), bool(ff_arrs[tkb][day_idx])
                sig_ok = _is_real_price(ca, ffa) and _is_real_price(cb, ffb)
                if not sig_ok:
                    continue
                zt = compute_zscore_value(ca, cb, pair)
                if not np.isfinite(zt):
                    continue

                if pid in time_stop_disarmed:
                    prev_entry_z = time_stop_disarmed[pid]
                    reset_reached = (abs(zt) <= config.z_out) or ((zt * prev_entry_z) < 0.0)
                    if not reset_reached:
                        continue
                    del time_stop_disarmed[pid]

                if pid in veto_disarmed:
                    prev_veto_z = veto_disarmed[pid]
                    reset_reached = (abs(zt) <= config.z_out) or ((zt * prev_veto_z) < 0.0)
                    if not reset_reached:
                        # Count continuing vetoed signal-days during an already-disarmed episode
                        still_sig = evaluate_entry_signal(
                            zscore=zt,
                            signal_allowed=True,
                            z_in=config.z_in,
                            z_stop=config.z_stop,
                        )
                        if (
                            still_sig != SignalAction.NONE
                            and entry_veto_fn is not None
                            and entry_veto_fn(pair, dt)
                        ):
                            vetoed_signal_days_count += 1
                        continue
                    del veto_disarmed[pid]

                act = evaluate_entry_signal(
                    zscore=zt,
                    signal_allowed=True,
                    z_in=config.z_in,
                    z_stop=config.z_stop,
                )
                if act == SignalAction.NONE:
                    continue

                direction = 1 if act == SignalAction.ENTER_LONG_SPREAD else -1
                raw_candidates.append((pair, direction, float(zt)))

            # Process candidates in exact pre-registered priority order so vetoes apply only when
            # a slot is projected to be available (no phantom vetoes on 20/20-full days).
            raw_candidates.sort(
                key=lambda item: (
                    item[0].pvalue,
                    item[0].half_life_days,
                    item[0].entity_a,
                    item[0].entity_b,
                )
            )
            still_open_count = sum(1 for p in open_positions.values() if p.pending_exit is None)
            projected_avail_slots = max(0, config.max_open_pairs - still_open_count)

            for pair, direction, zt in raw_candidates:
                pid = pair.pair
                if entry_veto_fn is not None:
                    if len(pending_entries) < projected_avail_slots and entry_veto_fn(pair, dt):
                        vetoed_signal_days_count += 1
                        vetoed_rows.append(
                            {
                                "window": window.label,
                                "sector": pair.sector,
                                "pair": pid,
                                "entity_a": pair.entity_a,
                                "entity_b": pair.entity_b,
                                "signal_date": dt,
                                "entry_month": dt.strftime("%Y-%m"),
                                "direction": direction,
                                "signal_z": float(zt),
                                "spread_std": float(pair.spread_std),
                                "half_life_days": float(pair.half_life_days),
                            }
                        )
                        if config.enable_veto_episode_disarm:
                            veto_disarmed[pid] = float(zt)
                        continue
                pending_entries.append(
                    _PendingEntry(pair=pair, direction=direction, signal_date=dt, signal_z=zt)
                )

    daily_df = pd.DataFrame(daily_rows)
    trades_df = pd.DataFrame(trade_rows) if trade_rows else _empty_trades_df()
    vetoed_df = pd.DataFrame(vetoed_rows) if vetoed_rows else _empty_vetoed_df()

    max_single_net_win = (
        float(daily_df["max_single_stock_abs_net_exp"].max()) if not daily_df.empty else 0.0
    )
    summary = {
        "window": window.label,
        "n_days": n_days,
        "n_pairs_eligible": len(pairs),
        "n_trades": int(len(trades_df)),
        "n_stop_outs": int(trades_df["is_stop_out"].sum()) if not trades_df.empty else 0,
        "n_delistings": int((trades_df["exit_reason"] == SignalAction.EXIT_DELISTED.value).sum())
        if not trades_df.empty
        else 0,
        "n_vetoed": int(len(vetoed_df)),
        "n_vetoed_signal_days": int(vetoed_signal_days_count),
        "zero_pair_window": False,
        "start_equity": float(start_equity),
        "end_equity": float(equity),
        "max_single_stock_abs_net_exp": max_single_net_win,
    }
    return BacktestResult(
        daily_df=daily_df,
        trades_df=trades_df,
        vetoed_signals_df=vetoed_df,
        summary=summary,
    )


def _empty_trades_df() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "window",
            "sector",
            "pair",
            "entity_a",
            "entity_b",
            "direction",
            "signal_date",
            "entry_date",
            "exit_signal_date",
            "exit_date",
            "exit_reason",
            "is_stop_out",
            "holding_days",
            "half_life_days",
            "beta",
            "entry_z",
            "exit_z",
            "entry_open_a",
            "entry_open_b",
            "exit_price_a",
            "exit_price_b",
            "entry_gross_notional",
            "gross_pnl",
            "costs",
            "borrow",
            "delisting_loss",
            "delisted_leg",
            "had_interior_halt",
            "net_pnl",
            "return_on_slot",
        ]
    )


def _empty_vetoed_df() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "window",
            "sector",
            "pair",
            "entity_a",
            "entity_b",
            "signal_date",
            "entry_month",
            "direction",
            "signal_z",
            "spread_std",
            "half_life_days",
        ]
    )
