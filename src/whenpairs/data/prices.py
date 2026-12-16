"""Development price loading, Stooq merge gate, QC checks, T-bill, and manifest."""

from __future__ import annotations

import hashlib
from datetime import date
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from whenpairs.config import CONFIGS_DIR, enforce_dev_cutoff, load_yaml


def load_manual_stooq_csv(
    path: Path,
    end_date: date | str = "2021-12-31",
    allow_heldout: bool = False,
    configs_dir: Path = CONFIGS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load one manual Stooq CSV (Date, Open, High, Low, Close, Volume) strictly <= end_date.

    Rejects individual non-positive Open/Close cells (set to NaN and logged) rather than
    crashing the whole run; raises ValueError only if zero valid positive rows remain.
    Returns ``(ohlc_open_close_df, rejected_non_positive_df)``.
    """
    max_dt = enforce_dev_cutoff(end_date, allow_heldout=allow_heldout, configs_dir=configs_dir)
    df = pd.read_csv(path)
    col_map = {c.strip().lower(): c for c in df.columns}
    for req in ("date", "open", "close"):
        if req not in col_map:
            raise ValueError(f"Stooq CSV {path} missing required column '{req}'.")

    out = pd.DataFrame(
        {
            "Open": pd.to_numeric(df[col_map["open"]], errors="coerce").to_numpy(),
            "Close": pd.to_numeric(df[col_map["close"]], errors="coerce").to_numpy(),
        },
        index=pd.to_datetime(df[col_map["date"]], errors="coerce"),
    )
    out = out[out.index.notna()].sort_index()
    out.index = pd.DatetimeIndex(out.index).tz_localize(None).normalize()
    out = out[~out.index.duplicated(keep="last")]
    out = out[out.index <= pd.Timestamp(max_dt)]

    ticker = path.stem.strip().upper().replace(".", "-")
    rejected_rows: list[dict[str, Any]] = []
    for field in ("Open", "Close"):
        bad_mask = out[field].notna() & (out[field] <= 0)
        for dt, val in out.loc[bad_mask, field].items():
            rejected_rows.append(
                {
                    "date": pd.Timestamp(dt).date().isoformat(),
                    "ticker": ticker,
                    "field": field,
                    "value": float(val),
                    "source": "stooq",
                }
            )
        out.loc[bad_mask, field] = np.nan

    if (out["Open"].notna() & out["Close"].notna()).sum() == 0:
        raise ValueError(f"Stooq CSV {path} contains no valid positive Open/Close rows.")

    rejected_df = pd.DataFrame(
        rejected_rows, columns=["date", "ticker", "field", "value", "source"]
    )
    return out, rejected_df


def verify_stooq_vs_yfinance_adjustment(
    stooq_df: pd.DataFrame,
    yf_df: pd.DataFrame,
    max_median_abs_ret_diff: float = 0.002,
    max_annualized_drift_gap: float = 0.015,
) -> dict[str, Any]:
    """Verify whether Stooq and yfinance (auto_adjust=True) share one adjustment basis.

    Detects dividend-adjustment mismatch (e.g. split-only Stooq vs total-return yfinance)
    on an overlapping active ticker such as AEP before merging any manual Stooq files.
    """
    s = stooq_df.copy()
    y = yf_df.copy()
    s.index = pd.DatetimeIndex(s.index).tz_localize(None).normalize()
    y.index = pd.DatetimeIndex(y.index).tz_localize(None).normalize()

    common = s.index.intersection(y.index).sort_values()
    if len(common) < 60:
        raise ValueError(f"Insufficient overlap ({len(common)} days) to verify adjustment basis.")

    s_c = s.loc[common, "Close"].astype(float)
    y_c = y.loc[common, "Close"].astype(float)
    s_o = s.loc[common, "Open"].astype(float)
    y_o = y.loc[common, "Open"].astype(float)

    valid = s_c.notna() & y_c.notna() & s_o.notna() & y_o.notna()
    s_c, y_c, s_o, y_o = s_c[valid], y_c[valid], s_o[valid], y_o[valid]
    if len(s_c) < 60:
        raise ValueError("Insufficient non-null overlap to verify adjustment basis.")

    s_ret = s_c.pct_change().dropna()
    y_ret = y_c.pct_change().dropna()
    ret_diff = (s_ret - y_ret).abs()
    med_abs_diff = float(ret_diff.median())
    corr = float(s_ret.corr(y_ret))

    n_years = max((s_c.index[-1] - s_c.index[0]).days / 365.25, 1e-6)
    s_cagr = float((s_c.iloc[-1] / s_c.iloc[0]) ** (1.0 / n_years) - 1.0)
    y_cagr = float((y_c.iloc[-1] / y_c.iloc[0]) ** (1.0 / n_years) - 1.0)
    annualized_drift_gap = abs(s_cagr - y_cagr)

    oc_ratio_diff = float(((s_o / s_c) - (y_o / y_c)).abs().median())

    compatible = bool(
        med_abs_diff <= max_median_abs_ret_diff
        and annualized_drift_gap <= max_annualized_drift_gap
        and oc_ratio_diff <= 0.005
    )
    return {
        "overlap_days": int(len(s_c)),
        "start_date": s_c.index[0].date().isoformat(),
        "end_date": s_c.index[-1].date().isoformat(),
        "daily_return_corr": round(corr, 6),
        "median_abs_daily_ret_diff": round(med_abs_diff, 6),
        "stooq_cagr": round(s_cagr, 4),
        "yfinance_cagr": round(y_cagr, 4),
        "annualized_drift_gap": round(annualized_drift_gap, 4),
        "median_open_close_ratio_diff": round(oc_ratio_diff, 6),
        "compatible_adjustment_basis": compatible,
    }


def validate_and_flag_prices(
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    jump_threshold_pct: float = 50.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Reject and log individual non-positive cells (<= 0) and flag >50% moves without removal.

    Returns ``(clean_open, clean_close, flagged_moves_df, rejected_non_positive_df)``.
    """
    if not open_df.index.equals(close_df.index) or list(open_df.columns) != list(close_df.columns):
        raise ValueError("open_df and close_df must share identical index and columns.")

    clean_open = open_df.copy()
    clean_close = close_df.copy()

    rejected_rows: list[dict[str, Any]] = []
    for field_name, frame in (("Open", clean_open), ("Close", clean_close)):
        for col in frame.columns:
            bad = frame[col].notna() & (frame[col] <= 0)
            if bad.any():
                for dt, val in frame.loc[bad, col].items():
                    rejected_rows.append(
                        {
                            "date": pd.Timestamp(dt).date().isoformat(),
                            "ticker": str(col),
                            "field": field_name,
                            "value": float(val),
                            "source": "price_qc",
                        }
                    )
                frame.loc[bad, col] = np.nan

    flagged: list[dict[str, Any]] = []
    for col in clean_close.columns:
        s = clean_close[col].dropna()
        if len(s) < 2:
            continue
        pct = s.pct_change() * 100.0
        hits = pct[pct.abs() > jump_threshold_pct]
        for dt, val in hits.items():
            pos = int(s.index.get_loc(dt))
            flagged.append(
                {
                    "date": pd.Timestamp(dt).date().isoformat(),
                    "ticker": str(col),
                    "prev_close": float(s.iloc[pos - 1]),
                    "close": float(s.iloc[pos]),
                    "pct_change": round(float(val), 2),
                }
            )

    flags_df = pd.DataFrame(
        flagged, columns=["date", "ticker", "prev_close", "close", "pct_change"]
    )
    rejected_df = pd.DataFrame(
        rejected_rows, columns=["date", "ticker", "field", "value", "source"]
    )
    return clean_open, clean_close, flags_df, rejected_df


def align_and_forward_fill(
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    max_ffill_days: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Align Open and Close to the SPY calendar, filling ONLY interior gaps of <= max_ffill_days.

    Rules enforced:
    - Never backfills before a ticker's first real observation (remains NaN).
    - Never forward-fills after a ticker's last real observation (post-delisting stays NaN so the
      delisting exit rule triggers cleanly).
    - For interior missing runs (strictly between first and last real observation):
        * Run length <= max_ffill_days (default 5): entire run is forward-filled and flagged
          ``is_ffilled=True``.
        * Run length > max_ffill_days: entire run stays NaN (NO partial fill of its first 5 days)
          and ``is_ffilled=False``.
    - Downstream engines MUST forbid signals and fills on any day where ``is_ffilled`` is True.
    """
    o_norm = open_df.copy()
    c_norm = close_df.copy()
    o_norm.index = pd.DatetimeIndex(o_norm.index).tz_localize(None).normalize()
    c_norm.index = pd.DatetimeIndex(c_norm.index).tz_localize(None).normalize()

    o_re = o_norm.reindex(calendar)
    c_re = c_norm.reindex(calendar)

    real_obs = o_re.notna() & c_re.notna()
    o_clean = o_re.where(real_obs, np.nan)
    c_clean = c_re.where(real_obs, np.nan)

    o_out = pd.DataFrame(np.nan, index=calendar, columns=o_re.columns, dtype=float)
    c_out = pd.DataFrame(np.nan, index=calendar, columns=c_re.columns, dtype=float)
    is_ffilled = pd.DataFrame(False, index=calendar, columns=c_re.columns, dtype=bool)

    for col in c_re.columns:
        valid_pos = np.flatnonzero(real_obs[col].to_numpy())
        if len(valid_pos) == 0:
            continue
        first_pos = int(valid_pos[0])
        last_pos = int(valid_pos[-1])

        o_vals = o_clean[col].to_numpy(dtype=float, copy=True)
        c_vals = c_clean[col].to_numpy(dtype=float, copy=True)
        obs_arr = real_obs[col].to_numpy(dtype=bool)
        ff_flags = np.zeros(len(calendar), dtype=bool)

        i = first_pos
        while i <= last_pos:
            if obs_arr[i]:
                i += 1
                continue
            run_start = i
            while i <= last_pos and not obs_arr[i]:
                i += 1
            run_end = i
            if (run_end - run_start) <= max_ffill_days:
                o_vals[run_start:run_end] = o_vals[run_start - 1]
                c_vals[run_start:run_end] = c_vals[run_start - 1]
                ff_flags[run_start:run_end] = True

        o_out[col] = o_vals
        c_out[col] = c_vals
        is_ffilled[col] = ff_flags

    return o_out, c_out, is_ffilled


def detect_truncated_exits(
    close_df: pd.DataFrame,
    is_ffilled_df: pd.DataFrame,
    expected_ends: dict[str, pd.Timestamp],
    grace_calendar_days: int = 10,
) -> pd.DataFrame:
    """Identify tickers with observed prices that terminate prematurely before expected exit."""
    rows: list[dict[str, Any]] = []
    for ticker, exp_end in sorted(expected_ends.items()):
        if ticker not in close_df.columns:
            continue
        obs = close_df[ticker][(~is_ffilled_df[ticker]) & close_df[ticker].notna()]
        if len(obs) < 20:
            continue
        last_obs = pd.Timestamp(obs.index.max())
        if last_obs < exp_end - pd.Timedelta(days=grace_calendar_days):
            rows.append(
                {
                    "ticker": ticker,
                    "last_observed_date": last_obs.date().isoformat(),
                    "expected_end_date": exp_end.date().isoformat(),
                    "gap_calendar_days": int((exp_end - last_obs).days),
                }
            )
    return pd.DataFrame(
        rows,
        columns=["ticker", "last_observed_date", "expected_end_date", "gap_calendar_days"],
    )


def merge_manual_stooq_with_gate(
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    target_tickers: list[str],
    manual_stooq_dir: Path | None,
    end_date: date | str = "2021-12-31",
    overlap_check_ticker: str = "AEP",
    allow_heldout: bool = False,
    configs_dir: Path = CONFIGS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any] | None, pd.DataFrame]:
    """Merge manual Stooq CSVs ONLY after verifying adjustment-basis compatibility on AEP.

    Refuses to merge (raises ValueError) if candidate Stooq files exist for missing tickers
    and either ``{overlap_check_ticker}.csv`` is absent or fails compatibility against yfinance.

    Returns ``(open_df, close_df, sources_df, overlap_report, stooq_rejected_df)``.
    """
    end_dt = enforce_dev_cutoff(end_date, allow_heldout=allow_heldout, configs_dir=configs_dir)
    cfg = load_yaml("universe.yaml", configs_dir=configs_dir)
    renames = cfg.get("pit_sector_rules", {}).get("verified_renames_and_successors", {})
    mapped_targets = {str(v["mapped_ticker"]): (k, str(v["basis"])) for k, v in renames.items()}

    o_out = open_df.copy()
    c_out = close_df.copy()
    stooq_rejected_parts: list[pd.DataFrame] = []
    overlap_report: dict[str, Any] | None = None

    # Determine which tickers currently lack yfinance coverage
    missing_from_yf = [
        t for t in target_tickers if t not in c_out.columns or int(c_out[t].dropna().shape[0]) < 20
    ]

    candidate_stooq_files: list[tuple[str, Path]] = []
    if manual_stooq_dir is not None and manual_stooq_dir.exists():
        for csv_path in sorted(manual_stooq_dir.glob("*.csv")):
            sym = csv_path.stem.strip().upper().replace(".", "-")
            if sym in missing_from_yf:
                candidate_stooq_files.append((sym, csv_path))

    merged_from_stooq: set[str] = set()
    if candidate_stooq_files:
        assert manual_stooq_dir is not None
        check_path = manual_stooq_dir / f"{overlap_check_ticker}.csv"
        if not check_path.exists():
            raise ValueError(
                f"Refusing to merge {len(candidate_stooq_files)} Stooq file(s): overlap check "
                f"file {check_path} is missing. Provide {overlap_check_ticker}.csv to verify "
                "adjustment-basis compatibility against yfinance first."
            )
        if overlap_check_ticker not in c_out.columns or overlap_check_ticker not in o_out.columns:
            raise ValueError(
                f"Refusing to merge Stooq files: overlap ticker {overlap_check_ticker} "
                "is absent from yfinance Open/Close frames."
            )
        stooq_ref, ref_rej = load_manual_stooq_csv(
            check_path, end_date=end_dt, allow_heldout=allow_heldout, configs_dir=configs_dir
        )
        if not ref_rej.empty:
            stooq_rejected_parts.append(ref_rej)
        yf_ref = pd.DataFrame(
            {"Open": o_out[overlap_check_ticker], "Close": c_out[overlap_check_ticker]}
        )
        overlap_report = verify_stooq_vs_yfinance_adjustment(stooq_ref, yf_ref)
        if not overlap_report["compatible_adjustment_basis"]:
            raise ValueError(
                f"Refusing to merge Stooq files: {overlap_check_ticker} failed adjustment-basis "
                f"compatibility check ({overlap_report})."
            )

        for sym, csv_path in candidate_stooq_files:
            sdf, s_rej = load_manual_stooq_csv(
                csv_path, end_date=end_dt, allow_heldout=allow_heldout, configs_dir=configs_dir
            )
            if not s_rej.empty:
                stooq_rejected_parts.append(s_rej)
            all_idx = o_out.index.union(sdf.index).sort_values()
            o_out = o_out.reindex(all_idx)
            c_out = c_out.reindex(all_idx)
            o_out[sym] = sdf["Open"].reindex(all_idx)
            c_out[sym] = sdf["Close"].reindex(all_idx)
            merged_from_stooq.add(sym)

    # Build per-series source provenance table
    source_rows: list[dict[str, Any]] = []
    for sym in sorted(set(target_tickers)):
        has_data = sym in c_out.columns and int(c_out[sym].dropna().shape[0]) >= 20
        if sym in merged_from_stooq:
            src_label = "stooq"
            mapped_from = ""
            adj_ok = True
        elif has_data and sym in mapped_targets:
            old_tk, basis = mapped_targets[sym]
            src_label = "cik_mapped" if "cik" in basis else "successor_mapped"
            mapped_from = old_tk
            adj_ok = True
        elif has_data:
            src_label = "yfinance"
            mapped_from = ""
            adj_ok = True
        else:
            src_label = "missing"
            mapped_from = ""
            adj_ok = False
        source_rows.append(
            {
                "ticker": sym,
                "source": src_label,
                "mapped_from": mapped_from,
                "adjustment_verified": adj_ok,
            }
        )

    sources_df = pd.DataFrame(source_rows)
    stooq_rej_df = (
        pd.concat(stooq_rejected_parts, ignore_index=True)
        if stooq_rejected_parts
        else pd.DataFrame(columns=["date", "ticker", "field", "value", "source"])
    )
    return o_out, c_out, sources_df, overlap_report, stooq_rej_df


def download_dev_prices(
    tickers: list[str],
    start: date | str = "2010-01-01",
    end: date | str = "2021-12-31",
    manual_stooq_dir: Path | None = None,
    overlap_check_ticker: str = "AEP",
    allow_heldout: bool = False,
    configs_dir: Path = CONFIGS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Download auto-adjusted Open/Close strictly <= end with gated Stooq merge and QC logging.

    Returns ``(open_df, close_df, flags_df, rejected_df, sources_df)``.
    """
    end_dt = enforce_dev_cutoff(end, allow_heldout=allow_heldout, configs_dir=configs_dir)
    yf_end_exclusive = (pd.Timestamp(end_dt) + pd.Timedelta(days=1)).date().isoformat()
    start_str = pd.Timestamp(start).date().isoformat()

    uniq = sorted({t.strip().upper() for t in tickers if t.strip()})
    if not uniq:
        raise ValueError("Ticker list is empty.")

    # Ensure overlap_check_ticker is fetched when manual_stooq_dir has CSVs
    dl_list = list(uniq)
    if (
        manual_stooq_dir is not None
        and manual_stooq_dir.exists()
        and any(manual_stooq_dir.glob("*.csv"))
        and overlap_check_ticker not in dl_list
    ):
        dl_list.append(overlap_check_ticker)

    raw = yf.download(
        dl_list,
        start=start_str,
        end=yf_end_exclusive,
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if isinstance(raw.columns, pd.MultiIndex):
        open_df = raw["Open"].copy()
        close_df = raw["Close"].copy()
    else:
        open_df = raw[["Open"]].rename(columns={"Open": dl_list[0]})
        close_df = raw[["Close"]].rename(columns={"Close": dl_list[0]})

    open_df.index = pd.DatetimeIndex(open_df.index).tz_localize(None).normalize()
    close_df.index = pd.DatetimeIndex(close_df.index).tz_localize(None).normalize()

    open_df = open_df[open_df.index <= pd.Timestamp(end_dt)]
    close_df = close_df[close_df.index <= pd.Timestamp(end_dt)]

    # Single targeted retry for tickers that returned empty (catches transient yfinance rate limits)
    empty_tickers = [
        t for t in dl_list if t not in close_df.columns or int(close_df[t].dropna().shape[0]) == 0
    ]
    if empty_tickers and len(empty_tickers) <= 60:
        retry_raw = yf.download(
            empty_tickers,
            start=start_str,
            end=yf_end_exclusive,
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        if not retry_raw.empty:
            if isinstance(retry_raw.columns, pd.MultiIndex):
                ro = retry_raw["Open"].copy()
                rc = retry_raw["Close"].copy()
            else:
                ro = retry_raw[["Open"]].rename(columns={"Open": empty_tickers[0]})
                rc = retry_raw[["Close"]].rename(columns={"Close": empty_tickers[0]})
            ro.index = pd.DatetimeIndex(ro.index).tz_localize(None).normalize()
            rc.index = pd.DatetimeIndex(rc.index).tz_localize(None).normalize()
            ro = ro[ro.index <= pd.Timestamp(end_dt)]
            rc = rc[rc.index <= pd.Timestamp(end_dt)]
            for tk in empty_tickers:
                if tk in rc.columns and int(rc[tk].dropna().shape[0]) >= 20:
                    open_df[tk] = ro[tk].reindex(open_df.index)
                    close_df[tk] = rc[tk].reindex(close_df.index)

    open_df, close_df, sources_df, _overlap_report, stooq_rej = merge_manual_stooq_with_gate(
        open_df,
        close_df,
        target_tickers=uniq,
        manual_stooq_dir=manual_stooq_dir,
        end_date=end_dt,
        overlap_check_ticker=overlap_check_ticker,
        allow_heldout=allow_heldout,
        configs_dir=configs_dir,
    )

    # Restrict back to requested uniq tickers if overlap ticker was added only for check
    keep_cols = [c for c in uniq if c in close_df.columns]
    open_df = open_df[keep_cols]
    close_df = close_df[keep_cols]

    clean_open, clean_close, flags_df, qc_rej = validate_and_flag_prices(
        open_df, close_df, jump_threshold_pct=50.0
    )
    rejected_df = (
        pd.concat([stooq_rej, qc_rej], ignore_index=True)
        if not stooq_rej.empty or not qc_rej.empty
        else pd.DataFrame(columns=["date", "ticker", "field", "value", "source"])
    )
    return clean_open, clean_close, flags_df, rejected_df, sources_df


def _parse_fred_tbill_csv(
    csv_text: str,
    start: date | str,
    end_dt: date,
    max_stale_days: int = 14,
) -> pd.Series:
    df = pd.read_csv(StringIO(csv_text))
    if df.shape[1] < 2:
        raise ValueError("FRED DTB3 CSV must contain at least 2 columns (date, yield).")
    dc, vc = df.columns[0], df.columns[1]
    df[dc] = pd.to_datetime(df[dc], errors="coerce")
    df[vc] = pd.to_numeric(df[vc], errors="coerce")
    df = df.dropna(subset=[dc, vc]).sort_values(dc)
    df = df[(df[dc] >= pd.Timestamp(start)) & (df[dc] <= pd.Timestamp(end_dt))]
    if df.empty:
        raise ValueError("FRED DTB3 CSV has no valid rows within the requested date window.")
    latest_dt = pd.Timestamp(df[dc].max())
    min_fresh_dt = pd.Timestamp(end_dt) - pd.Timedelta(days=max_stale_days)
    if latest_dt < min_fresh_dt:
        raise ValueError(
            f"FRED DTB3 CSV is stale: latest valid date {latest_dt.date().isoformat()} is more "
            f"than {max_stale_days} days before requested end {end_dt.isoformat()}."
        )
    if (df[vc] < -1.0).any() or (df[vc] > 25.0).any():
        raise ValueError("FRED DTB3 CSV contains out-of-range yield values.")
    return pd.Series(df[vc].to_numpy(dtype=float), index=pd.DatetimeIndex(df[dc]).normalize())


def download_dev_tbill(
    calendar: pd.DatetimeIndex,
    start: date | str = "2010-01-01",
    end: date | str = "2021-12-31",
    manual_fred_csv: Path | None = None,
    allow_heldout: bool = False,
    configs_dir: Path = CONFIGS_DIR,
) -> tuple[pd.Series, str]:
    """Download FRED DTB3 (3-month T-bill) strictly <= end and map to daily cash return.

    Source priority order (catching ONLY network/HTTP errors; parse/staleness errors raise):
    1) Live FRED CSV via ``requests.get`` (recorded as ``fred_DTB3``).
    2) Live FRED CSV retry via ``curl_cffi`` HTTP/2 impersonation (recorded as ``fred_DTB3``).
    3) Local browser-downloaded ``manual_fred_csv`` if present (recorded as ``fred_DTB3_manual``).
    4) Yahoo ``^IRX`` fallback (recorded as ``yahoo_IRX``, strictly forbidden for freeze/held-out).
    Returns ``(daily_rf_series, tbill_source)``.
    """
    end_dt = enforce_dev_cutoff(end, allow_heldout=allow_heldout, configs_dir=configs_dir)
    cfg = load_yaml("universe.yaml", configs_dir=configs_dir)
    series_id = str(cfg["sources"]["risk_free_fred_series"])

    ann_pct: pd.Series | None = None
    tbill_source = ""

    try:
        r = requests.get(
            f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=45,
        )
        r.raise_for_status()
        ann_pct = _parse_fred_tbill_csv(r.text, start=start, end_dt=end_dt)
        tbill_source = "fred_DTB3"
    except requests.exceptions.RequestException:
        # Retry once via curl_cffi (HTTP/2) if HTTP/1.1 timed out on FRED edge
        try:
            from curl_cffi import requests as cffi_requests

            cr = cffi_requests.get(
                f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}",
                impersonate="chrome",
                timeout=30,
            )
            cr.raise_for_status()
            ann_pct = _parse_fred_tbill_csv(cr.text, start=start, end_dt=end_dt)
            tbill_source = "fred_DTB3"
        except Exception as cffi_exc:
            if (
                not isinstance(cffi_exc, (OSError, TimeoutError))
                and "curl" not in type(cffi_exc).__module__.lower()
            ):
                raise
            if manual_fred_csv is not None and manual_fred_csv.exists():
                ann_pct = _parse_fred_tbill_csv(
                    manual_fred_csv.read_text(encoding="utf-8"), start=start, end_dt=end_dt
                )
                tbill_source = "fred_DTB3_manual"
            else:
                yf_end_excl = (pd.Timestamp(end_dt) + pd.Timedelta(days=1)).date().isoformat()
                irx = yf.download(
                    "^IRX",
                    start=pd.Timestamp(start).date().isoformat(),
                    end=yf_end_excl,
                    progress=False,
                )
                if irx.empty:
                    raise RuntimeError(
                        f"Failed to download both FRED {series_id} and fallback ^IRX."
                    ) from None
                raw_c = irx["Close"]
                s_irx = (
                    raw_c.iloc[:, 0].dropna() if isinstance(raw_c, pd.DataFrame) else raw_c.dropna()
                )
                s_irx.index = pd.DatetimeIndex(s_irx.index).tz_localize(None).normalize()
                ann_pct = s_irx[s_irx.index <= pd.Timestamp(end_dt)].astype(float)
                tbill_source = "yahoo_IRX"

    assert ann_pct is not None
    ann_pct = ann_pct.reindex(calendar).ffill().fillna(0.0).clip(lower=0.0)
    daily_rf = np.power(1.0 + ann_pct / 100.0, 1.0 / 252.0) - 1.0
    daily_rf.name = "tbill_daily_return"
    return daily_rf, tbill_source


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


ALLOWED_FREEZE_TBILL_SOURCES = {"fred_DTB3", "fred_DTB3_manual"}


def write_data_manifest(
    data_dir: Path,
    manifest_path: Path,
    extra_files: list[Path] | None = None,
    tbill_source: str | None = None,
    manifest_version: str | None = None,
    exclude_names: set[str] | None = None,
) -> Path:
    """Record SHA-256, row count, and date range for Parquet files plus extra files.

    Refuses to freeze if ``tbill_source`` is provided and is not an authentic FRED DTB3 source
    (``fred_DTB3`` or ``fred_DTB3_manual``).
    """
    if tbill_source is not None and tbill_source not in ALLOWED_FREEZE_TBILL_SOURCES:
        raise ValueError(
            f"Refusing to freeze MANIFEST.sha256: T-bill source '{tbill_source}' is not allowed. "
            f"Must be one of {sorted(ALLOWED_FREEZE_TBILL_SOURCES)}."
        )

    lines = ["# sha256  relpath  rows  min_date  max_date"]
    if manifest_version is not None:
        lines.append(f"# manifest_version: {manifest_version}")
    if tbill_source is not None:
        lines.append(f"# tbill_source: {tbill_source}")

    excluded = exclude_names or set()
    files: list[Path] = [p for p in sorted(data_dir.glob("*.parquet")) if p.name not in excluded]
    if extra_files:
        for ef in sorted(extra_files):
            if ef.exists():
                files.append(ef)

    for fpath in files:
        digest = compute_sha256(fpath)
        df = pd.read_parquet(fpath) if fpath.suffix == ".parquet" else pd.read_csv(fpath)
        nrows = len(df)
        if isinstance(df.index, pd.DatetimeIndex) and nrows > 0:
            dmin = df.index.min().date().isoformat()
            dmax = df.index.max().date().isoformat()
        elif "date" in df.columns and nrows > 0:
            dts = pd.to_datetime(df["date"], errors="coerce").dropna()
            dmin = dts.min().date().isoformat() if not dts.empty else "NA"
            dmax = dts.max().date().isoformat() if not dts.empty else "NA"
        else:
            dmin, dmax = "NA", "NA"
        rel = fpath.name if fpath.parent == data_dir else f"{fpath.parent.name}/{fpath.name}"
        lines.append(f"{digest}  {rel}  {nrows}  {dmin}  {dmax}")

    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest_path
