"""Engle-Granger two-step cointegration testing on formation-window log prices."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

from whenpairs.data.calendar import WalkForwardWindow
from whenpairs.pairs.candidates import CandidatePair, get_real_formation_close


@dataclass(frozen=True)
class CointResult:
    """Engle-Granger cointegration test result (leg A regressed on leg B, alphabetical)."""

    t_stat: float
    pvalue: float
    n_obs: int
    status: str


def run_engle_granger(
    log_p_a: pd.Series,
    log_p_b: pd.Series,
    autolag: str = "AIC",
    min_obs: int = 200,
) -> CointResult:
    """Run Engle-Granger cointegration test regressing leg A on leg B (alphabetical order).

    Direction convention:
        ``log_p_a`` (alphabetically first leg A) is the dependent variable (``y0``) and
        ``log_p_b`` (alphabetically second leg B) is the independent variable (``y1``),
        matching ``fit_static_ols_hedge``.

    Only overlapping finite observations are used. Caller must pass real (non-forward-filled)
    formation-window log prices so that forward-filled days never enter the test.
    """
    aligned = pd.concat([log_p_a.rename("a"), log_p_b.rename("b")], axis=1).dropna()
    n_obs = int(len(aligned))
    if n_obs < min_obs:
        return CointResult(
            t_stat=float("nan"),
            pvalue=float("nan"),
            n_obs=n_obs,
            status="insufficient_obs",
        )

    ya = aligned["a"].to_numpy(dtype=float)
    yb = aligned["b"].to_numpy(dtype=float)
    if not (np.all(np.isfinite(ya)) and np.all(np.isfinite(yb))):
        return CointResult(
            t_stat=float("nan"),
            pvalue=float("nan"),
            n_obs=n_obs,
            status="non_finite_input",
        )
    if float(np.std(ya)) == 0.0 or float(np.std(yb)) == 0.0:
        return CointResult(
            t_stat=float("nan"),
            pvalue=float("nan"),
            n_obs=n_obs,
            status="zero_variance",
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t_stat_raw, pvalue_raw, _ = coint(ya, yb, trend="c", autolag=autolag)

    t_stat = float(t_stat_raw)
    pvalue = float(pvalue_raw)
    if not (np.isfinite(t_stat) and np.isfinite(pvalue)):
        return CointResult(
            t_stat=float("nan"),
            pvalue=float("nan"),
            n_obs=n_obs,
            status="degenerate_test",
        )

    return CointResult(t_stat=t_stat, pvalue=pvalue, n_obs=n_obs, status="ok")


def test_candidate_pairs(
    candidates: list[CandidatePair],
    window: WalkForwardWindow,
    close_df: pd.DataFrame,
    is_ffilled_df: pd.DataFrame,
    spy_calendar: pd.DatetimeIndex,
    autolag: str = "AIC",
    min_obs: int = 200,
) -> pd.DataFrame:
    """Run Engle-Granger (A on B, alphabetical) across all candidate pairs in a formation window."""
    w_cal = spy_calendar[(spy_calendar >= window.form_start) & (spy_calendar <= window.form_end)]

    log_real_cache: dict[str, pd.Series] = {}
    for pair in candidates:
        for tk in (pair.price_ticker_a, pair.price_ticker_b):
            if tk not in log_real_cache:
                close_s, is_real = get_real_formation_close(
                    tk,
                    window_calendar=w_cal,
                    close_df=close_df,
                    is_ffilled_df=is_ffilled_df,
                )
                real_close = close_s.where(is_real)
                log_real_cache[tk] = pd.Series(
                    np.log(real_close.to_numpy(dtype=float)),
                    index=w_cal,
                    dtype=float,
                )

    rows: list[dict[str, object]] = []
    for pair in candidates:
        res = run_engle_granger(
            log_real_cache[pair.price_ticker_a],
            log_real_cache[pair.price_ticker_b],
            autolag=autolag,
            min_obs=min_obs,
        )
        rows.append(
            {
                "window": window.label,
                "sector": pair.sector,
                "pair": pair.pair_id,
                "entity_a": pair.entity_a,
                "entity_b": pair.entity_b,
                "price_ticker_a": pair.price_ticker_a,
                "price_ticker_b": pair.price_ticker_b,
                "eg_n_obs": res.n_obs,
                "t_stat": res.t_stat,
                "pvalue": res.pvalue,
                "eg_status": res.status,
            }
        )

    columns = [
        "window",
        "sector",
        "pair",
        "entity_a",
        "entity_b",
        "price_ticker_a",
        "price_ticker_b",
        "eg_n_obs",
        "t_stat",
        "pvalue",
        "eg_status",
    ]
    return pd.DataFrame(rows, columns=columns)
