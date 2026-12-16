"""Formation-window entity eligibility and within-sector candidate pair generation."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import pandas as pd

from whenpairs.config import CONFIGS_DIR, load_yaml
from whenpairs.data.calendar import WalkForwardWindow
from whenpairs.data.universe import (
    EntityRecord,
    build_formation_universe,
    load_active_sectors,
)


@dataclass(frozen=True)
class CandidatePair:
    """Ordered within-sector candidate pair with alphabetical leg convention (entity_a < entity_b).

    Both Engle-Granger cointegration testing and static OLS hedge estimation regress
    leg A (``entity_a``) on leg B (``entity_b``).
    """

    sector: str
    entity_a: str
    entity_b: str
    price_ticker_a: str
    price_ticker_b: str

    @property
    def pair_id(self) -> str:
        """Unambiguous pair identifier safe for tickers containing hyphens (e.g. BF-B)."""
        return f"{self.entity_a}/{self.entity_b}"


def get_real_formation_close(
    price_ticker: str,
    window_calendar: pd.DatetimeIndex,
    close_df: pd.DataFrame,
    is_ffilled_df: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    """Return formation Close prices aligned to ``window_calendar`` and a real-observation mask.

    A trading day in ``window_calendar`` has ``is_real == True`` strictly when:
    - the ticker has a finite, strictly positive Close price on that date, AND
    - the observation is NOT forward-filled (``is_ffilled == False``).

    Any formation trading day without a real observation (including forward-filled days)
    has ``is_real == False`` and is counted as a missing day for formation eligibility.
    """
    if not price_ticker or price_ticker not in close_df.columns:
        empty_close = pd.Series(float("nan"), index=window_calendar, dtype=float)
        empty_real = pd.Series(False, index=window_calendar, dtype=bool)
        return empty_close, empty_real

    close_s = close_df[price_ticker].reindex(window_calendar).astype(float)
    if price_ticker in is_ffilled_df.columns:
        ff_s = is_ffilled_df[price_ticker].reindex(window_calendar).fillna(False).astype(bool)
    else:
        ff_s = pd.Series(False, index=window_calendar, dtype=bool)

    is_real = (~ff_s) & close_s.notna() & (close_s > 0.0)
    return close_s, is_real


def get_eligible_formation_entities(
    window: WalkForwardWindow,
    snapshots: pd.DataFrame,
    entity_table: dict[str, EntityRecord],
    close_df: pd.DataFrame,
    is_ffilled_df: pd.DataFrame,
    spy_calendar: pd.DatetimeIndex,
    active_sectors: list[str] | None = None,
    max_missing_days: int | None = None,
    configs_dir: Path = CONFIGS_DIR,
) -> dict[str, list[EntityRecord]]:
    """Return look-ahead-free eligible entities per active sector for ``window``.

    Eligibility rules (strictly inside ``[window.form_start, window.form_end]``):
    - Point-in-time S&P 500 membership evaluated strictly on ``window.form_end``.
    - A "missing day" is any formation trading day without a real observation,
      including forward-filled days (``is_ffilled == True``) and ``NaN``/non-positive prices.
    - At most ``max_missing_days`` (default 5 from ``configs/universe.yaml``) missing days
      are allowed during the formation window.
    - Trading-window data is never inspected.
    """
    sectors = active_sectors if active_sectors is not None else load_active_sectors(configs_dir)
    if max_missing_days is None:
        cfg = load_yaml("universe.yaml", configs_dir=configs_dir)
        max_missing_days = int(cfg["p2_2_coverage"]["eligibility"]["max_missing_days_in_formation"])

    w_cal = spy_calendar[(spy_calendar >= window.form_start) & (spy_calendar <= window.form_end)]
    n_cal = len(w_cal)

    pit_by_sector = build_formation_universe(
        as_of_date=window.form_end,
        snapshots=snapshots,
        entity_table=entity_table,
        active_sectors=sectors,
        configs_dir=configs_dir,
    )

    eligible: dict[str, list[EntityRecord]] = {sec: [] for sec in sectors}
    for sec in sectors:
        for rec in pit_by_sector[sec]:
            _, is_real = get_real_formation_close(
                rec.price_query_ticker,
                window_calendar=w_cal,
                close_df=close_df,
                is_ffilled_df=is_ffilled_df,
            )
            missing_days = n_cal - int(is_real.sum())
            if missing_days <= max_missing_days:
                eligible[sec].append(rec)
        eligible[sec].sort(key=lambda r: r.entity_id)

    return eligible


def generate_within_sector_pairs(
    eligible_by_sector: dict[str, list[EntityRecord]],
) -> list[CandidatePair]:
    """Generate all unique within-sector candidate pairs with alphabetical ordering (A < B)."""
    pairs: list[CandidatePair] = []
    for sector, records in eligible_by_sector.items():
        ordered = sorted(records, key=lambda r: r.entity_id)
        for rec_a, rec_b in combinations(ordered, 2):
            if rec_a.price_query_ticker == rec_b.price_query_ticker:
                continue
            pairs.append(
                CandidatePair(
                    sector=sector,
                    entity_a=rec_a.entity_id,
                    entity_b=rec_b.entity_id,
                    price_ticker_a=rec_a.price_query_ticker,
                    price_ticker_b=rec_b.price_query_ticker,
                )
            )
    return pairs
