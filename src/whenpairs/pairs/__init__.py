"""Module 2: Pair discovery, cointegration, static OLS hedge, OU half-life, and selection."""

from whenpairs.pairs.candidates import (
    CandidatePair,
    generate_within_sector_pairs,
    get_eligible_formation_entities,
    get_real_formation_close,
)
from whenpairs.pairs.coint import CointResult, run_engle_granger, test_candidate_pairs
from whenpairs.pairs.hedge import HedgeResult, fit_static_ols_hedge
from whenpairs.pairs.ou import OUResult, fit_ou_half_life
from whenpairs.pairs.selection import (
    apply_selection_rules,
    rank_surviving_pairs,
    run_window_pair_selection,
    summarize_window_counts,
)

__all__ = [
    "CandidatePair",
    "CointResult",
    "HedgeResult",
    "OUResult",
    "apply_selection_rules",
    "fit_ou_half_life",
    "fit_static_ols_hedge",
    "generate_within_sector_pairs",
    "get_eligible_formation_entities",
    "get_real_formation_close",
    "rank_surviving_pairs",
    "run_engle_granger",
    "run_window_pair_selection",
    "summarize_window_counts",
    "test_candidate_pairs",
]
