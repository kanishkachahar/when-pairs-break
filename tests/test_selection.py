"""Unit tests for pooled BH/BY/naive selection and pre-registered 1..K ranking."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from whenpairs.pairs.selection import apply_selection_rules, rank_surviving_pairs


def test_bh_by_exact_monotonicity_and_nesting() -> None:
    """Verify exact manual BH/BY adjusted p-values and strict BY <= BH <= naive nesting."""
    pvals = [0.0002, 0.001, 0.004, 0.015, 0.04, 0.08, 0.25, 0.50, 0.80, 0.95]
    m = len(pvals)
    df = pd.DataFrame(
        {
            "entity_a": [f"A{i:02d}" for i in range(m)],
            "entity_b": [f"B{i:02d}" for i in range(m)],
            "pvalue": pvals,
        }
    )

    res = apply_selection_rules(df, alpha=0.05, q=0.05)

    # Exact manual BH check: p_BH(k) = min_{j >= k} min(1, m * p_(j) / j)
    expected_bh = np.empty(m, dtype=float)
    running_min = 1.0
    for k in range(m, 0, -1):
        running_min = min(running_min, m * pvals[k - 1] / k)
        expected_bh[k - 1] = min(1.0, running_min)
    np.testing.assert_allclose(res["pvalue_bh"].to_numpy(), expected_bh, rtol=1e-12, atol=1e-12)

    # Exact manual BY check: multiply BH by harmonic number H_m = sum_{j=1}^m 1/j
    h_m = sum(1.0 / j for j in range(1, m + 1))
    expected_by = np.empty(m, dtype=float)
    running_min_by = 1.0
    for k in range(m, 0, -1):
        running_min_by = min(running_min_by, m * h_m * pvals[k - 1] / k)
        expected_by[k - 1] = min(1.0, running_min_by)
    np.testing.assert_allclose(res["pvalue_by"].to_numpy(), expected_by, rtol=1e-12, atol=1e-12)

    # Strict nesting: BY subset of BH subset of naive
    assert bool((res["selected_by"] <= res["selected_bh"]).all())
    assert bool((res["selected_bh"] <= res["selected_naive"]).all())
    assert int(res["selected_naive"].sum()) == 5
    assert int(res["selected_bh"].sum()) == 4
    assert int(res["selected_by"].sum()) == 3


def test_zero_selected_pairs_and_empty_frame_handled_cleanly() -> None:
    """BH/BY selecting zero pairs (and empty windows) must return clean False/NA without errors."""
    df_none = pd.DataFrame(
        {
            "entity_a": ["A1", "A2", "A3"],
            "entity_b": ["B1", "B2", "B3"],
            "pvalue": [0.04, 0.20, 0.60],
            "half_life_days": [10.0, 12.0, 15.0],
            "passed_all_filters": [True, True, True],
        }
    )
    res = apply_selection_rules(df_none, alpha=0.05, q=0.05)
    assert int(res["selected_naive"].sum()) == 1
    assert int(res["selected_bh"].sum()) == 0
    assert int(res["selected_by"].sum()) == 0

    ranks_bh = rank_surviving_pairs(res, "selected_bh")
    assert ranks_bh.isna().all()
    assert str(ranks_bh.dtype) == "Int64"

    # Empty DataFrame
    empty = pd.DataFrame(
        columns=["entity_a", "entity_b", "pvalue", "half_life_days", "passed_all_filters"]
    )
    res_empty = apply_selection_rules(empty, alpha=0.05, q=0.05)
    assert len(res_empty) == 0
    assert len(rank_surviving_pairs(res_empty, "selected_bh")) == 0


def test_ranking_order_and_no_truncation_at_twenty() -> None:
    """Rank all 25 surviving pairs 1..25 by EG p-value -> shorter half-life -> alphabetical."""
    rows = []
    # 1..4: test exact tie-breaking
    rows.append(
        {
            "entity_a": "AAA",
            "entity_b": "BBB",
            "pvalue": 0.001,
            "half_life_days": 20.0,
            "sel": True,
            "filt": True,
        }
    )
    rows.append(
        {
            "entity_a": "CCC",
            "entity_b": "DDD",
            "pvalue": 0.002,
            "half_life_days": 10.0,
            "sel": True,
            "filt": True,
        }
    )
    rows.append(
        {
            "entity_a": "EEE",
            "entity_b": "FFF",
            "pvalue": 0.002,
            "half_life_days": 5.0,
            "sel": True,
            "filt": True,
        }
    )
    # Exact tie on pvalue AND half_life -> alphabetical tie-break (BAA/CZZ before BAA/DZZ)
    rows.append(
        {
            "entity_a": "BAA",
            "entity_b": "DZZ",
            "pvalue": 0.003,
            "half_life_days": 8.0,
            "sel": True,
            "filt": True,
        }
    )
    rows.append(
        {
            "entity_a": "BAA",
            "entity_b": "CZZ",
            "pvalue": 0.003,
            "half_life_days": 8.0,
            "sel": True,
            "filt": True,
        }
    )
    # Filtered-out pair with even smaller p-value must get NA
    rows.append(
        {
            "entity_a": "ZZZ",
            "entity_b": "ZZY",
            "pvalue": 0.0001,
            "half_life_days": 4.0,
            "sel": True,
            "filt": False,
        }
    )
    # Add 20 more surviving pairs so total surviving = 25 (> 20, proving no truncation)
    for k in range(20):
        rows.append(
            {
                "entity_a": f"P{k:02d}",
                "entity_b": f"Q{k:02d}",
                "pvalue": 0.004 + 0.0005 * k,
                "half_life_days": 15.0 + k,
                "sel": True,
                "filt": True,
            }
        )

    df = pd.DataFrame(rows)
    ranks = rank_surviving_pairs(df, selected_col="sel", filter_col="filt")

    # Non-surviving row has NA
    assert pd.isna(ranks.iloc[5])

    # Exact top-5 tie-break ordering
    assert int(ranks.iloc[0]) == 1  # AAA/BBB: p=0.001
    assert int(ranks.iloc[2]) == 2  # EEE/FFF: p=0.002, hl=5.0
    assert int(ranks.iloc[1]) == 3  # CCC/DDD: p=0.002, hl=10.0
    assert int(ranks.iloc[4]) == 4  # BAA/CZZ: p=0.003, hl=8.0 (alphabetical before BAA/DZZ)
    assert int(ranks.iloc[3]) == 5  # BAA/DZZ: p=0.003, hl=8.0

    # All 25 surviving pairs ranked 1..25 without truncation at 20
    non_na = sorted(int(x) for x in ranks.dropna().tolist())
    assert non_na == list(range(1, 26))
    assert math.isclose(float(ranks.dropna().max()), 25.0)
