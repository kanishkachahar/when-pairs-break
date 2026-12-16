"""Scaffold smoke tests and strict development cut-off enforcement tests."""

from datetime import date

import pytest

from whenpairs.config import enforce_dev_cutoff, get_development_cutoff, load_yaml


def test_configs_load() -> None:
    universe = load_yaml("universe.yaml")
    strategy = load_yaml("strategy.yaml")
    filings = load_yaml("filings.yaml")
    nlp = load_yaml("nlp.yaml")

    assert universe["periods"]["development_end"] == "2021-12-31"
    assert universe["periods"]["heldout_start"] == "2022-01-01"
    assert strategy["hedge_ratio"]["beta_min"] == 0.2
    assert strategy["hedge_ratio"]["beta_max"] == 5.0
    assert strategy["execution"]["borrow_annual_rate"] == 0.01
    assert filings["edgar"]["user_agent_env_var"] == "SEC_USER_AGENT"
    assert "user_agent" not in filings["edgar"]
    assert nlp["models"]["m2_bert_pytorch"]["training_loop"] == "plain_pytorch"


def test_dev_cutoff_blocks_heldout() -> None:
    assert get_development_cutoff() == date(2021, 12, 31)
    assert enforce_dev_cutoff("2021-12-31") == date(2021, 12, 31)

    with pytest.raises(ValueError, match="exceeds development cut-off"):
        enforce_dev_cutoff("2022-01-01")
