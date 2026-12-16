"""Module 5: 8-K sentence extraction and sentiment models (M0 TF-IDF, M1 LM, M2 BERT)."""

from whenpairs.nlp.sentences import (
    assign_item_stratum,
    digit_symbol_ratio,
    extract_eligible_sentences,
    is_eligible_sentence,
    sample_blind_domain_set,
)

__all__ = [
    "assign_item_stratum",
    "digit_symbol_ratio",
    "extract_eligible_sentences",
    "is_eligible_sentence",
    "sample_blind_domain_set",
]
