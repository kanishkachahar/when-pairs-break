"""Exact and MinHash LSH near-duplicate leakage audit for PhraseBank splits and domain 8-K set."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd
from datasketch import MinHash, MinHashLSH

from whenpairs.data.phrasebank import normalize_sentence_text

_WORD_RE = re.compile(r"[a-z0-9]+")


def word_shingles(text: str, k: int = 3) -> set[str]:
    """Return word k-shingles (falling back to 1-shingles for texts shorter than k tokens)."""
    tokens = _WORD_RE.findall(normalize_sentence_text(text))
    if not tokens:
        return set()
    if len(tokens) < k:
        return set(tokens)
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def exact_jaccard(a: set[str], b: set[str]) -> float:
    """Compute exact Jaccard similarity between two shingle sets."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return float(len(a & b) / len(a | b))


def _build_minhash(shingles: set[str], num_perm: int) -> MinHash:
    mh = MinHash(num_perm=num_perm)
    for sh in sorted(shingles):
        mh.update(sh.encode("utf-8"))
    return mh


def find_cross_set_duplicates(
    texts_a: list[str],
    ids_a: list[str],
    texts_b: list[str],
    ids_b: list[str],
    num_perm: int = 128,
    jaccard_threshold: float = 0.80,
    shingle_k: int = 3,
) -> dict[str, Any]:
    """Find exact normalized matches and exact-Jaccard-verified MinHash LSH near-duplicates."""
    norm_a = [normalize_sentence_text(t) for t in texts_a]
    norm_b = [normalize_sentence_text(t) for t in texts_b]

    map_a: dict[str, list[str]] = {}
    for sid, nt in zip(ids_a, norm_a, strict=True):
        map_a.setdefault(nt, []).append(sid)

    exact_pairs: list[dict[str, Any]] = []
    for sid_b, nt_b, txt_b in zip(ids_b, norm_b, texts_b, strict=True):
        if nt_b in map_a:
            for sid_a in map_a[nt_b]:
                exact_pairs.append({"id_a": sid_a, "id_b": sid_b, "text": txt_b[:160]})

    # Build LSH index on set A using a conservative query threshold (threshold - 0.10)
    # and then filter strictly by exact Jaccard >= jaccard_threshold to avoid LSH false misses.
    lsh_thresh = max(0.50, jaccard_threshold - 0.10)
    lsh = MinHashLSH(threshold=lsh_thresh, num_perm=num_perm)
    shingles_a: dict[str, set[str]] = {}
    text_lookup_a: dict[str, str] = {}
    for sid_a, txt_a in zip(ids_a, texts_a, strict=True):
        sh = word_shingles(txt_a, k=shingle_k)
        shingles_a[sid_a] = sh
        text_lookup_a[sid_a] = txt_a
        if sh:
            lsh.insert(sid_a, _build_minhash(sh, num_perm))

    near_pairs: list[dict[str, Any]] = []
    for sid_b, txt_b in zip(ids_b, texts_b, strict=True):
        sh_b = word_shingles(txt_b, k=shingle_k)
        if not sh_b:
            continue
        candidates = lsh.query(_build_minhash(sh_b, num_perm))
        for sid_a in candidates:
            jac = exact_jaccard(shingles_a[sid_a], sh_b)
            if jac >= jaccard_threshold:
                near_pairs.append(
                    {
                        "id_a": sid_a,
                        "id_b": sid_b,
                        "jaccard": round(jac, 4),
                        "text_a": text_lookup_a[sid_a][:140],
                        "text_b": txt_b[:140],
                    }
                )

    near_pairs.sort(key=lambda r: (-float(r["jaccard"]), str(r["id_a"]), str(r["id_b"])))
    return {
        "n_set_a": len(texts_a),
        "n_set_b": len(texts_b),
        "exact_duplicate_pairs": len(exact_pairs),
        "near_duplicate_pairs_ge_threshold": len(near_pairs),
        "jaccard_threshold": float(jaccard_threshold),
        "minhash_num_perm": int(num_perm),
        "exact_examples": exact_pairs[:10],
        "near_examples": near_pairs[:10],
    }


def find_internal_near_duplicate_groups(
    texts: list[str],
    num_perm: int = 128,
    jaccard_threshold: float = 0.80,
    shingle_k: int = 3,
) -> list[int]:
    """Assign connected-component group IDs so near-duplicates stay in the same split."""
    n = len(texts)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(x: int, y: int) -> None:
        rx, ry = _find(x), _find(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)

    lsh_thresh = max(0.50, jaccard_threshold - 0.10)
    lsh = MinHashLSH(threshold=lsh_thresh, num_perm=num_perm)
    shingles_list = [word_shingles(t, k=shingle_k) for t in texts]
    mh_list = [_build_minhash(sh, num_perm) if sh else None for sh in shingles_list]

    for i, mh in enumerate(mh_list):
        if mh is not None:
            lsh.insert(str(i), mh)

    for i, mh in enumerate(mh_list):
        if mh is None:
            continue
        for cand_str in lsh.query(mh):
            j = int(cand_str)
            if j <= i:
                continue
            if exact_jaccard(shingles_list[i], shingles_list[j]) >= jaccard_threshold:
                _union(i, j)

    return [_find(i) for i in range(n)]


def audit_nlp_leakage(
    phrasebank_splits_df: pd.DataFrame,
    domain_df: pd.DataFrame,
    num_perm: int = 128,
    jaccard_threshold: float = 0.80,
) -> dict[str, Any]:
    """Run exact + MinHash LSH leakage audit across PhraseBank splits and domain 8-K set."""
    pb_train = phrasebank_splits_df[phrasebank_splits_df["split"] == "train"]
    pb_val = phrasebank_splits_df[phrasebank_splits_df["split"] == "val"]
    pb_test = phrasebank_splits_df[phrasebank_splits_df["split"] == "test"]

    return {
        "phrasebank_train_vs_val": find_cross_set_duplicates(
            pb_train["sentence"].tolist(),
            pb_train["pb_id"].tolist(),
            pb_val["sentence"].tolist(),
            pb_val["pb_id"].tolist(),
            num_perm=num_perm,
            jaccard_threshold=jaccard_threshold,
        ),
        "phrasebank_train_vs_test": find_cross_set_duplicates(
            pb_train["sentence"].tolist(),
            pb_train["pb_id"].tolist(),
            pb_test["sentence"].tolist(),
            pb_test["pb_id"].tolist(),
            num_perm=num_perm,
            jaccard_threshold=jaccard_threshold,
        ),
        "phrasebank_val_vs_test": find_cross_set_duplicates(
            pb_val["sentence"].tolist(),
            pb_val["pb_id"].tolist(),
            pb_test["sentence"].tolist(),
            pb_test["pb_id"].tolist(),
            num_perm=num_perm,
            jaccard_threshold=jaccard_threshold,
        ),
        "phrasebank_all_vs_domain_8k": find_cross_set_duplicates(
            phrasebank_splits_df["sentence"].tolist(),
            phrasebank_splits_df["pb_id"].tolist(),
            domain_df["sentence"].tolist(),
            domain_df["sentence_id"].tolist(),
            num_perm=num_perm,
            jaccard_threshold=jaccard_threshold,
        ),
    }
