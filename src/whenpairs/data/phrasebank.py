"""Financial PhraseBank (75%-agree), Loughran-McDonald lexicon, and validated domain-set loaders."""

from __future__ import annotations

import hashlib
import re
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from sklearn.model_selection import train_test_split

from whenpairs.config import REPO_ROOT

LABEL2ID: dict[str, int] = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL: dict[int, str] = {0: "negative", 1: "neutral", 2: "positive"}
LABEL_NAMES: tuple[str, str, str] = ("negative", "neutral", "positive")

PHRASEBANK_ZIP_URL = (
    "https://huggingface.co/datasets/takala/financial_phrasebank/"
    "resolve/main/data/FinancialPhraseBank-v1.0.zip"
)
PHRASEBANK_MEMBER_75 = "FinancialPhraseBank-v1.0/Sentences_75Agree.txt"

LM_DICT_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1iq2RUf8qGFEAk1g8wQntP3habOnR3fXF&export=download&confirm=t"
)
LM_DICT_FILENAME = "Loughran-McDonald_MasterDictionary_1993-2025.csv"


def compute_file_sha256(path: Path) -> str:
    """Return hex SHA-256 digest for ``path``."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_sentence_text(text: str) -> str:
    """Canonical lowercase single-spaced normalization for exact deduplication."""
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def download_or_load_phrasebank_raw(
    raw_dir: Path | None = None,
    member: str = PHRASEBANK_MEMBER_75,
) -> tuple[pd.DataFrame, Path]:
    """Download (if not cached) and parse Financial PhraseBank ``Sentences_75Agree.txt``."""
    target_dir = raw_dir if raw_dir is not None else REPO_ROOT / "data" / "raw" / "nlp"
    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = target_dir / "FinancialPhraseBank-v1.0.zip"

    if not zip_path.exists():
        resp = requests.get(PHRASEBANK_ZIP_URL, timeout=60)
        resp.raise_for_status()
        zip_path.write_bytes(resp.content)

    with zipfile.ZipFile(zip_path) as zf:
        raw_txt = zf.read(member).decode("iso-8859-1")

    rows: list[dict[str, Any]] = []
    for raw_line in raw_txt.splitlines():
        line = raw_line.strip()
        if not line or "@" not in line:
            continue
        sent, lbl = line.rsplit("@", 1)
        sent_clean = re.sub(r"\s+", " ", sent).strip()
        lbl_clean = lbl.strip().lower()
        if lbl_clean not in LABEL2ID:
            raise ValueError(f"Unexpected PhraseBank label: {lbl_clean!r}")
        rows.append(
            {
                "sentence": sent_clean,
                "label": lbl_clean,
                "label_id": LABEL2ID[lbl_clean],
            }
        )

    return pd.DataFrame(rows), zip_path


def download_or_load_lm_dictionary(
    raw_dir: Path | None = None,
) -> tuple[frozenset[str], frozenset[str], Path]:
    """Download (if not cached) and load official SRAF Loughran-McDonald Positive/Negative words."""
    target_dir = raw_dir if raw_dir is not None else REPO_ROOT / "data" / "raw" / "nlp"
    target_dir.mkdir(parents=True, exist_ok=True)
    csv_path = target_dir / LM_DICT_FILENAME

    if not csv_path.exists():
        resp = requests.get(LM_DICT_URL, timeout=60)
        resp.raise_for_status()
        csv_path.write_bytes(resp.content)

    lm_df = pd.read_csv(csv_path, usecols=["Word", "Negative", "Positive"])
    neg_words = frozenset(
        lm_df.loc[lm_df["Negative"] > 0, "Word"].astype(str).str.strip().str.lower().tolist()
    )
    pos_words = frozenset(
        lm_df.loc[lm_df["Positive"] > 0, "Word"].astype(str).str.strip().str.lower().tolist()
    )
    if not neg_words or not pos_words:
        raise ValueError(f"Loughran-McDonald dictionary at {csv_path} has empty word lists.")
    return pos_words, neg_words, csv_path


def build_phrasebank_splits(
    raw_df: pd.DataFrame,
    seed: int = 42,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    deduplicate_before_split: bool = True,
    group_near_duplicates: bool = True,
    minhash_num_perm: int = 128,
    near_duplicate_jaccard_threshold: float = 0.80,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Deduplicate PhraseBank BEFORE group-aware stratified 70/15/15 train/val/test splitting.

    Returns ``(splits_df, stats_dict)`` where ``splits_df`` has columns:
    ``pb_id, sentence, label, label_id, split, norm_sha256``.
    """
    if abs((train_frac + val_frac + test_frac) - 1.0) > 1e-9:
        raise ValueError("Split fractions must sum to 1.0.")

    df = raw_df.copy().reset_index(drop=True)
    df["norm_text"] = df["sentence"].map(normalize_sentence_text)
    df["norm_sha256"] = [
        hashlib.sha256(t.encode("utf-8")).hexdigest() for t in df["norm_text"].tolist()
    ]
    n_raw = len(df)
    n_exact_dups_dropped = 0
    n_conflicting_dups = 0

    if deduplicate_before_split:
        # Check if any exact duplicate carries conflicting labels
        label_nunique = df.groupby("norm_sha256")["label"].nunique()
        conflicting_hashes = set(label_nunique[label_nunique > 1].index)
        n_conflicting_dups = len(conflicting_hashes)
        if conflicting_hashes:
            df = df[~df["norm_sha256"].isin(conflicting_hashes)].copy()
        before = len(df)
        df = df.drop_duplicates(subset=["norm_sha256"], keep="first").reset_index(drop=True)
        n_exact_dups_dropped = before - len(df)

    n_near_dup_clusters = 0
    if group_near_duplicates and len(df) >= 20:
        from whenpairs.eval.leakage import find_internal_near_duplicate_groups

        groups = find_internal_near_duplicate_groups(
            df["sentence"].tolist(),
            num_perm=minhash_num_perm,
            jaccard_threshold=near_duplicate_jaccard_threshold,
        )
        df["_group_id"] = groups
        grp_df = (
            df.groupby("_group_id", sort=True)
            .agg(label_id=("label_id", "first"), size=("label_id", "size"))
            .reset_index()
        )
        n_near_dup_clusters = int((grp_df["size"] > 1).sum())
        g_ids = grp_df["_group_id"].to_numpy()
        g_y = grp_df["label_id"].to_numpy()
        g_train, g_temp, _, g_y_temp = train_test_split(
            g_ids,
            g_y,
            test_size=(val_frac + test_frac),
            stratify=g_y,
            random_state=seed,
        )
        rel_test = test_frac / (val_frac + test_frac)
        g_val, g_test = train_test_split(
            g_temp,
            test_size=rel_test,
            stratify=g_y_temp,
            random_state=seed,
        )
        split_map: dict[int, str] = {}
        for g in g_train:
            split_map[int(g)] = "train"
        for g in g_val:
            split_map[int(g)] = "val"
        for g in g_test:
            split_map[int(g)] = "test"
        df["split"] = df["_group_id"].map(split_map)
        df = df.drop(columns=["_group_id"])
    else:
        idx_all = df.index.to_numpy()
        y_all = df["label_id"].to_numpy()

        idx_train, idx_temp, _, y_temp = train_test_split(
            idx_all,
            y_all,
            test_size=(val_frac + test_frac),
            stratify=y_all,
            random_state=seed,
        )
        rel_test = test_frac / (val_frac + test_frac)
        idx_val, idx_test = train_test_split(
            idx_temp,
            test_size=rel_test,
            stratify=y_temp,
            random_state=seed,
        )

        split_col = pd.Series("", index=df.index, dtype="object")
        split_col.iloc[idx_train] = "train"
        split_col.iloc[idx_val] = "val"
        split_col.iloc[idx_test] = "test"
        df["split"] = split_col

    df["pb_id"] = [f"PB{i + 1:04d}" for i in range(len(df))]

    out = df[["pb_id", "sentence", "label", "label_id", "split", "norm_sha256"]].copy()
    stats = {
        "n_raw": int(n_raw),
        "n_exact_dups_dropped": int(n_exact_dups_dropped),
        "n_conflicting_dups_dropped": int(n_conflicting_dups),
        "n_near_dup_clusters_grouped": int(n_near_dup_clusters),
        "n_unique": int(len(out)),
        "n_train": int((out["split"] == "train").sum()),
        "n_val": int((out["split"] == "val").sum()),
        "n_test": int((out["split"] == "test").sum()),
    }
    return out, stats


def validate_and_load_domain_set(
    labelled_path: Path,
    blind_path: Path,
    key_path: Path,
    expected_rows: int = 180,
) -> pd.DataFrame:
    """Validate the hand-labelled domain 8-K CSV against the blind sheet and key file.

    Enforces:
    1. Exact row count (``expected_rows``).
    2. Exact column names ``['sentence_id', 'sentence', 'label']``.
    3. 100% identical ``sentence_id`` and ``sentence`` text vs. ``blind_path``.
    4. All labels strictly in ``{'negative', 'neutral', 'positive'}`` with no blanks/NaNs.
    5. Exact 1-to-1 alignment with ``key_path`` IPW sampling weights.
    """
    blind_df = pd.read_csv(blind_path, keep_default_na=False)
    labelled_df = pd.read_csv(labelled_path, keep_default_na=False)
    key_df = pd.read_csv(key_path)

    if len(labelled_df) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} rows in {labelled_path}, found {len(labelled_df)}."
        )
    if list(labelled_df.columns) != ["sentence_id", "sentence", "label"]:
        raise ValueError(f"Unexpected columns in {labelled_path}: {list(labelled_df.columns)}")
    if labelled_df["sentence_id"].tolist() != blind_df["sentence_id"].tolist():
        raise ValueError("sentence_id order/values in labelled CSV do not match blind sheet.")
    if labelled_df["sentence"].tolist() != blind_df["sentence"].tolist():
        raise ValueError("Sentence text in labelled CSV does not match blind sheet.")
    if labelled_df["sentence_id"].tolist() != key_df["sentence_id"].tolist():
        raise ValueError("sentence_id in labelled CSV does not match domain_8k_key.csv.")

    raw_labels = labelled_df["label"].astype(str)
    norm_labels = raw_labels.str.strip().str.lower()
    invalid = sorted(set(norm_labels) - set(LABEL2ID.keys()))
    if invalid:
        raise ValueError(f"Invalid labels found in {labelled_path}: {invalid}")
    if not (raw_labels == norm_labels).all():
        raise ValueError("Labels in labelled CSV contain unstripped whitespace or uppercase.")

    merged = labelled_df.merge(
        key_df[
            [
                "sentence_id",
                "stratum",
                "N_stratum",
                "n_stratum",
                "ipw_weight",
                "ticker",
                "cik",
                "sector",
                "filing_date",
                "usable_open_date",
                "eligible_items",
                "source_part",
            ]
        ],
        on="sentence_id",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != expected_rows:
        raise ValueError("Merge with domain_8k_key.csv did not preserve all rows.")

    merged["label_id"] = merged["label"].map(LABEL2ID).astype(int)
    return merged


def write_nlp_manifest(
    tracked_files: list[Path],
    manifest_path: Path,
) -> Path:
    """Write SHA-256 manifest freezing raw PhraseBank, LM dictionary, splits, and domain labels."""
    lines = ["# sha256  relpath  rows_or_bytes  extra"]
    for fpath in sorted(tracked_files):
        if not fpath.exists():
            raise FileNotFoundError(f"Manifest file missing: {fpath}")
        digest = compute_file_sha256(fpath)
        sz = fpath.stat().st_size
        if fpath.suffix == ".parquet":
            nrows = len(pd.read_parquet(fpath))
            extra = f"rows={nrows} bytes={sz}"
        elif fpath.suffix == ".csv":
            nrows = len(pd.read_csv(fpath))
            extra = f"rows={nrows} bytes={sz}"
        else:
            extra = f"bytes={sz}"
        try:
            rel = fpath.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            rel = fpath.name
        lines.append(f"{digest}  {rel}  {extra}")

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest_path
