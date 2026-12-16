"""Reproducible single-entrypoint runner for the frozen development pipeline (2010-2021).

Verifies SHA-256 manifests (data/MANIFEST.sha256, data/EDGAR_MANIFEST.sha256,
data/NLP_MANIFEST.sha256) before regenerating all development outputs in order.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

from whenpairs.config import REPO_ROOT


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest_hashes(manifest_path: Path, repo_root: Path = REPO_ROOT) -> int:
    """Verify every tracked file hash listed in ``manifest_path`` matches disk."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Required manifest not found: {manifest_path}")
    verified = 0
    for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        expected_sha, rel = parts[0], parts[1]
        cand: Path | None = None
        for probe in (
            repo_root / rel,
            repo_root / "data" / rel,
            repo_root / "data" / "processed" / rel,
        ):
            if probe.exists():
                cand = probe
                break
        if cand is None:
            raise FileNotFoundError(f"Manifest entry missing on disk: {rel}")
        actual = _sha256_file(cand)
        if actual != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {rel}: expected {expected_sha[:12]}, got {actual[:12]}"
            )
        verified += 1
    return verified


def _run_step(script_rel: str, extra_args: list[str] | None = None) -> None:
    cmd = [sys.executable, str(REPO_ROOT / script_rel)] + (extra_args or [])
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate all development tables/figures (2010-2021) from frozen manifests."
    )
    parser.add_argument(
        "--retrain-bert",
        action="store_true",
        help="Re-run full M2 BERT training + 200k sentence scoring instead of reusing checkpoint.",
    )
    parser.add_argument(
        "--skip-manifest-check",
        action="store_true",
        help="Skip SHA-256 pre-flight verification (not recommended).",
    )
    args = parser.parse_args()

    if not args.skip_manifest_check:
        for mf in (
            REPO_ROOT / "data" / "MANIFEST.sha256",
            REPO_ROOT / "data" / "EDGAR_MANIFEST.sha256",
            REPO_ROOT / "data" / "NLP_MANIFEST.sha256",
        ):
            n_ok = verify_manifest_hashes(mf)
            print(f"Verified {mf.name}: {n_ok} hashes OK.")

    _run_step("scripts/run_pairs_formation_dev.py")
    _run_step("scripts/run_backtest_dev.py")
    _run_step("scripts/run_eval_dev.py")
    if args.retrain_bert:
        _run_step("scripts/run_nlp_stage5b_dev.py")
    else:
        _run_step("scripts/recompute_stage5b_ece_and_rq3_cis.py")
    _run_step("scripts/run_module6_dev.py")
    print("\nDevelopment pipeline regeneration complete (2010-2021).")


if __name__ == "__main__":
    main()
