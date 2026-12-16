"""Configuration loading, SEC User-Agent env lookup, and strict held-out cut-off enforcement."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"


def load_dotenv(env_path: Path | None = None) -> dict[str, str]:
    """Load simple KEY=VALUE pairs from a local .env file without overwriting existing env vars."""
    path = env_path if env_path is not None else (REPO_ROOT / ".env")
    loaded: dict[str, str] = {}
    if not path.exists():
        return loaded
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            loaded[key] = val
            os.environ.setdefault(key, val)
    return loaded


def get_sec_user_agent(
    configs_dir: Path = CONFIGS_DIR,
    env_path: Path | None = None,
) -> str:
    """Return SEC EDGAR User-Agent (name + email) strictly from .env / environment variable."""
    load_dotenv(env_path=env_path)
    cfg = load_yaml("filings.yaml", configs_dir=configs_dir)
    env_var = str(cfg.get("edgar", {}).get("user_agent_env_var", "SEC_USER_AGENT"))
    ua = os.environ.get(env_var, "").strip()
    if not ua or "@" not in ua:
        raise RuntimeError(
            f"Missing valid SEC EDGAR User-Agent in environment variable '{env_var}'. "
            "Set it in local git-ignored .env (see .env.example)."
        )
    return ua


def load_yaml(name: str, configs_dir: Path = CONFIGS_DIR) -> dict[str, Any]:
    """Load a YAML configuration file from configs/."""
    path = configs_dir / name
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {path}, got {type(data).__name__}")
    return data


def get_development_cutoff(configs_dir: Path = CONFIGS_DIR) -> date:
    """Return the inclusive last development date from configs/universe.yaml."""
    cfg = load_yaml("universe.yaml", configs_dir=configs_dir)
    return date.fromisoformat(str(cfg["periods"]["development_end"]))


def enforce_dev_cutoff(
    requested_end: date | str,
    allow_heldout: bool = False,
    configs_dir: Path = CONFIGS_DIR,
) -> date:
    """Reject any data request beyond the development cut-off unless explicitly unlocked."""
    end_dt = date.fromisoformat(requested_end) if isinstance(requested_end, str) else requested_end
    cutoff = get_development_cutoff(configs_dir=configs_dir)
    if not allow_heldout and end_dt > cutoff:
        raise ValueError(
            f"Requested end date {end_dt.isoformat()} exceeds development cut-off "
            f"{cutoff.isoformat()}. Held-out data cannot be loaded before the freeze tag."
        )
    return end_dt
