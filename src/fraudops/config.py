"""Chargement de la configuration et des chemins."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

# pas de télémétrie sortante (MLflow, dbt) : environnement bancaire
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

ROOT = Path(os.environ.get("FRAUDOPS_ROOT", Path(__file__).resolve().parents[2]))
CONFIG_PATH = Path(os.environ.get("FRAUDOPS_CONFIG", ROOT / "configs" / "config.yaml"))
DBT_DIR = ROOT / "dbt" / "fraud_dbt"
REPORTS_DIR = ROOT / "reports"


@lru_cache(maxsize=1)
def load_config(path: str | None = None) -> dict:
    with open(path or CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def path(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p


def feature_list(cfg: dict | None = None, feature_set: str | None = None) -> list[str]:
    cfg = cfg or load_config()
    return list(cfg["features"][feature_set or cfg["features"]["feature_set"]])


def database_url() -> str:
    return os.environ.get("DATABASE_URL", "postgresql://fraud:fraud@localhost:5432/fraud")


def mlflow_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
