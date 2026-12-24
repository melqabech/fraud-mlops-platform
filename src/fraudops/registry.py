"""Registre MLflow : alias champion / challenger / baseline et chargement des modèles."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

import mlflow
import mlflow.lightgbm
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from .config import load_config, mlflow_uri
from .costs import Thresholds

CHAMPION, CHALLENGER, BASELINE = "champion", "challenger", "baseline"


@dataclass
class LoadedModel:
    version: int
    model: object
    features: list[str]
    thresholds: Thresholds
    as_of_day: int
    run_id: str

    def predict(self, X):
        return self.model.predict_proba(X[self.features].astype("float64"))[:, 1]


def client() -> MlflowClient:
    mlflow.set_tracking_uri(mlflow_uri())
    return MlflowClient(mlflow_uri())


def model_name() -> str:
    return load_config()["model"]["registered_name"]


def alias_version(alias: str) -> int | None:
    try:
        return int(client().get_model_version_by_alias(model_name(), alias).version)
    except MlflowException:
        return None


def set_alias(alias: str, version: int) -> None:
    client().set_registered_model_alias(model_name(), alias, str(version))


def delete_alias(alias: str) -> None:
    try:
        client().delete_registered_model_alias(model_name(), alias)
    except MlflowException:
        pass


def version_info(version: int) -> dict:
    mv = client().get_model_version(model_name(), str(version))
    return {"version": int(mv.version), "run_id": mv.run_id, "tags": dict(mv.tags), "aliases": list(mv.aliases)}


@lru_cache(maxsize=32)
def load_version(version: int) -> LoadedModel:
    c = client()
    mv = c.get_model_version(model_name(), str(version))
    model = mlflow.lightgbm.load_model(f"models:/{model_name()}/{version}")
    tags = mv.tags
    return LoadedModel(
        version=int(version), model=model, features=json.loads(tags["features"]),
        thresholds=Thresholds(float(tags["t_verify"]), float(tags["t_block"])),
        as_of_day=int(tags["as_of_day"]), run_id=mv.run_id,
    )


def load_alias(alias: str) -> LoadedModel | None:
    v = alias_version(alias)
    return load_version(v) if v is not None else None
