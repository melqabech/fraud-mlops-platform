"""Entraînement, choix des seuils sur validation, suivi et enregistrement dans MLflow."""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path

import lightgbm as lgb
import mlflow
import mlflow.lightgbm
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.metrics import average_precision_score, roc_auc_score

from . import db
from .config import feature_list, load_config, mlflow_uri
from .costs import CostParams, optimise_thresholds

log = logging.getLogger(__name__)


def load_labeled(day_from: int, day_to: int, as_of_day: int) -> pd.DataFrame:
    """Transactions étiquetées des jours [day_from, day_to] dont l'étiquette est connue au jour `as_of_day`."""
    return db.read_df(
        "select * from gold.training_set where day between %s and %s and available_day <= %s",
        (day_from, day_to, as_of_day),
    )


def to_matrix(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    return df[features].astype("float64")


def day_balanced_weights(days: pd.Series) -> np.ndarray:
    """Chaque jour pèse autant, quel que soit son volume (les jours à faible volume ne sont pas noyés)."""
    counts = days.map(days.value_counts())
    w = 1.0 / counts.to_numpy(dtype=float)
    return w * len(w) / w.sum()


def fit_lgbm(train: pd.DataFrame, valid: pd.DataFrame, features: list[str], cfg: dict,
             weights: np.ndarray | None = None, n_jobs: int = 4) -> lgb.LGBMClassifier:
    params = dict(cfg["model"]["lgbm"])
    model = lgb.LGBMClassifier(**params, random_state=cfg["model"]["seed"], n_jobs=n_jobs, verbose=-1)
    model.fit(
        to_matrix(train, features), train["is_fraud"], sample_weight=weights,
        eval_X=(to_matrix(valid, features),), eval_y=(valid["is_fraud"],),
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(cfg["model"]["early_stopping_rounds"], verbose=False)],
    )
    return model


def score(model, df: pd.DataFrame, features: list[str]) -> np.ndarray:
    return model.predict_proba(to_matrix(df, features))[:, 1]


def train_and_register(train: pd.DataFrame, valid: pd.DataFrame, *, as_of_day: int, reason: str,
                       feature_set: str | None = None, day_balanced: bool = False,
                       register: bool = True, cfg: dict | None = None) -> dict:
    """Entraîne un modèle, choisit ses seuils sur `valid`, journalise tout dans MLflow.

    Renvoie un dict avec la version enregistrée, les seuils et les métriques de validation.
    """
    cfg = cfg or load_config()
    feature_set = feature_set or cfg["features"]["feature_set"]
    features = feature_list(cfg, feature_set)
    cp = CostParams.from_config(cfg)
    mlflow.set_tracking_uri(mlflow_uri())
    mlflow.set_experiment(cfg["model"]["experiment"])

    weights = day_balanced_weights(train["day"]) if day_balanced else None
    model = fit_lgbm(train, valid, features, cfg, weights)
    s_valid = score(model, valid, features)
    n_valid_days = valid["day"].nunique()
    th, m_valid = optimise_thresholds(s_valid, valid["is_fraud"], valid["amount"], cp, n_valid_days,
                                      cfg["thresholds"]["grid_size"], days=valid["day"])
    metrics = {
        "valid_pr_auc": average_precision_score(valid["is_fraud"], s_valid),
        "valid_roc_auc": roc_auc_score(valid["is_fraud"], s_valid),
        "valid_cost": m_valid["cost"],
        "valid_cost_no_model": m_valid["cost_no_model"],
        "valid_recall": m_valid["recall"],
        "valid_amount_recall": m_valid["amount_recall"],
        "valid_reviews_per_day": m_valid["reviews_per_day"],
        "best_iteration": float(model.best_iteration_ or model.n_estimators),
    }
    info = {
        "train_days": [int(train["day"].min()), int(train["day"].max())],
        "valid_days": [int(valid["day"].min()), int(valid["day"].max())],
        "as_of_day": as_of_day, "reason": reason, "feature_set": feature_set,
        "features": features, "thresholds": th.as_dict(), "day_balanced": day_balanced,
        "n_train": len(train), "n_train_fraud": int(train["is_fraud"].sum()),
    }
    with mlflow.start_run(run_name=f"day{as_of_day:02d}-{reason}") as run:
        mlflow.log_params({
            **{f"lgbm_{k}": v for k, v in cfg["model"]["lgbm"].items()},
            "feature_set": feature_set, "train_days": info["train_days"], "valid_days": info["valid_days"],
            "as_of_day": as_of_day, "reason": reason, "day_balanced": day_balanced,
            "t_verify": th.t_verify, "t_block": th.t_block, "label_delay_days": cfg["label_delay_days"],
            **{f"cost_{k}": v for k, v in cfg["costs"].items()},
        })
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ref = valid[features + ["day"]].copy()
            ref["score"] = s_valid
            ref.sample(min(len(ref), 200_000), random_state=0).to_parquet(tmp / "reference.parquet", index=False)
            pd.DataFrame({"feature": features, "gain": model.booster_.feature_importance("gain")}) \
                .sort_values("gain", ascending=False).to_csv(tmp / "feature_importance.csv", index=False)
            (tmp / "model_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
            mlflow.log_artifacts(str(tmp))
        X_ex = to_matrix(valid.head(50), features)
        model_info = mlflow.lightgbm.log_model(
            model, name="model", signature=infer_signature(X_ex, model.predict_proba(X_ex)[:, 1]),
            input_example=X_ex.head(3),
        )
        version = None
        if register:
            mv = mlflow.register_model(model_info.model_uri, cfg["model"]["registered_name"],
                                       tags={"t_verify": str(th.t_verify), "t_block": str(th.t_block),
                                             "feature_set": feature_set, "as_of_day": str(as_of_day),
                                             "reason": reason, "features": json.dumps(features)})
            version = int(mv.version)
    log.info("modèle entraîné (jour %d, %s) : version %s, PR-AUC valid %.3f, seuils %s",
             as_of_day, reason, version, metrics["valid_pr_auc"], th.as_dict())
    return {"version": version, "run_id": run.info.run_id, "thresholds": th.as_dict(),
            "metrics": metrics, "info": info, "model": model, "valid_scores": s_valid}
