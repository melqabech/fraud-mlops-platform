"""Service de scoring FastAPI : accepter / vérifier / bloquer.

- Le champion décide ; le challenger (s'il existe) est scoré en shadow et seulement journalisé.
- Si la base des profils est indisponible, le service répond quand même (variables
  destinataire par défaut) et le signale (`features_degraded`), au lieu d'échouer.
- Chaque réponse est journalisée dans monitoring.api_predictions (tâche de fond).
- File de vérification plafonnée : au-delà de la capacité quotidienne, une demande de
  vérification ne peut pas être traitée et la transaction passe (compteur en mémoire,
  mono-processus : en production il serait partagé, par exemple dans la base).
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from typing import Literal, Protocol

import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..costs import ACCEPT, REVIEW, decide
from ..online_features import SCOPE_TYPES, build_features

log = logging.getLogger(__name__)


class Transaction(BaseModel):
    step: int = Field(ge=1, description="pas horaire PaySim (1 = première heure)")
    type: Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
    amount: float = Field(ge=0)
    name_orig: str | None = None
    name_dest: str
    oldbalance_org: float = Field(default=0.0, ge=0)
    oldbalance_dest: float = Field(ge=0)


class ScoreResponse(BaseModel):
    request_id: str
    decision: Literal["accepter", "verifier", "bloquer"]
    score: float | None
    model_version: int | None
    thresholds: dict | None
    in_scope: bool
    features_degraded: bool
    review_capacity_reached: bool = False
    latency_ms: float


class ModelStore(Protocol):
    def get(self, alias: str): ...
    def reload(self) -> dict: ...


class ProfileStore(Protocol):
    def get(self, name_dest: str) -> dict | None: ...


class MlflowModelStore:
    def __init__(self):
        self._models: dict = {}

    def reload(self) -> dict:
        from .. import registry

        registry.load_version.cache_clear()
        self._models = {a: registry.load_alias(a) for a in (registry.CHAMPION, registry.CHALLENGER)}
        return {a: (m.version if m else None) for a, m in self._models.items()}

    def get(self, alias: str):
        return self._models.get(alias)


class PostgresProfileStore:
    def get(self, name_dest: str) -> dict | None:
        from .. import db

        df = db.read_df("select dest_n_tx_prev, dest_amount_prev, dest_days_active_prev "
                        "from gold.dest_profile where name_dest = %s", (name_dest,))
        return None if df.empty else df.iloc[0].to_dict()


class PostgresPredictionLogger:
    def __call__(self, row: dict) -> None:
        from .. import db

        try:
            db.copy_df(pd.DataFrame([row]), "monitoring.api_predictions")
        except Exception as e:  # la journalisation ne doit jamais casser le scoring
            log.warning("journalisation impossible : %s", e)


def create_app(models: ModelStore | None = None, profiles: ProfileStore | None = None,
               logger=None, review_capacity: float | None = None) -> FastAPI:
    def _load_models() -> None:
        try:
            app.state.models.reload()
        except Exception as e:  # le service reste up et répond 503 sur /v1/score
            log.error("chargement des modèles impossible : %s", e)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # chargement en arrière-plan : /health répond tout de suite, même si MLflow est lent ou absent
        threading.Thread(target=_load_models, daemon=True).start()
        yield

    app = FastAPI(title="Fraud scoring API (PaySim)", version="1.0.0", lifespan=lifespan,
                  description="Projet de portfolio : démonstration, pas un système opérationnel.")
    app.state.models = models if models is not None else MlflowModelStore()
    app.state.profiles = profiles if profiles is not None else PostgresProfileStore()
    app.state.logger = logger if logger is not None else PostgresPredictionLogger()
    if review_capacity is None:
        from ..config import load_config

        review_capacity = load_config()["costs"]["review_capacity_per_day"]
    app.state.review_capacity = review_capacity
    app.state.reviews_per_day = Counter()

    @app.get("/health")
    def health() -> dict:
        champ = app.state.models.get("champion")
        return {"status": "ok" if champ else "no_model", "champion_version": champ.version if champ else None}

    @app.get("/v1/model")
    def model_info() -> dict:
        out = {}
        for alias in ("champion", "challenger"):
            m = app.state.models.get(alias)
            out[alias] = None if m is None else {"version": m.version, "thresholds": m.thresholds.as_dict(),
                                                 "features": m.features, "trained_as_of_day": m.as_of_day}
        return out

    @app.post("/admin/reload")
    def reload() -> dict:
        return app.state.models.reload()

    @app.post("/v1/score", response_model=ScoreResponse)
    def score(tx: Transaction, background: BackgroundTasks) -> ScoreResponse:
        t0 = time.perf_counter()
        rid = str(uuid.uuid4())
        champ = app.state.models.get("champion")
        if champ is None:
            raise HTTPException(status_code=503, detail="aucun modèle champion chargé")
        if tx.type not in SCOPE_TYPES:
            resp = ScoreResponse(request_id=rid, decision=ACCEPT, score=None, model_version=None, thresholds=None,
                                 in_scope=False, features_degraded=False,
                                 latency_ms=(time.perf_counter() - t0) * 1000)
            return resp
        degraded = False
        try:
            profile = app.state.profiles.get(tx.name_dest)
        except Exception as e:
            log.warning("profil destinataire indisponible : %s", e)
            profile, degraded = None, True
        X = pd.DataFrame([build_features(tx.model_dump(), profile)])
        s = float(champ.predict(X)[0])
        decision = str(decide([s], champ.thresholds)[0])
        capacity_reached = False
        if decision == REVIEW:
            day = (tx.step - 1) // 24 + 1
            if app.state.reviews_per_day[day] >= app.state.review_capacity:
                decision, capacity_reached = ACCEPT, True
            else:
                app.state.reviews_per_day[day] += 1
        chall = app.state.models.get("challenger")
        s_ch = float(chall.predict(X)[0]) if chall else None
        d_ch = str(decide([s_ch], chall.thresholds)[0]) if chall else None
        latency = (time.perf_counter() - t0) * 1000
        background.add_task(app.state.logger, {
            "request_id": rid, "type": tx.type, "amount": tx.amount, "name_dest": tx.name_dest,
            "champion_version": champ.version, "champion_score": s, "decision": decision,
            "challenger_version": chall.version if chall else None, "challenger_score": s_ch,
            "challenger_decision": d_ch, "features_degraded": degraded, "latency_ms": latency,
        })
        return ScoreResponse(request_id=rid, decision=decision, score=s, model_version=champ.version,
                             thresholds=champ.thresholds.as_dict(), in_scope=True,
                             features_degraded=degraded, review_capacity_reached=capacity_reached,
                             latency_ms=latency)

    return app


app = create_app()
