"""Étude hors ligne : cinq idées pour mieux détecter la fraude, comparées à la version 1.2.

    psql "$DATABASE_URL" -f scripts/etude_detection/variables.sql   # environ 2 min
    python scripts/etude_detection/etude.py                         # environ 6 min sur 4 cœurs

Entraînement sur les jours 1-7. Sur les jours 8-11, les seuils sont choisis sur trois jours et le
coût est mesuré sur le quatrième, à tour de rôle. Le test (jours 12-17) n'est jamais lu.
Une idée est retenue si elle réduit le coût d'au moins 5 % avec chacune des trois graines
(même seuil de 5 % que la promotion d'un challenger, configs/config.yaml).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # un cœur par entraînement, quatre en parallèle

import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fraudops import db
from fraudops.config import REPORTS_DIR, load_config
from fraudops.costs import (
    ACCEPT,
    BLOCK,
    REVIEW,
    CostParams,
    cap_reviews,
    decide,
    evaluate_decisions,
    optimise_thresholds,
)

CFG = load_config()
CP = CostParams.from_config(CFG)
BASE = CFG["features"]["deployed"]
SEEDS = (42, 1, 2)
MIN_GAIN = CFG["promotion"]["min_relative_gain"]

# modèle -> (variables ajoutées, un modèle par type, poids des fraudes selon le montant)
MODELS = {
    "reference": ([], False, None),
    "dest_heures": (["dest_n_today", "dest_amt_today"], False, None),
    "rafales": (["g_scope_1h", "g_big_1h", "g_big_3h", "g_big_24h"], False, None),
    "rafales_ratio": (["r_big_1h"], False, None),
    "par_type": ([], True, None),
    "habitudes_dest": (["amt_rel_dest"], False, None),
    "poids_log": ([], False, np.log1p),
    "poids_racine": ([], False, np.sqrt),
}
# ligne du tableau -> (idée, modèle, alpha) ; alpha : vérification classée par p x montant^alpha
VARIANTS = {
    "Version 1.2 (référence)": ("-", "reference", None),
    "Classement par p x montant": ("1", "reference", 1.0),
    "Classement par p x montant^0,5": ("1", "reference", 0.5),
    "Classement par p x montant^0,25": ("1", "reference", 0.25),
    "Activité du destinataire dans la journée": ("2", "dest_heures", None),
    "Rafales : nombre d'opérations": ("2", "rafales", None),
    "Rafales : part de gros transferts": ("2", "rafales_ratio", None),
    "Un modèle par type": ("3", "par_type", None),
    "Montant / habitude du destinataire": ("4", "habitudes_dest", None),
    "Poids log(montant)": ("5", "poids_log", None),
    "Poids racine(montant)": ("5", "poids_racine", None),
}


def load_data(path: Path) -> None:
    df = db.read_df("select * from study.f order by day, step, tx_id").drop(columns=["type"])
    assert df["day"].max() <= CFG["split"]["valid_days"][1], "l'étude ne doit pas lire le test"
    df = df.astype({c: "float64" for c in df.columns if c != "tx_id"})
    df["r_big_1h"] = df["g_big_1h"] / df["g_scope_1h"].clip(lower=1)
    n_prev = df["dest_n_tx_prev"].where(df["dest_n_tx_prev"] > 0)
    df["amt_rel_dest"] = df["amount"] / (df["dest_amount_prev"] / n_prev)
    df.to_parquet(path)


def fit_predict(train, valid, features, seed, weight=None) -> np.ndarray:
    w = None
    if weight is not None:
        fraud = (train["is_fraud"] == 1).to_numpy()
        z = weight(train["amount"].to_numpy()[fraud])
        w = np.ones(len(train))
        w[fraud] = z / z.mean()
    model = lgb.LGBMClassifier(**CFG["model"]["lgbm"], random_state=seed, n_jobs=1, verbose=-1)
    model.fit(train[features], train["is_fraud"], sample_weight=w,
              eval_X=(valid[features],), eval_y=(valid["is_fraud"],), eval_metric="average_precision",
              callbacks=[lgb.early_stopping(CFG["model"]["early_stopping_rounds"], verbose=False)])
    return model.predict_proba(valid[features])[:, 1]


def train_one(job) -> tuple[tuple[str, int], np.ndarray]:
    name, seed, path = job
    extra, by_type, weight = MODELS[name]
    df = pd.read_parquet(path)
    train, valid = df[df["day"] <= CFG["split"]["train_days"][1]], df[df["day"] >= CFG["split"]["valid_days"][0]]
    features = BASE + extra
    if not by_type:
        return (name, seed), fit_predict(train, valid, features, seed, weight)
    p = np.zeros(len(valid))
    features = [f for f in features if f != "is_transfer"]
    for t in (0, 1):
        m = (valid["is_transfer"] == t).to_numpy()
        p[m] = fit_predict(train[train["is_transfer"] == t], valid[m], features, seed)
    return (name, seed), p


def fit_ranked(p, rank, y, amount, day) -> tuple[float, float]:
    """Seuil de blocage sur p (mêmes contraintes que la v1.2), seuil de vérification sur `rank`."""
    n_days = len(np.unique(day))
    t_blocks = np.append(np.unique(np.quantile(p, 1 - np.geomspace(1e-5, 0.02, 150))), np.inf)
    t_verifies = np.unique(np.quantile(rank, 1 - np.geomspace(5e-4, 0.08, 250)))
    best_cost, best = np.inf, (np.inf, np.inf)
    for tb in t_blocks:
        blocked = p >= tb
        if any(y[blocked & (day == d)].sum() < CP.valid_block_precision * (blocked & (day == d)).sum() - 1e-9
               for d in np.unique(day)):
            continue
        order = np.argsort(-rank[~blocked], kind="stable")
        cum = np.append(0, np.cumsum((y * amount)[~blocked][order]))
        k = np.searchsorted(-rank[~blocked][order], -t_verifies, side="right")
        cost = ((1 - y[blocked]).sum() * CP.false_block_cost + CP.review_cost * k
                + cum[-1] - CP.review_catch_rate * cum[k])
        cost[k / n_days > CP.review_capacity_per_day] = np.inf
        if cost.min() < best_cost:
            best_cost, best = cost.min(), (t_verifies[cost.argmin()], tb)
    return best


def evaluate_one(job) -> dict:
    label, seed, p, path = job
    idea, _, alpha = VARIANTS[label]
    df = pd.read_parquet(path, columns=["day", "amount", "is_fraud"])
    df = df[df["day"] >= CFG["split"]["valid_days"][0]]
    y, amount, day = df["is_fraud"].to_numpy(), df["amount"].to_numpy(), df["day"].to_numpy()
    dec = np.empty(len(p), dtype=object)
    for d in np.unique(day):
        fit, held = day != d, day == d
        n_fit = len(np.unique(day[fit]))
        if alpha is None:
            th, _ = optimise_thresholds(p[fit], y[fit], amount[fit], CP, n_fit,
                                        CFG["thresholds"]["grid_size"], days=day[fit])
            raw = decide(p[held], th)
        else:
            rank = p * (amount / 1e5) ** alpha
            tv, tb = fit_ranked(p[fit], rank[fit], y[fit], amount[fit], day[fit])
            raw = np.where(p[held] >= tb, BLOCK, np.where(rank[held] >= tv, REVIEW, ACCEPT)).astype(object)
        dec[held] = cap_reviews(raw, np.arange(held.sum()), CP.review_capacity_per_day)
    m = evaluate_decisions(dec, y, amount, CP, len(np.unique(day)))
    return {"idee": idea, "variante": label, "graine": seed, "pr_auc": average_precision_score(y, p),
            "cout_M": m["cost"] / 1e6, "fraudes_reperees": m["recall"], "montant_intercepte": m["amount_recall"],
            "precision_alertes": m["precision_flagged"], "verifications_par_jour": m["reviews_per_day"],
            "faux_blocages_par_jour": m["n_false_block"] / len(np.unique(day))}


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(4) as ex:
        path = Path(tmp) / "donnees.parquet"
        load_data(path)
        preds = dict(ex.map(train_one, [(n, s, path) for s in SEEDS for n in MODELS]))
        res = pd.DataFrame(ex.map(evaluate_one, [(v, s, preds[VARIANTS[v][1], s], path)
                                                 for v in VARIANTS for s in SEEDS]))
    ref = res[res["idee"] == "-"].set_index("graine")["cout_M"]
    res["ecart_cout"] = res["cout_M"] / res["graine"].map(ref) - 1
    out = res.groupby(["idee", "variante"], sort=False).mean(numeric_only=True).drop(columns="graine")
    out["pire_ecart"] = res.groupby(["idee", "variante"], sort=False)["ecart_cout"].max()
    out["retenue"] = out["pire_ecart"] <= -MIN_GAIN
    out.reset_index().round(4).to_csv(REPORTS_DIR / "tables" / "etude_detection.csv", index=False)
    res.round(4).to_csv(REPORTS_DIR / "tables" / "etude_detection_par_graine.csv", index=False)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
