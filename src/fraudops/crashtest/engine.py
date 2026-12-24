"""Rejoue le cycle quotidien de la plateforme en mémoire, avec une règle de réaction au choix.

Le code de décision est celui de la plateforme (costs, drift, train) : seuls PostgreSQL, dbt, MLflow et
Airflow sont contournés, pour rejouer des centaines de cycles. Chronologie d'un jour : scorer avec le
champion en place, mesurer la dérive, recevoir les étiquettes du jour J - délai, promouvoir ou rejeter
le challenger, puis réentraîner si la règle le demande. Une décision prise le soir du jour J ne
s'applique qu'au jour J + 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from ..costs import (
    ACCEPT,
    CostParams,
    Thresholds,
    cap_reviews,
    decide,
    decide_capped,
    evaluate_decisions,
    optimise_thresholds,
    transaction_costs,
)
from ..drift import psi
from ..train import day_balanced_weights, fit_lgbm, score


@dataclass
class Model:
    name: str
    model: object
    features: list[str]
    thresholds: Thresholds
    reference: pd.DataFrame      # variables + score sur la validation (référence du PSI)
    recall: float                # part des fraudes repérées sur la validation (référence du CUSUM)
    born: int = 0
    use_if_down: bool = True     # modèle de secours : fait-il mieux que le champion privé de sa source ?

    def score(self, df: pd.DataFrame) -> np.ndarray:
        return score(self.model, df, self.features)


@dataclass
class Settings:
    """Hypothèses communes : la plateforme (config.yaml) et le crash-test (crashtest.yaml)."""

    cfg: dict
    ct: dict
    label_delay: int = 2
    cp: CostParams = field(init=False)

    def __post_init__(self):
        # le flux simulé est une fraction 1/splits du volume réel : la capacité de l'équipe aussi
        cap = self.cfg["costs"]["review_capacity_per_day"] / self.ct["stream"]["splits"]
        self.cp = CostParams.from_config(self.cfg, review_capacity_per_day=cap)


def fit(train, valid, features, st: Settings, name: str, born: int, cp: CostParams | None = None,
        balanced: bool = False, n_jobs: int = 1) -> Model:
    cp = cp or st.cp
    m = fit_lgbm(train, valid, features, st.cfg, day_balanced_weights(train["day"]) if balanced else None, n_jobs)
    m.set_params(n_jobs=1)               # un cœur par processus pour les scores aussi
    s = score(m, valid, features)
    th, metrics = optimise_thresholds(s, valid["is_fraud"], valid["true_amount"], cp, valid["day"].nunique(),
                                      st.cfg["thresholds"]["grid_size"], days=valid["day"])
    ref = valid[[c for c in st.cfg["features"]["deployed"]]].assign(score=s)
    return Model(name, m, features, th, ref.sample(min(len(ref), 50_000), random_state=0), metrics["recall"], born)


def bootstrap(gold: pd.DataFrame, st: Settings, n_jobs: int = 4) -> dict[str, Model]:
    """Champion v1 (mêmes jours que la plateforme) et un modèle de secours par source de données."""
    s, base = st.cfg["split"], st.cfg["features"]["deployed"]
    g = gold.assign(true_amount=gold["amount"])
    train, valid = g[g["day"].between(*s["train_days"])], g[g["day"].between(*s["valid_days"])]
    full = CostParams.from_config(st.cfg)     # jours complets : capacité complète
    models = {"champion": fit(train, valid, base, st, "v1", 0, full, n_jobs=n_jobs)}
    for group, cols in st.ct["backup"]["groups"].items():
        feats = [f for f in base if f not in cols]
        m = fit(train, valid, feats, st, f"secours sans {group}", 0, full, n_jobs=n_jobs)
        m.use_if_down = loss(m, valid, full) < loss(models["champion"], shuffled(valid, cols), full)
        models[group] = m
    return models


def loss(m: Model, df: pd.DataFrame, cp: CostParams) -> float:
    dec = decide_capped(m.score(df), m.thresholds, df["day"], df["tx_id"], cp.review_capacity_per_day)
    return float(transaction_costs(dec, df["is_fraud"], df["true_amount"], cp).sum())


def shuffled(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Source en panne, forme inconnue : ses colonnes sont mélangées entre transactions."""
    perm = np.random.default_rng(0).permutation(len(df))
    return df.assign(**{c: df[c].to_numpy()[perm] for c in cols})


class Cusum:
    """CUSUM sur la part des fraudes repérées : additionne les baisses, en écarts types binomiaux.

    PSI regarde toutes les transactions ; les fraudes en sont 0,15 %, donc un changement de méthode des
    fraudeurs y est invisible. Le CUSUM regarde les fraudes elles-mêmes, mais seulement après étiquetage.
    """

    def __init__(self, k: float, h: float):
        self.k, self.h, self.s = k, h, 0.0

    def update(self, caught: int, total: int, expected: float) -> bool:
        if total == 0:
            return False
        p = min(max(expected, 0.05), 0.95)
        z = (p - caught / total) / np.sqrt(p * (1 - p) / total)
        self.s = max(0.0, self.s + z - self.k)
        return self.s > self.h


def review_threshold(scores: np.ndarray, t_block: float, capacity: float) -> float:
    """Seuil de vérification qui aurait rempli la capacité la veille (budget au lieu d'un score fixe)."""
    s = np.sort(scores[scores < t_block])[::-1]
    return float(s[min(int(capacity), len(s)) - 1]) if len(s) else t_block


def use_spare(spare: Model, champion: Model, log_dec: dict, days: dict, bad: list[int], today: int,
              st: Settings) -> bool:
    """Secours ou champion ? D'abord l'avis du test de mélange fait au départ, puis, dès que 2 jours de
    panne sont étiquetés, le coût réellement mesuré des deux modèles sur ces jours."""
    seen = [x for x in bad if x + st.label_delay < today
            and (x, spare.name) in log_dec and (x, champion.name) in log_dec]
    if len(seen) < 2:
        return spare.use_if_down
    cost = {m.name: sum(transaction_costs(log_dec[x, m.name], days[x]["is_fraud"], days[x]["true_amount"], st.cp).sum()
                        for x in seen) for m in (spare, champion)}
    return cost[spare.name] < cost[champion.name]


def run(days: dict[int, pd.DataFrame], models: dict[str, Model], policy: dict, st: Settings,
        cache: dict | None = None) -> tuple[pd.DataFrame, list[dict]]:
    """Rejoue tout le flux. Rend une ligne par jour et la liste des événements.

    `cache` : modèles déjà entraînés et scores déjà calculés sur ce flux (deux règles qui réentraînent
    sur les mêmes jours obtiennent le même modèle, inutile de le refaire).
    """
    cache = {} if cache is None else cache
    cfg, ct, cp = st.cfg, st.ct, st.cp
    monitored = [c for c in cfg["drift"]["monitored"] if c != "score"]
    r, promo = cfg["retraining"], cfg["promotion"]
    lo, hi = ct["review_budget"]["low"], ct["review_budget"]["high"]
    n_days = max(days)
    champion, challenger = models["champion"], None
    down: frozenset[str] = frozenset()       # sources considérées en panne
    bad_days: set[int] = set()               # jours aux données suspectes : jamais utilisés pour réapprendre
    cusum = Cusum(ct["cusum"]["k"], ct["cusum"]["h"])
    review_t: dict[str, float] = {}
    log_dec: dict[tuple[int, str], np.ndarray] = {}
    events, rows = [], []

    def score_day(m: Model) -> np.ndarray:
        key = ("score", id(m.model), d)
        if key not in cache:
            cache[key] = m.score(days[d])
        return cache[key]

    def decide_day(m: Model, df: pd.DataFrame, s: np.ndarray) -> np.ndarray:
        th = m.thresholds
        if policy.get("adaptive_review") and m.name in review_t:
            th = Thresholds(min(review_t[m.name], th.t_block), th.t_block)
        return cap_reviews(decide(s, th), np.arange(len(df)), cp.review_capacity_per_day)

    for d in range(1, n_days + 1):
        df = days[d]
        # 1. décisions du jour (modèle de secours si une seule source est en panne et s'il est meilleur)
        spare = models[next(iter(down))] if len(down) == 1 else None
        active = champion
        if spare is not None and use_spare(spare, champion, log_dec, days, sorted(bad_days), d, st):
            active = spare
        scores = {active.name: score_day(active)}
        for m in (champion, challenger, spare):
            if m is not None and m.name not in scores:
                scores[m.name] = score_day(m)
        for m in {x.name: x for x in (active, champion, challenger, spare) if x is not None}.values():
            log_dec[d, m.name] = decide_day(m, df, scores[m.name])
            if policy.get("adaptive_review"):
                review_t.pop(m.name, None)
                asked = ((scores[m.name] >= m.thresholds.t_verify) & (scores[m.name] < m.thresholds.t_block)).sum()
                if not lo <= asked / cp.review_capacity_per_day <= hi:
                    review_t[m.name] = review_threshold(scores[m.name], m.thresholds.t_block,
                                                        cp.review_capacity_per_day)
        dec = log_dec[d, active.name]
        e = evaluate_decisions(dec, df["is_fraud"], df["true_amount"], cp)
        rows.append({"jour": d, "modele": active.name, **{k: e[k] for k in (
            "n", "n_fraud", "fraud_amount", "cost", "recall", "amount_recall", "n_review", "n_block",
            "n_false_block")}})
        log_dec[d, "actif"] = dec

        # 2. dérive du jour contre la référence du champion
        values = {c: psi(champion.reference[c], df[c], cfg["drift"]["bins"]) for c in monitored}
        values["score"] = psi(champion.reference["score"], scores[champion.name], cfg["drift"]["bins"])
        alerts = [c for c, v in values.items() if v >= cfg["drift"]["psi_alert"]]
        rows[-1].update(psi_max=max(values.values()), alertes=len(alerts))
        if alerts:
            events.append({"jour": d, "evenement": "alerte_psi", "detail": ",".join(alerts)})
        if policy.get("backup"):
            now = frozenset(g for g, cols in ct["backup"]["groups"].items()
                            if any(values.get(c, 0) >= ct["backup"]["psi_alert"] for c in cols))
            if now != down:
                events.append({"jour": d, "evenement": "secours" if now else "retour_normal",
                               "detail": ",".join(sorted(now))})
            down = now
            if down:
                bad_days.add(d)

        # 3. étiquettes du jour J - délai : performance du modèle actif, puis champion contre challenger
        lab = d - st.label_delay
        perf_alarm = False
        if policy.get("cusum") and lab >= 1 and lab not in bad_days:
            y = days[lab]["is_fraud"].to_numpy() == 1
            caught = int((log_dec[lab, "actif"][y] != ACCEPT).sum())
            perf_alarm = cusum.update(caught, int(y.sum()), champion.recall)
            if perf_alarm:
                events.append({"jour": d, "evenement": "alerte_cusum", "detail": f"{caught}/{int(y.sum())}"})
        if challenger is not None:
            shadow = [x for x in range(challenger.born + 1, lab + 1)]
            if len(shadow) >= promo["min_shadow_days"]:
                c = {m.name: sum(transaction_costs(log_dec[x, m.name], days[x]["is_fraud"],
                                                   days[x]["true_amount"], cp).sum() for x in shadow)
                     for m in (champion, challenger)}
                gain = 1 - c[challenger.name] / max(c[champion.name], 1e-9)
                ok = gain >= promo["min_relative_gain"]
                events.append({"jour": d, "evenement": "promotion" if ok else "rejet", "detail": f"{gain:.3f}"})
                if ok:
                    champion = challenger
                    cusum.s = 0.0
                challenger = None

        # 4. réentraînement
        if not policy.get("retrain") or challenger is not None:
            continue
        n_alert = len([c for c in alerts if c != "score"])
        reason = ("derive" if n_alert >= policy["min_alert_features"] or "score" in alerts
                  else "age" if d - champion.born >= r["max_champion_age_days"] else None)
        if policy.get("backup") and down:
            reason = None                    # données en panne : on ne réapprend pas dessus
        elif perf_alarm:
            reason = "performance"
        if reason is None:
            continue
        window = sorted((x for x in days if x <= lab and x not in bad_days), reverse=True)[: r["window_days"]][::-1]
        data = pd.concat([days[x] for x in window])
        cut = window[-r["valid_last_days"]]
        train, valid = data[data["day"] < cut], data[data["day"] >= cut]
        if valid["is_fraud"].sum() < 20 or train["is_fraud"].sum() < 50:
            continue
        key = tuple(window)
        if key not in cache:
            cache[key] = fit(train, valid, champion.features, st, "", d, balanced=r["day_balanced_weights"])
        challenger = replace(cache[key], name=f"v{d}", born=d)
        cusum.s = 0.0
        events.append({"jour": d, "evenement": "reentrainement", "detail": reason})
    return pd.DataFrame(rows), events


__all__ = ["Cusum", "Model", "Settings", "bootstrap", "review_threshold", "run"]
