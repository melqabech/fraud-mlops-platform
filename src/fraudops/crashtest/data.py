"""Variables hors ligne (DuckDB) et fabrication d'un flux simulé à partir de jours réels de PaySim.

Pourquoi un flux recomposé ? Le flux d'origine (jours 14-31) contient déjà une rupture au jour 18 :
impossible d'y isoler l'effet d'une panne provoquée. On repart donc de jours de même régime (12-17),
coupés en parts disjointes : une transaction n'apparaît qu'une fois, il n'y a pas de fuite entre
l'apprentissage et l'évaluation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def build_features(csv: str | Path, out: str | Path) -> Path:
    """Mêmes définitions que gold.fct_scoring_features (dbt), calculées en quelques secondes."""
    import duckdb

    c = duckdb.connect()
    c.execute(f"""create table t as
        select row_number() over () as tx_id, step, ((step - 1) // 24 + 1)::int as day,
               ((step - 1) % 24)::int as hour_of_day, type, amount, nameDest as d,
               oldbalanceDest as oldbalance_dest, isFraud::int as is_fraud
        from read_csv('{csv}', header = true, parallel = false)""")
    c.execute("create table a as select d, day, count(*) as n, sum(amount) as s from t group by 1, 2")
    c.execute("""create table h as
        select d, day, coalesce(sum(n) over w, 0)::double as dest_n_tx_prev,
               coalesce(sum(s) over w, 0)::double as dest_amount_prev,
               (count(*) over w)::double as dest_days_active_prev
        from a window w as (partition by d order by day rows between unbounded preceding and 1 preceding)""")
    c.execute(f"""copy (
        select tx_id, day, step, hour_of_day, (type = 'TRANSFER')::int as is_transfer, amount,
               ln(1 + amount) as log_amount, oldbalance_dest, (oldbalance_dest = 0)::int as dest_balance_zero,
               dest_n_tx_prev, dest_amount_prev, dest_days_active_prev,
               (dest_n_tx_prev = 0)::int as dest_is_new, is_fraud
        from t join h using (d, day) where type in ('TRANSFER', 'CASH_OUT') order by tx_id
        ) to '{out}' (format parquet)""")
    return Path(out)


def _split(df: pd.DataFrame, days: tuple[int, int], k: int, rng: np.random.Generator) -> list[pd.DataFrame]:
    out = []
    for day in range(days[0], days[1] + 1):
        g = df[df["day"] == day]
        part = rng.permutation(len(g)) % k
        out += [g[part == i] for i in range(k)]
    return [out[i] for i in rng.permutation(len(out))]


def make_stream(gold: pd.DataFrame, cfg: dict, seed: int) -> dict[int, pd.DataFrame]:
    """Jours simulés 1..n_days, précédés de jours étiquetés 0, -1, -2...

    Chaque table garde `true_amount` : une panne peut fausser le montant VU par le modèle, jamais
    l'argent réellement perdu.
    """
    s, rng = cfg["stream"], np.random.default_rng(seed)
    stream = _split(gold, s["source_days"], s["splits"], rng)[: s["n_days"]]
    history = _split(gold, s["history_days"], s["splits"], rng)[: s["n_history"]]
    days = {i + 1: g for i, g in enumerate(stream)} | {-i: g for i, g in enumerate(history)}
    return {d: g.assign(source_day=g["day"], day=d, true_amount=g["amount"]).sort_values("step").reset_index(drop=True)
            for d, g in days.items()}


def inject(days: dict[int, pd.DataFrame], name: str, gold: pd.DataFrame, cfg: dict,
           seed: int) -> dict[int, pd.DataFrame]:
    """Applique une panne à partir de `failure_day` et rend un nouveau flux."""
    s, rng = cfg["stream"], np.random.default_rng(10_000 + seed)
    kind = cfg["failures"][name]["famille"]
    start = s["failure_day"]
    end = start + s["data_failure_days"] - 1 if kind == "donnees" else s["n_days"]
    lo, hi = s["extra_fraud_days"]
    pool = gold[gold["day"].between(lo, hi) & (gold["is_fraud"] == 1)]
    pool = pool.iloc[rng.permutation(len(pool))]
    used, out = 0, dict(days)
    for d in range(start, end + 1):
        g = days[d].copy()
        fraud = (g["is_fraud"] == 1).to_numpy()
        if name == "unite":
            g["amount"] = g["amount"] * 100
            g["log_amount"] = np.log1p(g["amount"])
        elif name == "historique":
            g[["dest_n_tx_prev", "dest_amount_prev", "dest_days_active_prev"]] = 0.0
            g["dest_is_new"] = 1
        elif name == "solde":
            g["oldbalance_dest"], g["dest_balance_zero"] = 0.0, 1
        elif name == "heure":
            g["hour_of_day"] = (g["hour_of_day"] + 1) % 24
        elif name == "horaires":
            g.loc[fraud, "hour_of_day"] = rng.choice(g.loc[~fraud, "hour_of_day"], fraud.sum())
        elif name == "fractionnement":
            small = g[fraud].loc[lambda x: x.index.repeat(5)]
            small = small.assign(amount=small["amount"] / 5, true_amount=small["true_amount"] / 5)
            small["log_amount"] = np.log1p(small["amount"])
            g = pd.concat([g[~fraud], small])
        elif name == "attaque":
            n = 2 * int(fraud.sum())
            extra = pool.iloc[used: used + n]
            used += n
            g = pd.concat([g, extra.assign(source_day=extra["day"], day=d, true_amount=extra["amount"])])
        elif name == "effondrement":
            g = g[fraud | (rng.random(len(g)) < 0.10)]
        elif name != "temoin":
            raise ValueError(f"panne inconnue : {name}")
        # ordre d'arrivée dans la journée : c'est lui qui remplit la file de vérification
        g = g.assign(_o=rng.random(len(g))).sort_values(["hour_of_day", "_o"])
        out[d] = g.drop(columns="_o").reset_index(drop=True)
    return out
