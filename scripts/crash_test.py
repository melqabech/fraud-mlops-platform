"""Crash-test de la plateforme : pannes provoquées x règles de réaction x graines.

    python scripts/crash_test.py features data/raw/paysim.csv      # variables hors ligne (quelques secondes)
    python scripts/crash_test.py dev                               # graines de mise au point
    python scripts/crash_test.py eval                              # graines publiées dans le rapport
    python scripts/crash_test.py reel                              # les mêmes règles sur le vrai flux, jours 14-31
    python scripts/crash_test.py report                            # tableaux et figures

N'a pas besoin de PostgreSQL, MLflow ni Airflow. Les modèles sont entraînés sur un cœur chacun, avec un
processus par cœur disponible.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import multiprocessing as mp
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fraudops.config import load_config  # noqa: E402
from fraudops.crashtest import data as D  # noqa: E402
from fraudops.crashtest import engine as E  # noqa: E402

WORK = Path(os.environ.get("CRASHTEST_DIR", ROOT / "data" / "crashtest"))
TABLES = ROOT / "reports" / "tables"
CT = yaml.safe_load((ROOT / "configs" / "crashtest.yaml").read_text(encoding="utf-8"))
_gold = None


def gold() -> pd.DataFrame:
    global _gold
    if _gold is None:
        _gold = pd.read_parquet(WORK / "gold.parquet")
    return _gold


def one(job: tuple[str, int, int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Une panne et une graine, toutes les règles (elles partagent les modèles réentraînés)."""
    failure, seed, delay = job
    st = E.Settings(load_config(), CT, label_delay=delay)
    models = pickle.loads((WORK / "models.pkl").read_bytes())
    days = D.inject(D.make_stream(gold(), CT, seed), failure, gold(), CT, seed)
    cache, out, evs = {}, [], []
    for name, policy in CT["policies"].items():
        rows, events = E.run(days, models, policy, st, cache)
        keys = {"panne": failure, "regle": name, "graine": seed, "delai": delay}
        out.append(rows.assign(**keys))
        evs += [{**keys, **e} for e in events]
    return pd.concat(out), pd.DataFrame(evs)


def run_all(seeds: list[int], tag: str, delays: list[int]) -> None:
    t0 = time.time()
    if not (WORK / "models.pkl").exists():
        (WORK / "models.pkl").write_bytes(pickle.dumps(E.bootstrap(gold(), E.Settings(load_config(), CT))))
        print(f"modèles de départ prêts ({time.time() - t0:.0f} s)", flush=True)
    main, late = delays[0], delays[1:]
    jobs = [(f, s, main) for s in seeds for f in CT["failures"]]
    # étiquettes tardives : seulement le témoin et les pannes venues des fraudeurs, moitié des graines
    jobs += [(f, s, d) for d in late for s in seeds[: max(1, len(seeds) // 2)] for f, x in CT["failures"].items()
             if x["famille"] in ("aucune", "fraudeurs")]
    res = []
    # spawn et non fork : un processus copié après un entraînement LightGBM se bloque (verrous OpenMP)
    with ProcessPoolExecutor(os.cpu_count(), mp_context=mp.get_context("spawn")) as ex:
        for i, r in enumerate(ex.map(one, jobs), 1):
            res.append(r)
            if i % 4 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    pd.concat([r[0] for r in res]).to_csv(WORK / f"{tag}_jours.csv", index=False)
    pd.concat([r[1] for r in res]).to_csv(WORK / f"{tag}_evenements.csv", index=False)


def real(policy: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Une règle sur le vrai flux PaySim (jours 14 à 31), sans panne provoquée : jour simulé 1 = jour 14."""
    ct = CT | {"stream": CT["stream"] | {"splits": 1}}
    st = E.Settings(load_config(), ct, label_delay=CT["label_delays"][0])
    models = pickle.loads((WORK / "models.pkl").read_bytes())
    days = {}
    for d in range(7, 32):
        g = gold()[gold()["day"] == d]
        days[d - 13] = g.assign(source_day=d, day=d - 13, true_amount=g["amount"]).reset_index(drop=True)
    rows, events = E.run(days, models, CT["policies"][policy], st)
    keys = {"panne": "flux_reel", "regle": policy, "graine": 0, "delai": st.label_delay}
    return rows.assign(**keys), pd.DataFrame(events).assign(**keys)


def run_real() -> None:
    with ProcessPoolExecutor(os.cpu_count(), mp_context=mp.get_context("spawn")) as ex:
        res = list(ex.map(real, CT["policies"]))
    pd.concat([r[0] for r in res]).to_csv(WORK / "reel_jours.csv", index=False)
    pd.concat([r[1] for r in res]).to_csv(WORK / "reel_evenements.csv", index=False)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"
    WORK.mkdir(parents=True, exist_ok=True)
    if cmd == "features":
        print(D.build_features(sys.argv[2], WORK / "gold.parquet"))
    elif cmd == "dev":
        run_all(CT["dev_seeds"], "dev", CT["label_delays"][:1])
    elif cmd == "eval":
        run_all(CT["eval_seeds"], "eval", CT["label_delays"])
    elif cmd == "reel":
        run_real()
    elif cmd == "report":
        from fraudops.crashtest.report import build
        build(WORK, CT, ROOT / "reports")
    else:
        print(__doc__)
