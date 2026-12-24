"""CLI : python -m fraudops <commande> [--day N].

Chaque commande correspond à une tâche du DAG Airflow, ce qui permet de rejouer
une étape isolément (idempotente) depuis le terminal.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="fraudops")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init-db", help="crée les schémas bronze / monitoring")
    sub.add_parser("prepare-landing", help="découpe PaySim en lots quotidiens")
    sub.add_parser("bootstrap", help="charge l'historique, entraîne et déploie le champion v1")
    for name in ("ingest", "dbt", "score", "drift", "evaluate", "retrain", "promote", "run-day"):
        sp = sub.add_parser(name)
        sp.add_argument("--day", type=int, required=True)
        if name == "drift":
            sp.add_argument("--html", action="store_true", help="génère aussi le rapport Evidently")
        if name == "retrain":
            sp.add_argument("--force", default=None, help="force un réentraînement avec ce motif")
    sim = sub.add_parser("simulate", help="rejoue le flux quotidien jour par jour")
    sim.add_argument("--from-day", type=int, default=None)
    sim.add_argument("--to-day", type=int, default=None)
    sim.add_argument("--html-days", type=int, nargs="*", default=[])
    sub.add_parser("report", help="tables, figures et results.json")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s")
    for noisy in ("mlflow", "alembic", "urllib3", "git"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    from . import db, ingest, lifecycle

    out = None
    if args.cmd == "init-db":
        db.init_schema()
    elif args.cmd == "prepare-landing":
        out = ingest.prepare_landing()
    elif args.cmd == "bootstrap":
        res = lifecycle.bootstrap()
        out = {"version": res["version"], "thresholds": res["thresholds"], "metrics": res["metrics"]}
    elif args.cmd == "ingest":
        out = lifecycle.ingest_day(args.day)
    elif args.cmd == "dbt":
        lifecycle.run_dbt(day=args.day)
    elif args.cmd == "score":
        out = lifecycle.score_day(args.day)
    elif args.cmd == "drift":
        out = lifecycle.drift_day(args.day, html=args.html).to_dict("records")
    elif args.cmd == "evaluate":
        out = lifecycle.evaluate_day(args.day).to_dict("records")
    elif args.cmd == "retrain":
        res = lifecycle.retrain(args.day, force_reason=args.force)
        out = None if res is None else {"version": res["version"], "thresholds": res["thresholds"]}
    elif args.cmd == "promote":
        out = lifecycle.compare_and_promote(args.day)
    elif args.cmd == "run-day":
        lifecycle.run_day(args.day)
    elif args.cmd == "simulate":
        lifecycle.simulate(args.from_day, args.to_day, tuple(args.html_days))
    elif args.cmd == "report":
        from . import report

        out = report.build_report()
    if out is not None:
        print(json.dumps(out, indent=2, default=str, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
