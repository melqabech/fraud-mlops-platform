"""Accès PostgreSQL (psycopg 3) : lecture en DataFrame et écriture rapide par COPY."""

from __future__ import annotations

import io
from contextlib import contextmanager

import pandas as pd
import psycopg

from .config import database_url

MONITORING_DDL = """
create schema if not exists bronze;
create schema if not exists monitoring;

create table if not exists bronze.raw_transactions (
    tx_id bigint, step int, type text, amount double precision,
    name_orig text, oldbalance_org double precision, newbalance_orig double precision,
    name_dest text, oldbalance_dest double precision, newbalance_dest double precision,
    is_flagged_fraud int, batch_day int, loaded_at timestamptz default now()
);
create table if not exists bronze.raw_fraud_labels (
    tx_id bigint, is_fraud int, tx_day int, available_day int, loaded_at timestamptz default now()
);
create table if not exists monitoring.batch_log (
    day int, stage text, status text, n_rows int, details jsonb, logged_at timestamptz default now()
);
create table if not exists monitoring.predictions (
    tx_id bigint, day int, model_version int, role text, score double precision, decision text
);
create index if not exists predictions_day_idx on monitoring.predictions (day, model_version);
create table if not exists monitoring.drift_metrics (
    day int, model_version int, feature text, psi double precision, status text,
    logged_at timestamptz default now()
);
create table if not exists monitoring.daily_eval (
    day int, model_version int, role text, n int, n_fraud int, fraud_amount double precision,
    cost double precision, recall double precision, amount_recall double precision,
    precision_flagged double precision, n_review int, n_block int, n_false_block int,
    evaluated_on int, logged_at timestamptz default now()
);
create table if not exists monitoring.model_events (
    day int, event text, model_version int, details jsonb, logged_at timestamptz default now()
);
create table if not exists monitoring.api_predictions (
    request_id text, received_at timestamptz default now(), type text, amount double precision,
    name_dest text, champion_version int, champion_score double precision, decision text,
    challenger_version int, challenger_score double precision, challenger_decision text,
    features_degraded boolean, latency_ms double precision
);
"""


@contextmanager
def connect(url: str | None = None):
    conn = psycopg.connect(url or database_url(), autocommit=True)
    try:
        yield conn
    finally:
        conn.close()


def execute(sql: str, params=None, url: str | None = None) -> None:
    with connect(url) as conn:
        conn.execute(sql, params)


def read_df(sql: str, params=None, url: str | None = None) -> pd.DataFrame:
    with connect(url) as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [d.name for d in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=cols)


def copy_df(df: pd.DataFrame, table: str, url: str | None = None) -> int:
    """Écrit un DataFrame dans `table` via COPY (colonnes du DataFrame = colonnes cibles)."""
    if df.empty:
        return 0
    buf = io.StringIO()
    df.to_csv(buf, index=False, header=False, na_rep="")
    buf.seek(0)
    cols = ", ".join(df.columns)
    with connect(url) as conn, conn.cursor() as cur:
        with cur.copy(f"copy {table} ({cols}) from stdin with (format csv, null '')") as cp:
            while chunk := buf.read(1 << 20):
                cp.write(chunk)
    return len(df)


def init_schema(url: str | None = None) -> None:
    execute(MONITORING_DDL, url=url)


def log_batch(day: int, stage: str, status: str, n_rows: int = 0, details: dict | None = None) -> None:
    import json

    execute(
        "insert into monitoring.batch_log (day, stage, status, n_rows, details) values (%s,%s,%s,%s,%s)",
        (day, stage, status, n_rows, json.dumps(details or {}, default=str)),
    )


def log_event(day: int, event: str, version: int | None, details: dict | None = None) -> None:
    import json

    execute(
        "insert into monitoring.model_events (day, event, model_version, details) values (%s,%s,%s,%s)",
        (day, event, version, json.dumps(details or {}, default=str)),
    )
