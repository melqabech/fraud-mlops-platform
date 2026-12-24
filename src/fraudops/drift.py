"""Suivi de dérive : PSI maison (transparent, testé) + rapport Evidently optionnel.

PSI = sum((p_cur - p_ref) * ln(p_cur / p_ref)) sur des classes définies par les
quantiles de la référence (ou par modalité pour les variables discrètes).
Repères usuels : < 0,10 stable ; 0,10–0,25 à surveiller ; > 0,25 dérive marquée.
"""

from __future__ import annotations

import logging
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
EPS = 1e-4


def _edges(ref: np.ndarray, bins: int) -> np.ndarray:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def psi(reference, current, bins: int = 10, discrete_max: int = 10) -> float:
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    values = np.unique(ref)
    if len(values) <= discrete_max:
        cats = np.union1d(values, np.unique(cur))
        p_ref = np.array([(ref == v).mean() for v in cats])
        p_cur = np.array([(cur == v).mean() for v in cats])
    else:
        edges = _edges(ref, bins)
        if len(edges) < 3:  # référence quasi constante
            edges = np.array([-np.inf, values.mean(), np.inf])
        p_ref = np.histogram(ref, edges)[0] / len(ref)
        p_cur = np.histogram(cur, edges)[0] / len(cur)
    p_ref, p_cur = np.clip(p_ref, EPS, None), np.clip(p_cur, EPS, None)
    return float(np.sum((p_cur - p_ref) * np.log(p_cur / p_ref)))


def status(value: float, warn: float, alert: float) -> str:
    if np.isnan(value):
        return "n/a"
    return "alert" if value >= alert else "warn" if value >= warn else "ok"


def psi_table(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str], cfg: dict) -> pd.DataFrame:
    d = cfg["drift"]
    rows = []
    for c in columns:
        v = psi(reference[c], current[c], bins=d["bins"])
        rows.append({"feature": c, "psi": v, "status": status(v, d["psi_warn"], d["psi_alert"])})
    return pd.DataFrame(rows)


def load_reference(run_id: str) -> pd.DataFrame:
    local = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="reference.parquet")
    return pd.read_parquet(local)


def evidently_report(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str], out_html: Path) -> Path | None:
    """Rapport HTML Evidently (dérive de données). Optionnel : ignoré si Evidently est absent."""
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
    except ImportError as e:  # pragma: no cover
        log.warning("Evidently indisponible (%s) : rapport HTML ignoré", e)
        return None
    report = Report([DataDriftPreset(columns=columns)])
    snapshot = report.run(current_data=current[columns], reference_data=reference[columns])
    out_html.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(out_html))
    return out_html
