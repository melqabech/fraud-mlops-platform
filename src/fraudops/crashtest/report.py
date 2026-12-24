"""Tableaux et figures du crash-test, à partir des résultats bruts de scripts/crash_test.py."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

KEYS = ["delai", "panne", "regle", "graine"]
BLUE, ORANGE, GREEN, GREY = "#257de0", "#f47230", "#008a17", "#8c8c8c"
COLORS = {"figee": GREY, "actuelle": ORANGE, "sensible": "#f2a600", "nouvelle": BLUE}


def loss_rate(days: pd.DataFrame, lo: int, hi: int) -> pd.Series:
    """Coût total (fraude non évitée, vérifications, blocages à tort) en % du montant fraudé."""
    g = days[days["jour"].between(lo, hi)].groupby(KEYS)[["cost", "fraud_amount"]].sum()
    return 100 * g["cost"] / g["fraud_amount"]


def mean_ci(x: pd.Series) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
    return x.mean(), x.mean() - half, x.mean() + half


def summary(days: pd.DataFrame, ct: dict) -> pd.DataFrame:
    """Perte moyenne par panne et par règle, et écart apparié (même graine) avec le modèle figé."""
    s = ct["stream"]
    start, change, end = s["failure_day"], s["failure_day"] + s["data_failure_days"], s["n_days"]
    total, first, then = loss_rate(days, start, end), loss_rate(days, start, change - 1), loss_rate(days, change, end)
    rows = []
    for (delay, failure, rule), g in total.groupby(level=KEYS[:3]):
        frozen = total.loc[delay, failure, "figee"]
        d = g.droplevel(KEYS[:3]) - frozen
        m, lo, hi = mean_ci(d)
        rows.append({"delai": delay, "panne": failure, "regle": rule, "graines": len(g), "perte_pct": g.mean(),
                     "perte_10_premiers_jours": first.loc[delay, failure, rule].mean(),
                     "perte_ensuite": then.loc[delay, failure, rule].mean(),
                     "ecart_vs_figee": m, "ic_bas": lo, "ic_haut": hi, "graines_meilleures": int((d < 0).sum())})
    return pd.DataFrame(rows)


def versus(days: pd.DataFrame, ct: dict, a: str, b: str) -> pd.DataFrame:
    """Écart apparié entre deux règles, par panne."""
    t = loss_rate(days, ct["stream"]["failure_day"], ct["stream"]["n_days"])
    rows = []
    for (delay, failure), _ in t.groupby(level=KEYS[:2]):
        d = t.loc[delay, failure, a] - t.loc[delay, failure, b]
        m, lo, hi = mean_ci(d)
        rows.append({"delai": delay, "panne": failure, "ecart": m, "ic_bas": lo, "ic_haut": hi,
                     "graines_meilleures": int((d < 0).sum()), "graines": len(d)})
    return pd.DataFrame(rows)


def detection(days: pd.DataFrame, events: pd.DataFrame, ct: dict, rule: str = "nouvelle") -> pd.DataFrame:
    """Délai (jours) entre le début de la panne et la première alerte, par type de signal."""
    start, rows = ct["stream"]["failure_day"], []
    for (delay, failure), g in days[days["regle"] == rule].groupby(["delai", "panne"]):
        seeds = g["graine"].unique()
        e = events[(events["regle"] == rule) & (events["delai"] == delay) & (events["panne"] == failure)]
        row = {"delai": delay, "panne": failure, "graines": len(seeds)}
        for sig in ("alerte_psi", "alerte_cusum"):
            f = e[(e["evenement"] == sig) & (e["jour"] >= start)].groupby("graine")["jour"].min() - start
            row[f"{sig}_part"] = len(f) / len(seeds)
            row[f"{sig}_delai_median"] = f.median() if len(f) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def activity(events: pd.DataFrame, days: pd.DataFrame) -> pd.DataFrame:
    n = days.groupby(["delai", "panne", "regle"])["graine"].nunique()
    k = events.groupby(["delai", "panne", "regle", "evenement"]).size().unstack(fill_value=0)
    return k.div(n, axis=0).reindex(n.index).fillna(0).reset_index()


def build(work: Path, ct: dict, reports: Path, tag: str = "eval") -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    days = pd.read_csv(work / f"{tag}_jours.csv")
    events = pd.read_csv(work / f"{tag}_evenements.csv")
    out = {"crashtest_resume": summary(days, ct), "crashtest_detection": detection(days, events, ct),
           "crashtest_activite": activity(events, days),
           "crashtest_nouvelle_vs_actuelle": versus(days, ct, "nouvelle", "actuelle")}
    if (work / "reel_jours.csv").exists():      # vrai flux : jour simulé 1 = jour 14
        r = pd.read_csv(work / "reel_jours.csv").assign(jour=lambda x: x["jour"] + 13)
        out["crashtest_flux_reel"] = pd.concat(
            [(r[r["jour"].between(a, b)].groupby("regle")["cost"].sum() / 1e6).rename(f"jours_{a}_{b}")
             for a, b in ((14, 17), (18, 28), (29, 31), (14, 31))], axis=1).reindex(list(ct["policies"])).reset_index()
    for name, df in out.items():
        df.to_csv(reports / "tables" / f"{name}.csv", index=False, float_format="%.4g")

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.dpi": 150,
                         "savefig.bbox": "tight", "legend.frameon": False})
    main = ct["label_delays"][0]
    s = out["crashtest_resume"].query("delai == @main").set_index(["panne", "regle"])
    names = list(ct["failures"])
    show = [r for r in ct["policies"] if r != "sensible"]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    y = np.arange(len(names))[::-1]
    for i, r in enumerate(show):
        v = [s.loc[(f, r), "perte_pct"] for f in names]
        ax.barh(y + (1 - i) * 0.26, v, 0.23, color=COLORS[r], label=ct["policies"][r]["titre"])
        for yy, x in zip(y + (1 - i) * 0.26, v, strict=True):
            ax.text(x + 0.4, yy, f"{x:.1f}".replace(".", ","), va="center", fontsize=7.5, color="#444444")
    ax.set_yticks(y, [ct["failures"][f]["titre"] for f in names])
    ax.set_xlabel("perte, en % du montant fraudé (jours 6 à 30, moyenne des graines)")
    ax.set_title("Ce que coûte chaque panne selon la règle de réaction")
    ax.legend(loc="lower right")
    fig.savefig(reports / "figures" / "07_crashtest_pertes.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    st = ct["stream"]
    fail = "unite"
    for r in show:
        g = days[(days["panne"] == fail) & (days["regle"] == r) & (days["delai"] == main)]
        g = g.groupby("jour")[["cost", "fraud_amount"]].sum()
        ax.plot(g.index, 100 * g["cost"] / g["fraud_amount"], color=COLORS[r], lw=2,
                label=ct["policies"][r]["titre"], ls="--" if r == "figee" else "-", zorder=5 if r == "figee" else 3)
    a, b = st["failure_day"], st["failure_day"] + st["data_failure_days"]
    ax.axvspan(a - 0.5, b - 0.5, color="#eeeeee", zorder=0)
    ax.text(a - 0.3, 1.02, "montants en centimes", fontsize=9, color="#666666", transform=ax.get_xaxis_transform())
    ax.text(b - 0.3, 1.02, "source réparée", fontsize=9, color="#666666", transform=ax.get_xaxis_transform())
    ax.set_xlabel("jour simulé")
    ax.set_ylabel("perte, en % du montant fraudé")
    ax.set_ylim(bottom=0)
    ax.set_xlim(0.5, ct["stream"]["n_days"] + 0.5)
    ax.set_title("Réapprendre sur des données fausses crée une deuxième panne", pad=22)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    fig.savefig(reports / "figures" / "08_crashtest_unite.png")
    plt.close(fig)

    res = {k: json.loads(v.to_json(orient="records")) for k, v in out.items()}
    (reports / "results_crashtest.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return out
