"""Rapport : évaluation a posteriori (toutes les étiquettes), tables, figures, results.json.

Deux évaluations distinctes :
  1. Test figé hors période (jours 12-17, même régime) : champion v1 contre des règles
     simples et contre un modèle « avec artefact » (ablation). Seuils choisis sur validation.
  2. Flux de production simulé (jours 14-31) : politique de cycle de vie (champion du jour,
     réentraînements, promotions) contre le champion v1 figé. Les étiquettes finales sont
     utilisées ici a posteriori ; pendant la simulation, seules les étiquettes disponibles
     à date (délai) ont servi aux décisions.
"""

from __future__ import annotations

import json
import logging

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score  # noqa: E402

from . import db, registry  # noqa: E402
from .config import REPORTS_DIR, load_config, mlflow_uri  # noqa: E402
from .costs import BLOCK, CostParams, decide_capped, evaluate_decisions, optimise_thresholds  # noqa: E402
from .ingest import landing_paths  # noqa: E402
from .train import load_labeled, train_and_register  # noqa: E402

log = logging.getLogger(__name__)
BLUE, ORANGE, AQUA, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919", "#666666"
FIG, TAB = REPORTS_DIR / "figures", REPORTS_DIR / "tables"


def _style(ax, title: str, ylabel: str | None = None):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


def all_labels(days) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(landing_paths(int(d))[1]) for d in days], ignore_index=True)


def features_with_truth(day_from: int, day_to: int) -> pd.DataFrame:
    f = db.read_df("select * from gold.fct_scoring_features where day between %s and %s", (day_from, day_to))
    lab = all_labels(range(day_from, day_to + 1))[["tx_id", "is_fraud"]]
    return f.merge(lab, on="tx_id", how="inner")


def predictions(day_from: int, day_to: int) -> pd.DataFrame:
    return db.read_df("select tx_id, day, model_version, role, score, decision from monitoring.predictions "
                      "where day between %s and %s", (day_from, day_to))


def _row(name: str, decisions, y, amount, cp, n_days, scores=None) -> dict:
    m = evaluate_decisions(decisions, y, amount, cp, n_days)
    out = {"strategie": name, "pr_auc": np.nan, "roc_auc": np.nan}
    if scores is not None:
        out["pr_auc"] = average_precision_score(y, scores)
        out["roc_auc"] = roc_auc_score(y, scores)
    out.update({
        "cout_total": m["cost"], "reduction_cout_vs_tout_accepter": 1 - m["cost"] / m["cost_no_model"],
        "rappel_fraudes": m["recall"], "rappel_montant": m["amount_recall"],
        "verifications_par_jour": m["n_review"] / n_days, "blocages_par_jour": m["n_block"] / n_days,
        "faux_blocages_par_jour": m["n_false_block"] / n_days, "precision_alertes": m["precision_flagged"],
    })
    return out


def bootstrap_ci(y, s, n_boot: int = 200, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() > 0:
            vals.append(average_precision_score(y[i], s[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ------------------------------------------------------------------ 1. test figé
def offline_test(cfg: dict) -> dict:
    sp = cfg["split"]
    cp = CostParams.from_config(cfg)
    t0, t1 = sp["test_days"]
    test = features_with_truth(t0, t1)
    n_days = t1 - t0 + 1
    v1 = registry.load_version(1)
    s_v1 = v1.predict(test)
    y, a = test["is_fraud"].to_numpy(), test["amount"].to_numpy()

    def decide(scores, th, cap=cp.review_capacity_per_day):  # décisions avec file de vérification plafonnée
        return decide_capped(scores, th, test["day"], test["tx_id"], cap)

    rows = [
        _row("Tout accepter (sans modèle)", np.full(len(y), "accepter", dtype=object), y, a, cp, n_days),
        _row("Règle existante PaySim (isFlaggedFraud → bloquer)",
             np.where(test["is_flagged_fraud"] == 1, BLOCK, "accepter"), y, a, cp, n_days),
        _row("Règle artefact (montant = solde d'origine → bloquer)",
             np.where((test["amount"] == test["oldbalance_org"]) & (test["oldbalance_org"] > 0), BLOCK, "accepter"),
             y, a, cp, n_days),
        _row("Champion v1 déployé (sans soldes d'origine)", decide(s_v1, v1.thresholds), y, a, cp, n_days, s_v1),
    ]

    # Ablation : même protocole, avec les variables de solde d'origine (artefact du simulateur).
    data = load_labeled(sp["train_days"][0], sp["valid_days"][1], as_of_day=sp["bootstrap_day"])
    tr = data[data["day"].between(*sp["train_days"])]
    va = data[data["day"].between(*sp["valid_days"])]
    abl = train_and_register(tr, va, as_of_day=sp["bootstrap_day"], reason="ablation-artefact",
                             feature_set="full_with_artefact", register=False, cfg=cfg)
    s_abl = abl["model"].predict_proba(test[abl["info"]["features"]].astype("float64"))[:, 1]
    from .costs import Thresholds

    th_abl = Thresholds(**abl["thresholds"])
    rows.append(_row("Ablation : modèle avec soldes d'origine (artefact)", decide(s_abl, th_abl), y, a, cp,
                     n_days, s_abl))
    table = pd.DataFrame(rows)
    table.to_csv(TAB / "test_comparaison.csv", index=False)

    # Précision des blocages jour par jour : l'objectif doit tenir chaque jour, pas en moyenne.
    d_v1 = decide(s_v1, v1.thresholds)
    pd.DataFrame([{"jour": int(j), "blocages": int((b := (d_v1 == BLOCK) & (test["day"] == j).to_numpy()).sum()),
                   "fraudes_bloquees": int(y[b].sum()), "faux_blocages": int((1 - y[b]).sum()),
                   "precision_blocages": float(y[b].mean()) if b.any() else np.nan}
                  for j in range(t0, t1 + 1)]).to_csv(TAB / "test_blocages_par_jour.csv", index=False)

    lo, hi = bootstrap_ci(y, s_v1)

    # Sensibilité aux hypothèses de coût : seuils ré-optimisés sur validation, évalués sur test.
    s_va = v1.predict(va)
    sens = []
    variants = [("référence", {}), ("vérification 25", {"review_cost": 25}), ("vérification 100", {"review_cost": 100}),
                ("faux blocage 500", {"false_block_cost": 500}), ("faux blocage 5000", {"false_block_cost": 5000}),
                ("capacité 750/j", {"review_capacity_per_day": 750}),
                ("capacité 3000/j", {"review_capacity_per_day": 3000}),
                ("précision blocage ≥ 0,4 par jour", {"valid_block_precision": 0.4}),
                ("précision blocage ≥ 0,6 par jour", {"valid_block_precision": 0.6})]
    for name, ov in variants:
        cpv = CostParams.from_config(cfg, **ov)
        th, _ = optimise_thresholds(s_va, va["is_fraud"], va["amount"], cpv, va["day"].nunique(),
                                    cfg["thresholds"]["grid_size"], days=va["day"])
        r = _row(name, decide(s_v1, th, cpv.review_capacity_per_day), y, a, cpv, n_days)
        sens.append({"hypothese": name, "t_verify": th.t_verify, "t_block": th.t_block,
                     **{k: r[k] for k in ("reduction_cout_vs_tout_accepter", "rappel_fraudes", "rappel_montant",
                                          "verifications_par_jour", "blocages_par_jour", "faux_blocages_par_jour")}})
    pd.DataFrame(sens).to_csv(TAB / "sensibilite_couts.csv", index=False)

    # Figures : courbes PR, importance des variables
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for s, name, col in ((s_v1, "Champion v1 (déployé)", BLUE), (s_abl, "Avec soldes d'origine (artefact)", ORANGE)):
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, color=col, linewidth=2, label=f"{name} — PR-AUC {average_precision_score(y, s):.2f}")
    ax.axhline(y.mean(), color=GREY, linewidth=1, linestyle="--")
    ax.text(0.01, y.mean() + 0.02, f"taux de fraude {y.mean():.2%}", ha="left", fontsize=8, color=INK2)
    _style(ax, f"Courbes précision-rappel, test figé (jours {t0}-{t1})", "Précision")
    ax.set_xlabel("Rappel", color=INK2)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 0.08))
    fig.tight_layout()
    fig.savefig(FIG / "04_test_pr_curves.png", dpi=150)
    plt.close(fig)

    mlflow.set_tracking_uri(mlflow_uri())
    imp = pd.read_csv(mlflow.artifacts.download_artifacts(run_id=v1.run_id, artifact_path="feature_importance.csv"))
    imp["part"] = imp["gain"] / imp["gain"].sum()
    imp = imp.sort_values("part")
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.barh(imp["feature"], imp["part"], color=BLUE, height=0.6)
    for yv, v in zip(imp["feature"], imp["part"], strict=True):
        ax.text(v + 0.005, yv, f"{v:.0%}", va="center", fontsize=8, color=INK2)
    _style(ax, "Champion v1 : part du gain par variable")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "06_feature_importance_v1.png", dpi=150)
    plt.close(fig)

    return {"test_days": [t0, t1], "n_test": int(len(y)), "n_fraud_test": int(y.sum()),
            "v1_pr_auc": float(average_precision_score(y, s_v1)), "v1_pr_auc_ci95": [lo, hi],
            "v1_roc_auc": float(roc_auc_score(y, s_v1)), "v1_thresholds": v1.thresholds.as_dict(),
            "ablation_pr_auc": float(average_precision_score(y, s_abl)),
            "table": table.to_dict("records")}


# ------------------------------------------------------------------ 2. flux simulé
def stream_eval(cfg: dict) -> dict:
    sp = cfg["split"]
    cp = CostParams.from_config(cfg)
    d0, d1 = sp["stream_start_day"], sp["stream_end_day"]
    pred = predictions(d0, d1)
    feats = db.read_df("select tx_id, amount from gold.fct_scoring_features where day between %s and %s", (d0, d1))
    lab = all_labels(range(d0, d1 + 1))[["tx_id", "is_fraud"]]
    pred = pred.merge(feats, on="tx_id").merge(lab, on="tx_id")
    rows = []
    for day, g in pred.groupby("day"):
        champ = g[g["role"] == "champion"]
        static = g[g["model_version"] == 1]
        mc = evaluate_decisions(champ["decision"], champ["is_fraud"], champ["amount"], cp)
        ms = evaluate_decisions(static["decision"], static["is_fraud"], static["amount"], cp)
        rows.append({"jour": int(day), "n": mc["n"], "n_fraudes": mc["n_fraud"], "taux_fraude": mc["n_fraud"] / mc["n"],
                     "version_champion": int(champ["model_version"].iloc[0]),
                     "cout_sans_modele": mc["cost_no_model"], "cout_cycle_de_vie": mc["cost"],
                     "cout_v1_fige": ms["cost"],
                     "rappel_montant_cycle": mc["amount_recall"], "rappel_montant_v1": ms["amount_recall"],
                     "verif_cycle": mc["n_review"], "verif_v1": ms["n_review"],
                     "blocages_cycle": mc["n_block"], "blocages_v1": ms["n_block"],
                     "faux_blocages_cycle": mc["n_false_block"], "faux_blocages_v1": ms["n_false_block"]})
    daily = pd.DataFrame(rows)
    drift = db.read_df("select day as jour, model_version, feature, psi, status from monitoring.drift_metrics "
                       "where day between %s and %s order by day", (d0, d1))
    events = db.read_df("select day as jour, event, model_version, details from monitoring.model_events "
                        "order by day, logged_at")
    psi_score = drift[drift["feature"] == "score"][["jour", "psi"]].rename(columns={"psi": "psi_score"})
    psi_max = (drift[drift["feature"] != "score"].groupby("jour")["psi"].max().rename("psi_max_variable").reset_index())
    daily = daily.merge(psi_score, on="jour", how="left").merge(psi_max, on="jour", how="left")
    daily.to_csv(TAB / "flux_quotidien.csv", index=False)
    drift.to_csv(TAB / "derive_psi.csv", index=False)
    events.assign(details=events["details"].map(lambda d: json.dumps(d, ensure_ascii=False, default=str))) \
        .to_csv(TAB / "evenements_modeles.csv", index=False)

    # regimes : jours 14-17 (même régime que l'entraînement) et 18-31 (volume effondré)
    def agg(df):
        return {"cout_sans_modele": float(df["cout_sans_modele"].sum()),
                "cout_cycle_de_vie": float(df["cout_cycle_de_vie"].sum()),
                "cout_v1_fige": float(df["cout_v1_fige"].sum()),
                "gain_cycle_vs_v1": float(1 - df["cout_cycle_de_vie"].sum() / df["cout_v1_fige"].sum())}
    summary = {"tous_les_jours": agg(daily), "jours_14_17": agg(daily[daily["jour"] <= 17]),
               "jours_18_31": agg(daily[daily["jour"] >= 18])}

    # Figures
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(daily["jour"], daily["cout_v1_fige"].cumsum() / 1e6, color=ORANGE, linewidth=2, label="Champion v1 figé")
    ax.plot(daily["jour"], daily["cout_cycle_de_vie"].cumsum() / 1e6, color=BLUE, linewidth=2,
            label="Cycle de vie (réentraînement + promotion)")
    for _, e in events[events["event"] == "promoted"].iterrows():
        ax.axvline(e["jour"], color=GREY, linewidth=1, linestyle=":")
        ax.text(e["jour"] + 0.1, ax.get_ylim()[1] * 0.05, f"v{int(e['model_version'])} promu", fontsize=8, color=INK2,
                rotation=90, va="bottom")
    _style(ax, "Coût métier cumulé sur le flux simulé (millions d'u.m., étiquettes finales)", "M u.m.")
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1))
    ax.set_xlabel("Jour de simulation", color=INK2)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "03_cout_cumule_flux.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.4))
    w = 0.38
    ax.bar(daily["jour"] - w / 2, daily["verif_v1"], width=w, color=ORANGE, label="Champion v1 figé")
    ax.bar(daily["jour"] + w / 2, daily["verif_cycle"], width=w, color=BLUE, label="Cycle de vie")
    ax.axhline(cfg["costs"]["review_capacity_per_day"], color=INK2, linewidth=1, linestyle="--")
    ax.text(d0 - 0.4, cfg["costs"]["review_capacity_per_day"] * 1.03, "capacité de vérification",
            fontsize=8, color=INK2)
    _style(ax, "Vérifications effectuées par jour (file plafonnée à la capacité)", "transactions")
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1))
    ax.set_xlabel("Jour de simulation", color=INK2)
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncols=2, bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    fig.savefig(FIG / "05_verifications_par_jour.png", dpi=150)
    plt.close(fig)

    piv = drift.pivot_table(index="feature", columns="jour", values="psi")
    fig, ax = plt.subplots(figsize=(9, 3.2))
    im = ax.imshow(piv.to_numpy(), aspect="auto", cmap="Blues", vmin=0, vmax=max(0.5, float(np.nanmax(piv.to_numpy()))))
    ax.set_yticks(range(len(piv.index)), piv.index, fontsize=8)
    ax.set_xticks(range(len(piv.columns)), piv.columns, fontsize=8)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iat[i, j]
            if np.isfinite(v) and v >= cfg["drift"]["psi_alert"]:
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.5,
                        color="white" if v > 1.5 else INK)
    ax.set_title("PSI du lot du jour contre la référence du champion en place (valeurs affichées ≥ 0,25)",
                 loc="left", fontsize=10, color=INK)
    ax.set_xlabel("Jour de simulation", color=INK2)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    fig.tight_layout()
    fig.savefig(FIG / "02_derive_psi.png", dpi=150)
    plt.close(fig)
    return {"summary": summary, "events": events.to_dict("records")}


# ------------------------------------------------------------------ données
def data_overview(cfg: dict) -> dict:
    rows = []
    for d in range(1, cfg["split"]["stream_end_day"] + 1):
        tx = pd.read_parquet(landing_paths(d)[0], columns=["tx_id", "type"])
        lab = pd.read_parquet(landing_paths(d)[1])
        m = tx.merge(lab, on="tx_id")
        scope = m[m["type"].isin(cfg["scope_types"])]
        rows.append({"jour": d, "n_total": len(m), "n_perimetre": len(scope), "n_fraudes": int(m["is_fraud"].sum()),
                     "taux_fraude_perimetre": scope["is_fraud"].mean()})
    ov = pd.DataFrame(rows)
    sp = cfg["split"]
    ov["phase"] = np.select(
        [ov["jour"].between(*sp["train_days"]), ov["jour"].between(*sp["valid_days"]),
         ov["jour"].between(*sp["test_days"]), ov["jour"] > sp["test_days"][1]],
        ["entrainement", "validation", "test figé (+ flux à partir du jour 14)", "flux"], "autre")
    ov.to_csv(TAB / "donnees_par_jour.csv", index=False)

    fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True)
    axes[0].bar(ov["jour"], ov["n_perimetre"] / 1000, color=BLUE, width=0.7)
    _style(axes[0], "Transactions du périmètre (TRANSFER + CASH_OUT) par jour", "milliers")
    axes[1].plot(ov["jour"], ov["taux_fraude_perimetre"] * 100, color=ORANGE, linewidth=2, marker="o", markersize=3)
    axes[1].set_yscale("log")
    _style(axes[1], "Taux de fraude du périmètre (échelle log)", "%")
    axes[1].set_xlabel("Jour de simulation", color=INK2)
    phases = ((sp["train_days"], "entraînement", "#f4f4f4"), (sp["valid_days"], "validation", "#e6e6e6"),
              (sp["test_days"], "test figé", "#f4f4f4"))
    for ax in axes:
        for (a, b), _, col in phases:
            ax.axvspan(a - 0.5, b + 0.5, color=col, zorder=0)
        ax.axvline(sp["stream_start_day"] - 0.5, color=INK2, linewidth=1, linestyle="--")
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(2))
    top = axes[0].get_ylim()[1]
    for (a, b), name, _ in phases:
        axes[0].text((a + b) / 2, top * 1.02, name, ha="center", fontsize=8, color=INK2)
    axes[0].text(sp["stream_start_day"] - 0.3, top * 0.88, "début du flux →", fontsize=8, color=INK2)
    axes[0].set_title("Transactions du périmètre (TRANSFER + CASH_OUT) par jour", loc="left", fontsize=11,
                      color=INK, pad=16)
    fig.tight_layout()
    fig.savefig(FIG / "01_volume_taux_fraude.png", dpi=150)
    plt.close(fig)
    return {"n_total": int(ov["n_total"].sum()), "n_perimetre": int(ov["n_perimetre"].sum()),
            "n_fraudes": int(ov["n_fraudes"].sum())}


def build_report() -> dict:
    cfg = load_config()
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    res = {"donnees": data_overview(cfg), "test_fige": offline_test(cfg), "flux": stream_eval(cfg),
           "hypotheses_couts": cfg["costs"], "label_delay_days": cfg["label_delay_days"]}
    (REPORTS_DIR / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str))
    return {"test_fige": {k: v for k, v in res["test_fige"].items() if k != "table"},
            "flux": res["flux"]["summary"]}
