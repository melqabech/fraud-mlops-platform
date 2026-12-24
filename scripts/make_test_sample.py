"""Construit l'échantillon PaySim des tests d'intégration (jours 1-3, ~15 000 lignes).

Garde toutes les fraudes, les transactions de 400 destinataires récurrents (pour que
l'historique destinataire soit non trivial) et un tirage aléatoire du reste.
Usage : python scripts/make_test_sample.py data/raw/paysim.csv tests/fixtures/paysim_sample.csv.gz
"""

import sys

import pandas as pd

src, dst = sys.argv[1], sys.argv[2]
df = pd.read_csv(src, nrows=1_040_000)
df = df[df["step"] <= 72]
counts = df.groupby("nameDest")["step"].agg(["nunique"])
recurrent = counts[counts["nunique"] >= 3].sample(400, random_state=0).index
keep = df["isFraud"].eq(1) | df["nameDest"].isin(recurrent)
rest = df[~keep].sample(8_000, random_state=0)
out = pd.concat([df[keep], rest]).sort_index()
out.to_csv(dst, index=False, compression="gzip")
print(len(out), "lignes,", int(out["isFraud"].sum()), "fraudes")
