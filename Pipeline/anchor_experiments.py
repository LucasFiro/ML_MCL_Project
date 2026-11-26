"""Grille pour la variante ancrée : h = unit(ancre) + lam * écart centré de la patiente.

Fait varier :
    anchor    none (pipeline d'origine) / breast / subtype (vrai PAM50) / subtype_pred (PAM50 prédit hors pli)
    lam       poids de l'écart propre à la patiente (0 = ancre seule)
    emb_mode  genes / diseases / mix : la pseudo-maladie d'où l'on tire l'écart
et compare, pour chaque combinaison, la signature réelle aux contrôles 'random' et 'degree_matched'
(métriques de evaluation.personalization_metrics).

Le PageRank est calculé une seule fois par condition ; tout le reste est rejoué à partir de là.
Note : la moyenne de la cohorte utilisée pour centrer est calculée sur toutes les patientes
(pas de plis) : c'est une exploration, pas une évaluation hors échantillon.

Usage :
    python anchor_experiments.py --synthetic
    python anchor_experiments.py --data-dir ../Data
Sortie : results/anchor_experiments.csv (format long) + tableaux résumés affichés.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import make_null_seeds
from evaluation import personalization_metrics, reference_drugs, target_diseases
from load_data import DRUG
from main import anchor_setup, indication_vector, load_inputs
from model import (BREAST_NODE, DEFAULT_PPR_RELATIONS, DEGREE_MODES, PatientToDrugModel, anchor_embeddings,
                   anchored_pseudo, build_ppr_graph, pseudo_disease_embedding, score_drugs)

EMB_MODES = ("genes", "diseases", "mix")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--data-dir", default="Data")
    p.add_argument("--omics", nargs="+", default=["transcriptomics"], choices=["transcriptomics", "proteomics"])
    p.add_argument("--mapping-csv", default=None)
    p.add_argument("--target", default="breast")
    p.add_argument("--k", type=int, default=100)
    p.add_argument("--top-n", type=int, default=10)
    p.add_argument("--degree-correct", default="stationary", choices=DEGREE_MODES)
    p.add_argument("--rel", default="auto", choices=["auto", "none"])
    p.add_argument("--lams", type=float, nargs="+", default=[0, 0.25, 0.5, 1, 2])
    p.add_argument("--emb-modes", nargs="+", default=list(EMB_MODES), choices=EMB_MODES)
    p.add_argument("--top", type=int, default=20, help="taille des top-N pour le recouvrement des listes")
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--anchor-node", default=None)
    p.add_argument("--out", default="results")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    X, labels, patients, kg, col_nodes, expected = load_inputs(args, out)
    if args.synthetic and args.target == "breast":
        args.target = "LumA"
    graph = build_ppr_graph(kg, DEFAULT_PPR_RELATIONS)
    rel = indication_vector(kg, args.rel)

    # Nœuds d'ancrage, groupes de médicaments et sous-type prédit hors pli (mêmes réglages que main.py)
    args.anchor, args.lam = "subtype_pred", 0.0
    kw, pred_subtypes, groups = anchor_setup(args, X, labels, expected)
    anchors = {"breast": None, "subtype": labels, "subtype_pred": pred_subtypes}

    # PageRank : une fois par condition
    model = PatientToDrugModel(kg, graph, col_nodes, k=args.k, top_n=args.top_n,
                               degree_correct=args.degree_correct, rel=rel).fit(X)
    real = model.seeds(X)
    gdeg = graph.degree[graph.local_of[col_nodes]]
    conditions = {"real": real}
    for kind in ("random", "degree_matched"):
        conditions[kind] = make_null_seeds(kind, real, col_nodes, gdeg, seed=0)
    dis = {c: model.disease_scores(s) for c, s in conditions.items()}

    drug_nodes = kg.nodes_of_type(DRUG)
    drug_names = kg.names(drug_nodes)
    tgt = target_diseases(kg.names(graph.disease_nodes), args.target)
    ref = reference_drugs(kg, graph.disease_nodes, tgt, drug_nodes)
    print(f"{len(ref)} médicaments de référence ('{args.target}')")

    def metrics(pseudo):
        scores, _ = score_drugs(kg, pseudo, rel)
        return personalization_metrics(scores, drug_names, labels, ref, groups, args.top)

    rows = []
    for emb_mode in args.emb_modes:
        base = {c: pseudo_disease_embedding(kg, graph, conditions[c], dis[c], emb_mode, args.top_n)
                for c in conditions}
        center = base["real"].mean(axis=0)
        scale = float(np.linalg.norm(base["real"] - center, axis=1).mean()) + 1e-12
        for c in conditions:  # pipeline d'origine, pour comparaison
            rows.append({"emb_mode": emb_mode, "anchor": "none", "lam": np.nan, "condition": c,
                         **metrics(base[c])})
        for a_name, sts in anchors.items():
            A = anchor_embeddings(kg, len(X), sts, kw.get("anchor_node", BREAST_NODE), kw.get("subtype_nodes"))
            for lam in args.lams:
                for c in conditions:
                    rows.append({"emb_mode": emb_mode, "anchor": a_name, "lam": lam, "condition": c,
                                 **metrics(anchored_pseudo(A, base[c], center, scale, lam))})
                print(f"  {emb_mode:<8} {a_name:<12} lam={lam:g} terminé")

    res = pd.DataFrame(rows)
    res.to_csv(out / "anchor_experiments.csv", index=False)
    summaries(res, list(groups))
    print(f"\nTableau complet : {(out / 'anchor_experiments.csv').resolve()}")


def summaries(res: pd.DataFrame, group_names: list):
    pd.set_option("display.width", 220)
    res = res.copy()
    res["lam"] = res["lam"].fillna(-1)  # 'none' n'a pas de lam
    real = res[res["condition"] == "real"]
    null = res[res["condition"] != "real"].groupby(["emb_mode", "anchor", "lam"]).max(numeric_only=True)

    def table(df, col):
        return df.pivot_table(index=["emb_mode", "anchor"], columns="lam", values=col).round(1)

    print("\nRang médian des médicaments de référence (réel ; plus bas = mieux ; colonne -1 = sans ancre)")
    print(table(real, "ref_median_rank").to_string())
    for g in group_names:
        col = f"{g}_shift"
        if col not in res:
            continue
        print(f"\n{col} : gain de rang chez les patientes visées (réel ; > 0 = bon sens)")
        print(table(real, col).to_string())
        gap = real.set_index(["emb_mode", "anchor", "lam"])[col] - null[col]
        print(f"{col} réel moins le meilleur contrôle nul (> 0 = la patiente apporte plus que le hasard)")
        print(table(gap.reset_index(), col).to_string())


if __name__ == "__main__":
    main()
