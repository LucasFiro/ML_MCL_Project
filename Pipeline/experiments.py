"""Grille d'expériences : quelles choix de méthode donnent un signal au-dessus des contrôles ?

Fait varier :
    k              taille de la signature (50, 100, 200)
    degree_correct none / stationary / null_z
    top_n          nb de maladies pour la pseudo-maladie (3, 5, 10)  -> sous-objectif 2
    emb_mode       genes (méthode 2, sans PageRank) / diseases (méthode 1) / mix
et, pour chaque combinaison, compare la signature réelle aux contrôles 'random' et
'degree_matched' (mêmes métriques que evaluation.py).

Les étapes coûteuses (PageRank) sont calculées une seule fois par (k, degree_correct, condition) ;
la partie médicaments est ensuite rejouée pour chaque (top_n, emb_mode).

Usage :
    python experiments.py --synthetic
    python experiments.py --data-dir ../Data
Sorties : results/experiments.csv (format long) + deux tableaux résumés affichés.
"""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import make_null_seeds
from evaluation import drug_ranks, hit_rate, reference_drugs, target_diseases
from main import indication_vector, load_inputs
from model import (DEFAULT_PPR_RELATIONS, DEGREE_MODES, PatientToDrugModel, build_ppr_graph,
                   pseudo_disease_embedding, score_drugs)

EMB_MODES = ("genes", "diseases", "mix")


def run_grid(kg, graph, X, col_nodes, target="breast", ks=(50, 100, 200), degree_modes=DEGREE_MODES,
             top_ns=(3, 5, 10), emb_modes=EMB_MODES, rel=None, null_kinds=("random", "degree_matched"),
             seed=0) -> pd.DataFrame:
    dis_names = kg.names(graph.disease_nodes)
    tgt = target_diseases(dis_names, target)
    print(f"{len(tgt)} maladies cibles ('{target}')")
    ref = None
    rows = []
    for k in ks:
        # Signatures réelles et nulles : ne dépendent que de k
        base = PatientToDrugModel(kg, graph, col_nodes, k=k).fit(X)
        real = base.seeds(X)
        gdeg = graph.degree[graph.local_of[base.col_nodes]]
        conditions = {"real": real}
        for kind in null_kinds:
            conditions[kind] = make_null_seeds(kind, real, base.col_nodes, gdeg, seed=seed)

        for deg in degree_modes:
            model = PatientToDrugModel(kg, graph, col_nodes, k=k, degree_correct=deg, rel=rel, seed=seed).fit(X)
            for cond, seeds in conditions.items():
                dis = model.disease_scores(seeds)
                sub1 = hit_rate(dis, tgt)
                for top_n, emb in product(top_ns, emb_modes):
                    if emb == "genes" and (deg != degree_modes[0] or top_n != top_ns[0]):
                        continue  # 'genes' n'utilise ni le PageRank ni top_n : une seule fois par k
                    pseudo = pseudo_disease_embedding(kg, graph, seeds, dis, emb, top_n)
                    drugs, drug_nodes = score_drugs(kg, pseudo, rel)
                    if ref is None:
                        ref = reference_drugs(kg, graph.disease_nodes, tgt, drug_nodes)
                        print(f"{len(ref)} médicaments de référence")
                    rows.append({"k": k, "degree_correct": deg if emb != "genes" else "-",
                                 "top_n": top_n if emb != "genes" else "-", "emb_mode": emb,
                                 "condition": cond, **sub1, **drug_ranks(drugs, ref)})
            print(f"  k={k:<4} degree_correct={deg:<10} fait")
    return pd.DataFrame(rows)


def summaries(res: pd.DataFrame):
    """Deux tableaux lisibles : sous-objectif 1 et sous-objectif 2 (réel vs contrôles)."""
    sub1 = (res[res.emb_mode != "genes"].drop_duplicates(["k", "degree_correct", "condition"])
            .pivot_table(index=["k", "degree_correct"], columns="condition", values="hit@10"))
    sub2 = res.pivot_table(index=["emb_mode", "k", "degree_correct", "top_n"], columns="condition",
                           values="median_rank", aggfunc="first")
    return sub1.round(3), sub2.round(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--data-dir", default="Data")
    p.add_argument("--omics", nargs="+", default=["transcriptomics"], choices=["transcriptomics", "proteomics"])
    p.add_argument("--mapping-csv", default=None)
    p.add_argument("--target", default="breast")
    p.add_argument("--ks", type=int, nargs="+", default=[50, 100, 200])
    p.add_argument("--rel", default="auto", choices=["auto", "none"])
    p.add_argument("--out", default="results")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    X, labels, patients, kg, col_nodes, _ = load_inputs(args, out)
    if args.synthetic and args.target == "breast":
        args.target = "LumA"
    graph = build_ppr_graph(kg, DEFAULT_PPR_RELATIONS)
    rel = indication_vector(kg, args.rel)

    res = run_grid(kg, graph, X, col_nodes, args.target, ks=tuple(args.ks), rel=rel)
    res.to_csv(out / "experiments.csv", index=False)
    sub1, sub2 = summaries(res)
    pd.set_option("display.width", 200)
    print("\nSous-objectif 1 : hit@10 (part des patientes avec une maladie cible dans le top 10)")
    print(sub1.to_string())
    print("\nSous-objectif 2 : rang médian des médicaments de référence (plus bas = mieux)")
    print(sub2.to_string())
    print(f"\nTableau complet : {(out / 'experiments.csv').resolve()}")


if __name__ == "__main__":
    main()