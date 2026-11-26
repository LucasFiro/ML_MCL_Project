"""Diagnostic du décodeur : rang des médicaments du cancer du sein selon ce qu'on lui donne.

Question : le décodeur TxGNN (DistMult + vecteur 'indication') sait-il classer les médicaments
du sein quand on lui donne un VRAI nœud maladie ? Si oui, un mauvais classement dans le pipeline
vient de la pseudo-maladie, pas du décodeur.

Médicaments de référence : mêmes que evaluation.py / anchor_experiments.py (indications des
maladies 'breast' atteignables par le PageRank).

Usage :
    python decoder_diagnostic.py --data-dir ../Data --out ../results
Sortie : results/decoder_diagnostic.csv (entrée, rang médian des médicaments de référence,
         degré = nb de gènes reliés au nœud, et s'il s'agit du nœud 'breast' le plus connecté)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import rank_matrix, reference_drugs, target_diseases
from load_data import DISEASE, DRUG, load_kg
from main import indication_vector
from model import DEFAULT_PPR_RELATIONS, build_ppr_graph, find_disease, score_drugs

NODES = {
    "nœud 'hereditary breast ovarian cancer syndrome'": "hereditary breast ovarian cancer syndrome",
    "nœud 'breast cancer'": "breast cancer",
    "nœud 'HER2 positive breast carcinoma'": "HER2 positive breast carcinoma",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="Data")
    p.add_argument("--target", default="breast")
    p.add_argument("--n-random", type=int, default=200)
    p.add_argument("--out", default="results")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    kg = load_kg(Path(args.data_dir) / "TxGNN")
    graph = build_ppr_graph(kg, DEFAULT_PPR_RELATIONS)
    rel = indication_vector(kg, "auto")
    drug_nodes = kg.nodes_of_type(DRUG)
    tgt = target_diseases(kg.names(graph.disease_nodes), args.target)
    ref = reference_drugs(kg, graph.disease_nodes, tgt, drug_nodes)
    print(f"{len(ref)} médicaments de référence")

    def med_rank(H):
        S, _ = score_drugs(kg, np.atleast_2d(H), rel)
        return np.median(rank_matrix(S)[:, ref], axis=1)

    def degree(node):  # nombre de gènes reliés au nœud dans le graphe du PageRank
        loc = graph.local_of[node]
        return int(graph.degree[loc]) if loc >= 0 else 0

    dis = kg.nodes_of_type(DISEASE)
    breast = dis[np.char.find(np.char.lower(kg.names(dis).astype(str)), "breast") >= 0]
    most = max(breast, key=degree)
    rows = []
    for lab, n in NODES.items():
        node = find_disease(kg, n)
        rows.append({"input": lab, "median_rank": float(med_rank(kg.embed([node]))[0]),
                     "degree": degree(node), "most_connected_breast": bool(node == most)})
    rows.append({"input": f"moyenne des {len(breast)} nœuds 'breast'",
                 "median_rank": float(med_rank(kg.embed(breast).mean(axis=0))[0])})
    rnd = np.random.default_rng(0).choice(dis, args.n_random, replace=False)
    rows.append({"input": f"maladie au hasard (médiane sur {args.n_random})",
                 "median_rank": float(np.median(med_rank(kg.embed(rnd))))})
    res = pd.DataFrame(rows)
    res["n_drugs"] = len(drug_nodes)
    res.to_csv(out / "decoder_diagnostic.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
