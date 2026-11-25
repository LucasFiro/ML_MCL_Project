"""Find which row of TxGNN's decoder weights (w_rels) is the 'indication' relation.

TxGNN scores a (drug, disease) pair with DistMult:
    score = sum_k h_drug[k] * w_rel[k] * h_disease[k]
The checkpoint stores one vector w_rel per relation type, but not which row is which.
For each row we score the known indication pairs of the graph against random
(drug, disease) pairs: the row that separates them best (highest AUROC) is the
indication relation. DistMult is symmetric, so 'indication' and 'rev_indication'
both score well; either one can be used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from load_data import DISEASE, DRUG, KnowledgeGraph


def known_pairs(kg: KnowledgeGraph, relation: str = "indication") -> np.ndarray:
    """(n, 2) array of GLOBAL indices (drug, disease) linked by `relation` in the graph."""
    e = kg.edges[kg.edges["relation"] == relation]
    x, y = e["x_index"].to_numpy(), e["y_index"].to_numpy()
    tx, ty = kg.node_type[x], kg.node_type[y]
    fwd = (tx == DRUG) & (ty == DISEASE)
    bwd = (tx == DISEASE) & (ty == DRUG)
    pairs = np.vstack([np.c_[x[fwd], y[fwd]], np.c_[y[bwd], x[bwd]]])
    pairs = np.unique(pairs, axis=0)
    # keep only nodes that have an embedding
    has_emb = kg.nodes["type_idx"].notna().to_numpy()
    return pairs[has_emb[pairs[:, 0]] & has_emb[pairs[:, 1]]]


def find_relation_row(kg: KnowledgeGraph, relation: str = "indication", n_max: int = 5000,
                      seed: int = 0) -> pd.DataFrame:
    """AUROC of every row of kg.w_rels (and of a plain dot product) on `relation` pairs.

    Returns a table sorted by AUROC: the first row is the best candidate.
    """
    if kg.w_rels is None:
        raise ValueError("kg.w_rels is None: load model.pt with load_kg() first.")
    rng = np.random.default_rng(seed)
    pos = known_pairs(kg, relation)
    if len(pos) == 0:
        raise ValueError(f"No '{relation}' edge found. Relations: {kg.edges['relation'].unique()}")
    if len(pos) > n_max:
        pos = pos[rng.choice(len(pos), n_max, replace=False)]

    # Negatives: random (drug, disease) pairs that are not known positives
    drugs, diseases = kg.nodes_of_type(DRUG), kg.nodes_of_type(DISEASE)
    known = set(map(tuple, known_pairs(kg, relation)))
    neg = []
    while len(neg) < len(pos):
        p = (rng.choice(drugs), rng.choice(diseases))
        if p not in known:
            neg.append(p)
    neg = np.array(neg)

    pairs = np.vstack([pos, neg])
    labels = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    h_drug = kg.embed(pairs[:, 0])
    h_dis = kg.embed(pairs[:, 1])

    rows = [{"row": "dot product (no w_rel)",
             "auroc": roc_auc_score(labels, (h_drug * h_dis).sum(1))}]
    for r, w in enumerate(np.asarray(kg.w_rels)):
        rows.append({"row": r, "auroc": roc_auc_score(labels, (h_drug * w * h_dis).sum(1))})
    out = pd.DataFrame(rows).sort_values("auroc", ascending=False).reset_index(drop=True)
    print(f"{len(pos)} '{relation}' pairs vs {len(neg)} random pairs")
    return out