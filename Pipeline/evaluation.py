"""Evaluation of the two sub-goals of the project (slide 4), compared with null controls.

Sub-goal 1 (patient profile -> DISEASE):
    hit rate @k = fraction of patients with at least one target disease
    (e.g. any disease whose name contains 'breast') in their top-k diseases.
Sub-goal 2 (patient profile -> DRUG):
    rank of reference drugs (by default: the drugs with an 'indication' edge to a
    target disease in the graph) among all drugs, and recall@k.

Every metric is computed for the real signatures and for the null controls of
analysis.make_null_seeds ('random' genes, 'degree_matched' genes): a real signal
must beat both.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis import make_null_seeds
from load_data import KnowledgeGraph
from relations import known_pairs
from tools import top_k_indices


# Targets
def target_diseases(disease_names: np.ndarray, pattern: str = "breast") -> np.ndarray:
    """Positions (in the disease score columns) whose name contains `pattern`."""
    names = pd.Series(np.asarray(disease_names).astype(str))
    return np.where(names.str.contains(pattern, case=False, regex=False))[0]


def reference_drugs(kg: KnowledgeGraph, disease_nodes: np.ndarray, target_pos: np.ndarray,
                    drug_nodes: np.ndarray, relation: str = "indication") -> np.ndarray:
    """Positions (in the drug score columns) of drugs with `relation` to a target disease."""
    targets = set(np.asarray(disease_nodes)[target_pos])
    pairs = known_pairs(kg, relation)
    drugs = {d for d, dis in pairs if dis in targets}
    return np.where(np.isin(drug_nodes, list(drugs)))[0]


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def hit_rate(scores: np.ndarray, target_pos: np.ndarray, ks=(3, 5, 10)) -> dict:
    """Fraction of patients with >= 1 target column in their top-k."""
    out = {}
    for k in ks:
        top = top_k_indices(scores, k)
        out[f"hit@{k}"] = float(np.isin(top, target_pos).any(axis=1).mean())
    return out


def drug_ranks(scores: np.ndarray, ref_pos: np.ndarray, ks=(10, 50, 100)) -> dict:
    """Median rank (1 = best) of the reference drugs, and mean recall@k over patients."""
    if len(ref_pos) == 0:
        return {"median_rank": np.nan, **{f"recall@{k}": np.nan for k in ks}}
    ranks = (-scores).argsort(axis=1).argsort(axis=1)[:, ref_pos] + 1  # (patients, n_ref)
    out = {"median_rank": float(np.median(ranks))}
    for k in ks:
        out[f"recall@{k}"] = float((ranks <= k).mean())
    return out


# Real signatures vs null controls
def evaluate_vs_nulls(model, X: np.ndarray, target_pattern: str = "breast",
                      null_kinds=("random", "degree_matched"), seed: int = 0) -> pd.DataFrame:
    """One row per condition (real + null controls) with sub-goal 1 and sub-goal 2 metrics.

    `model` is a fitted model.PatientToDrugModel.
    """
    real = model.seeds(X)
    gdeg = model.graph.degree[model.graph.local_of[model.col_nodes]]
    conditions = {"real": real}
    for kind in null_kinds:
        conditions[kind] = make_null_seeds(kind, real, model.col_nodes, gdeg, seed=seed)

    dis_names = model.kg.names(model.graph.disease_nodes)
    tgt = target_diseases(dis_names, target_pattern)
    print(f"{len(tgt)} target diseases matching '{target_pattern}'")

    rows, ref = [], None
    for cond, seeds in conditions.items():
        pred = model.predict(X, seeds=seeds)
        if ref is None:
            ref = reference_drugs(model.kg, model.graph.disease_nodes, tgt, pred["drug_nodes"])
            print(f"{len(ref)} reference drugs (indications of the target diseases)")
        rows.append({"condition": cond,
                     **hit_rate(pred["disease_scores"], tgt),
                     **drug_ranks(pred["drug_scores"], ref)})
    return pd.DataFrame(rows).set_index("condition").round(3)