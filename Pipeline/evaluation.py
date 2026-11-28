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

from analysis import make_null_seeds, top_n_binary
from load_data import KnowledgeGraph
from relations import known_pairs
from tools import jaccard_from_binary, top_k_indices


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


def indicated_drugs(kg: KnowledgeGraph, drug_nodes: np.ndarray, relation: str = "indication") -> np.ndarray:
    """Positions (in the drug score columns) of drugs with at least one `relation` edge to ANY disease."""
    with_ind = np.unique(known_pairs(kg, relation)[:, 0])
    return np.where(np.isin(drug_nodes, with_ind))[0]


def drug_ranks(scores: np.ndarray, ref_pos: np.ndarray, ks=(10, 50, 100), pool: np.ndarray | None = None) -> dict:
    """Median rank (1 = best) of the reference drugs, and mean recall@k over patients.

    pool : positions of the drugs to rank among (e.g. indicated_drugs). None = all drugs.
    """
    if pool is not None:  # keep only the pool's columns; reference drugs re-indexed inside it
        ref_pos = np.where(np.isin(pool, ref_pos))[0]
        scores = scores[:, pool]
    if len(ref_pos) == 0:
        return {"median_rank": np.nan, **{f"recall@{k}": np.nan for k in ks}}
    ranks = (-scores).argsort(axis=1).argsort(axis=1)[:, ref_pos] + 1  # (patients, n_ref)
    out = {"median_rank": float(np.median(ranks))}
    for k in ks:
        out[f"recall@{k}"] = float((ranks <= k).mean())
    return out


# Real signatures vs null controls
def evaluate_vs_nulls(model, X: np.ndarray, target_pattern: str = "breast",
                      null_kinds=("random", "degree_matched"), seed: int = 0, subtypes=None,
                      drug_pool: str = "all") -> pd.DataFrame:
    """One row per condition (real + null controls) with sub-goal 1 and sub-goal 2 metrics.

    `model` is a fitted model.PatientToDrugModel. `subtypes` is only needed for anchor='subtype'.
    """
    real = model.seeds(X)
    # Contrôles tirés parmi les gènes autorisés dans la signature (filtre min_expr), sinon biais
    pool = model.col_nodes[model.extractor.keep_]
    gdeg = model.graph.degree[model.graph.local_of[pool]]
    conditions = {"real": real}
    for kind in null_kinds:
        conditions[kind] = make_null_seeds(kind, real, pool, gdeg, seed=seed)

    dis_names = model.kg.names(model.graph.disease_nodes)
    tgt = target_diseases(dis_names, target_pattern)
    print(f"{len(tgt)} target diseases matching '{target_pattern}'")

    rows, ref = [], None
    for cond, seeds in conditions.items():
        pred = model.predict(X, seeds=seeds, subtypes=subtypes)
        if ref is None:
            ref = reference_drugs(model.kg, model.graph.disease_nodes, tgt, pred["drug_nodes"])
            print(f"{len(ref)} reference drugs (indications of the target diseases)")
            pool = None
            if drug_pool == "indicated":  # rank only among drugs that treat at least one disease
                pool = indicated_drugs(model.kg, pred["drug_nodes"])
            print(f"drugs ranked: {len(pred['drug_nodes']) if pool is None else len(pool)} ({drug_pool})")
        rows.append({"condition": cond,
                     **hit_rate(pred["disease_scores"], tgt),
                     **drug_ranks(pred["drug_scores"], ref, pool=pool)})
    return pd.DataFrame(rows).set_index("condition").round(3)


# --------------------------------------------------------------------------
# Personnalisation (variante ancrée : anchor != 'none')
# --------------------------------------------------------------------------
# Avec une ancre 'breast cancer', les médicaments du sein sortent bien classés par construction :
# la question devient « le classement se déplace-t-il dans le bon sens selon la patiente ? ».
# Groupes de médicaments -> sous-types chez qui ils devraient monter (connaissances cliniques générales).
DRUG_GROUPS_BRCA = {
    "antiHER2": (["Trastuzumab", "Pertuzumab", "Lapatinib", "Neratinib", "Tucatinib"], ["Her2"]),
    "hormono": (["Tamoxifen", "Letrozole", "Anastrozole", "Exemestane", "Fulvestrant"], ["LumA", "LumB"]),
}


def rank_matrix(scores: np.ndarray) -> np.ndarray:
    """Rang de chaque colonne dans chaque ligne (1 = meilleur score)."""
    return (-scores).argsort(axis=1).argsort(axis=1) + 1


def group_shift(ranks: np.ndarray, drug_names: np.ndarray, labels: np.ndarray, groups: dict) -> dict:
    """Pour chaque groupe : rang médian chez les patientes visées (in), chez les autres (out),
    et shift = out - in (> 0 : le groupe est mieux classé chez les patientes visées)."""
    lower = np.char.lower(np.asarray(drug_names).astype(str))
    labels = np.asarray(labels)
    out = {}
    for g, (drugs, sts) in groups.items():
        cols = np.where(np.isin(lower, [d.lower() for d in drugs]))[0]
        mask = np.isin(labels, sts)
        if len(cols) == 0 or not mask.any() or mask.all():
            out.update({f"{g}_rank_in": np.nan, f"{g}_rank_out": np.nan, f"{g}_shift": np.nan})
            continue
        r_in = float(np.median(ranks[mask][:, cols]))
        r_out = float(np.median(ranks[~mask][:, cols]))
        out.update({f"{g}_rank_in": r_in, f"{g}_rank_out": r_out, f"{g}_shift": r_out - r_in})
    return out


def personalization_metrics(drug_scores: np.ndarray, drug_names: np.ndarray, labels: np.ndarray,
                            ref_pos: np.ndarray, groups: dict, top: int = 20) -> dict:
    """Métriques de personnalisation d'une matrice (patientes x médicaments).

    ref_median_rank    rang médian des médicaments de référence (garde-fou : ne doit pas s'effondrer)
    jaccard_topN       recouvrement moyen des top-N entre patientes (1 = tout le monde a la même liste)
    jaccard_topN_spec  recouvrement intra-sous-type moins inter-sous-types (> 0 = listes propres au sous-type)
    <groupe>_shift     gain de rang du groupe chez les patientes visées (cf. group_shift)
    """
    labels = np.asarray(labels)
    ranks = rank_matrix(drug_scores)
    sim = jaccard_from_binary(top_n_binary(drug_scores, top))
    off = ~np.eye(len(sim), dtype=bool)
    same = labels[:, None] == labels[None, :]
    return {"ref_median_rank": float(np.median(ranks[:, ref_pos])) if len(ref_pos) else np.nan,
            f"jaccard_top{top}": float(sim[off].mean()),
            f"jaccard_top{top}_spec": float(sim[same & off].mean() - sim[~same].mean()),
            **group_shift(ranks, drug_names, labels, groups)}


def evaluate_personalization(model, X: np.ndarray, labels: np.ndarray, subtypes=None,
                             groups: dict = DRUG_GROUPS_BRCA, target_pattern: str = "breast",
                             null_kinds=("random", "degree_matched"), top: int = 20,
                             seed: int = 0) -> pd.DataFrame:
    """Une ligne par condition (réel + contrôles nuls) avec les métriques de personnalisation.

    Dans les contrôles nuls, seule la signature est remplacée ; l'ancre (et donc le sous-type
    pour anchor='subtype') reste celle de la patiente. Un écart réel/nul mesure donc ce
    qu'apporte le profil de la patiente au-delà de l'ancre.
    """
    real = model.seeds(X)
    gdeg = model.graph.degree[model.graph.local_of[model.col_nodes]]
    conditions = {"real": real}
    for kind in null_kinds:
        conditions[kind] = make_null_seeds(kind, real, model.col_nodes, gdeg, seed=seed)
    tgt = target_diseases(model.kg.names(model.graph.disease_nodes), target_pattern)

    rows, ref = [], None
    for cond, seeds in conditions.items():
        pred = model.predict(X, seeds=seeds, subtypes=subtypes)
        if ref is None:
            ref = reference_drugs(model.kg, model.graph.disease_nodes, tgt, pred["drug_nodes"])
        names = model.kg.names(pred["drug_nodes"])
        rows.append({"condition": cond,
                     **personalization_metrics(pred["drug_scores"], names, labels, ref, groups, top)})
    return pd.DataFrame(rows).set_index("condition").round(3)