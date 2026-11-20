"""Analyse des résultats et contrôles nuls (cf. diapo 6)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from tools import jaccard_from_binary, spearman, top_k_indices

# Médicaments attendus par sous-type (connaissances cliniques générales) : simple garde-fou.
# Les noms doivent correspondre à node_name dans node.csv (comparaison insensible à la casse).
EXPECTED_DRUGS_BRCA = {
    "Her2": ["Trastuzumab", "Lapatinib", "Pertuzumab", "Neratinib"],
    "LumA": ["Tamoxifen", "Letrozole", "Anastrozole", "Exemestane", "Fulvestrant"],
    "LumB": ["Tamoxifen", "Letrozole", "Anastrozole", "Exemestane", "Fulvestrant"],
}


# --------------------------------------------------------------------------
# Spécificité par sous-type
# --------------------------------------------------------------------------
def top_n_binary(scores: np.ndarray, n: int) -> np.ndarray:
    idx = top_k_indices(scores, n)
    B = np.zeros(scores.shape, dtype=bool)
    np.put_along_axis(B, idx, True, axis=1)
    return B


def _specificity_from_sim(sim: np.ndarray, labels: np.ndarray) -> float:
    """Jaccard moyen intra-sous-type moins Jaccard moyen inter-sous-types."""
    same = labels[:, None] == labels[None, :]
    off_diag = ~np.eye(len(labels), dtype=bool)
    return float(sim[same & off_diag].mean() - sim[~same].mean())


def subtype_similarity(scores: np.ndarray, labels: np.ndarray, n: int = 10):
    """Matrice (sous-type x sous-type) de Jaccard moyen entre top-n, et score de spécificité."""
    sim = jaccard_from_binary(top_n_binary(scores, n))
    groups = pd.unique(labels)
    mat = pd.DataFrame(index=groups, columns=groups, dtype=float)
    for a in groups:
        for b in groups:
            block = sim[np.ix_(labels == a, labels == b)]
            if a == b:
                block = block[~np.eye(len(block), dtype=bool)] if len(block) > 1 else np.array([np.nan])
            mat.loc[a, b] = np.nanmean(block)
    return mat, _specificity_from_sim(sim, labels)


def permutation_null(scores: np.ndarray, labels: np.ndarray, n: int = 10, n_perm: int = 200, seed: int = 0):
    """Contrôle 3 ('selection shuffle') : les signatures sont réassignées au hasard entre patientes.

    Le PageRank étant déterministe, permuter les signatures revient à permuter les étiquettes
    de sous-type. Si la spécificité observée n'est pas au-dessus de cette distribution,
    le signal n'est pas spécifique à la patiente.
    """
    rng = np.random.default_rng(seed)
    sim = jaccard_from_binary(top_n_binary(scores, n))
    obs = _specificity_from_sim(sim, labels)
    null = np.array([_specificity_from_sim(sim, rng.permutation(labels)) for _ in range(n_perm)])
    p = (1 + (null >= obs).sum()) / (1 + n_perm)
    return obs, null, p


# --------------------------------------------------------------------------
# Contrôles nuls sur les graines (contrôles 1 et 2)
# --------------------------------------------------------------------------
def make_null_seeds(kind: str, real_seeds: list, col_nodes: np.ndarray, col_degree: np.ndarray,
                    seed: int = 0, n_bins: int = 20) -> list:
    """Remplace chaque signature par un jeu de gènes de même taille.

    'random'         : gènes tirés au hasard (teste le hasard)
    'degree_matched' : chaque gène est remplacé par un gène de degré voisin (teste la topologie)
    """
    rng = np.random.default_rng(seed)
    col_nodes = np.asarray(col_nodes)
    pos_of = {g: i for i, g in enumerate(col_nodes)}
    if kind == "random":
        return [rng.choice(col_nodes, len(s), replace=False) for s in real_seeds]
    if kind == "degree_matched":
        edges = np.unique(np.quantile(col_degree, np.linspace(0, 1, n_bins + 1)))
        bins = np.clip(np.digitize(col_degree, edges[1:-1]), 0, len(edges) - 2)
        members = {b: np.where(bins == b)[0] for b in np.unique(bins)}
        out = []
        for s in real_seeds:
            picks = [rng.choice(members[bins[pos_of[g]]]) for g in s]
            out.append(col_nodes[np.array(picks)])
        return out
    raise ValueError(kind)


# --------------------------------------------------------------------------
# Biais de degré et médicaments attendus
# --------------------------------------------------------------------------
def disease_frequency(disease_scores: np.ndarray, disease_names: np.ndarray, disease_degree: np.ndarray,
                      n: int = 10) -> pd.DataFrame:
    """Fréquence d'apparition de chaque maladie dans les top-n, avec son degré dans le graphe."""
    freq = top_n_binary(disease_scores, n).mean(axis=0)
    df = pd.DataFrame({"disease": disease_names, "freq_in_top": freq, "degree": disease_degree})
    return df.sort_values("freq_in_top", ascending=False).reset_index(drop=True)


def degree_bias(freq_df: pd.DataFrame) -> float:
    """Corrélation de Spearman entre fréquence dans les top-n et degré (proche de 0 = bon signe)."""
    return spearman(freq_df["freq_in_top"], freq_df["degree"])


def expected_drug_ranks(drug_scores: np.ndarray, drug_names: np.ndarray, labels: np.ndarray,
                        expected: dict) -> pd.DataFrame:
    """Rang médian (1 = meilleur) des médicaments attendus, par sous-type ; comparé au rang médian global."""
    ranks = (-drug_scores).argsort(axis=1).argsort(axis=1) + 1
    lower = np.char.lower(drug_names.astype(str))
    rows = []
    for st, drugs in expected.items():
        cols = [np.where(lower == d.lower())[0] for d in drugs]
        cols = np.concatenate([c for c in cols if len(c)]) if any(len(c) for c in cols) else np.array([], int)
        if len(cols) == 0:
            rows.append({"subtype": st, "n_found": 0, "median_rank": np.nan, "median_rank_other": np.nan})
            continue
        mask = labels == st
        rows.append({"subtype": st, "n_found": len(cols),
                     "median_rank": float(np.median(ranks[mask][:, cols])),
                     "median_rank_other": float(np.median(ranks[~mask][:, cols])) if (~mask).any() else np.nan})
    return pd.DataFrame(rows).set_index("subtype")
