"""Petites fonctions utilitaires partagées par les autres modules."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd


def make_rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


# --------------------------------------------------------------------------
# Identifiants de gènes
# --------------------------------------------------------------------------
def strip_ensembl_version(ids) -> pd.Index:
    """'ENSG00000000003.15' -> 'ENSG00000000003'."""
    return pd.Index(ids).str.replace(r"\.\d+$", "", regex=True)


# Alias courants des étiquettes d'essais protéomiques -> symbole HGNC.
# Liste NON exhaustive : à compléter en regardant les étiquettes non reconnues.
PROTEIN_ALIASES = {
    "4EBP1": "EIF4EBP1", "1433BETA": "YWHAB", "1433EPSILON": "YWHAE",
    "1433ZETA": "YWHAZ", "ACC1": "ACACA", "BETACATENIN": "CTNNB1",
    "CMET": "MET", "CMYC": "MYC", "CRAF": "RAF1", "ERALPHA": "ESR1",
    "HER2": "ERBB2", "HER3": "ERBB3", "PR": "PGR", "P53": "TP53",
    "S6": "RPS6", "ECADHERIN": "CDH1", "NCADHERIN": "CDH2",
    "CAVEOLIN1": "CAV1", "AMPKALPHA": "PRKAA1",
}
_PHOSPHO_SUFFIX = re.compile(r"_p[STY]\d+.*$", flags=re.IGNORECASE)


def protein_to_symbol(label: str) -> str:
    """'4EBP1_pS65' -> 'EIF4EBP1' ; 'Tyro3' -> 'TYRO3'."""
    base = _PHOSPHO_SUFFIX.sub("", str(label)).upper()
    return PROTEIN_ALIASES.get(base, base)


def collapse_duplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Moyenne des colonnes portant le même nom (ex. plusieurs phospho-sites)."""
    if df.columns.is_unique:
        return df
    return df.T.groupby(level=0).mean().T


# --------------------------------------------------------------------------
# Calcul numérique
# --------------------------------------------------------------------------
def zscore(X: np.ndarray, mean=None, std=None):
    """Z-score par colonne. Passer mean/std pour réutiliser ceux d'un jeu d'entraînement."""
    if mean is None:
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std = np.where(std < 1e-8, 1.0, std)
    return (X - mean) / std, mean, std


def top_k_indices(S: np.ndarray, k: int) -> np.ndarray:
    """Indices des k plus grandes valeurs de chaque ligne, triés par valeur décroissante."""
    k = min(k, S.shape[1])
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(S, idx, axis=1), axis=1)
    return np.take_along_axis(idx, order, axis=1)


def jaccard_from_binary(B: np.ndarray) -> np.ndarray:
    """Matrice de Jaccard (n x n) à partir d'une matrice binaire (n x m)."""
    B = B.astype(np.float32)
    inter = B @ B.T
    sizes = B.sum(axis=1)
    union = sizes[:, None] + sizes[None, :] - inter
    return inter / np.maximum(union, 1.0)


def spearman(a, b) -> float:
    return float(pd.Series(np.asarray(a)).corr(pd.Series(np.asarray(b)), method="spearman"))
