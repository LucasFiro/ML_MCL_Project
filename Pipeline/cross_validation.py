"""Validation croisée stratifiée (sous-but 1 : maladie <- profil moléculaire).

Question posée : les scores de maladies issus du graphe contiennent-ils assez d'information
pour retrouver le sous-type PAM50 de patientes jamais vues ? On compare la condition réelle
aux contrôles nuls : si un jeu de gènes aléatoires fait aussi bien, il n'y a pas de signal.

Dans chaque pli, les statistiques du z-score (moyenne/écart-type) sont apprises sur le
jeu d'entraînement uniquement.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analysis import make_null_seeds
from model import SignatureExtractor


def _features(disease_scores: np.ndarray) -> np.ndarray:
    if disease_scores.min() < 0:   # z-scores ('null_z') : déjà centrés, pas de log
        return disease_scores
    return np.log10(disease_scores + 1e-6)  # scores très asymétriques -> échelle log

def cross_validate(X: np.ndarray, labels: np.ndarray, model_factory, null_kinds=("random", "degree_matched"),
                   n_splits: int = 5, seed: int = 0) -> pd.DataFrame:
    """Retourne un DataFrame (pli x condition) de balanced accuracy et F1 macro."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    records = []
    for fold, (tr, te) in enumerate(skf.split(X, labels)):
        model = model_factory().fit(X[tr])
        real_seeds = model.seeds(X)
        gdeg = model.graph.degree[model.graph.local_of[model.col_nodes]]
        conditions = {"real": real_seeds}
        for kind in null_kinds:
            conditions[kind] = make_null_seeds(kind, real_seeds, model.col_nodes, gdeg, seed=seed + fold)
        for cond, seeds in conditions.items():
            F = _features(model.disease_scores(seeds))
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=0.05,
                                                                     class_weight="balanced"))
            clf.fit(F[tr], labels[tr])
            pred = clf.predict(F[te])
            records.append({"fold": fold, "condition": cond,
                            "balanced_accuracy": balanced_accuracy_score(labels[te], pred),
                            "f1_macro": f1_score(labels[te], pred, average="macro")})
        print(f"  pli {fold + 1}/{n_splits} terminé")
    return pd.DataFrame(records)


def _expr_classifier(C: float = 0.01):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=C, class_weight="balanced"))


def predict_subtypes_cv(X: np.ndarray, labels: np.ndarray, n_splits: int = 5, seed: int = 0) -> np.ndarray:
    """Sous-type PAM50 prédit à partir de l'expression, HORS PLI (chaque patiente est prédite par
    un modèle qui ne l'a pas vue). Sert d'ancre réaliste quand on ne connaît que les omiques."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return cross_val_predict(_expr_classifier(), X, labels, cv=skf)


def baseline_cv(X: np.ndarray, labels: np.ndarray, k: int = 100, n_splits: int = 5,
                seed: int = 0) -> pd.DataFrame:
    """Références pour situer cross_validate (mêmes plis, même format de sortie) :

    raw_expression    régression logistique sur l'expression brute (borne haute : PAM50 est
                      défini à partir de l'expression)
    signature_binary  sur l'indicatrice des k gènes de la signature (sans le graphe)
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    records = []
    for fold, (tr, te) in enumerate(skf.split(X, labels)):
        ext = SignatureExtractor(k).fit(X[tr])
        B = np.zeros(X.shape, dtype=np.float32)
        np.put_along_axis(B, ext.transform(X), 1.0, axis=1)
        for cond, F, C in (("raw_expression", X, 0.01), ("signature_binary", B, 0.05)):
            clf = _expr_classifier(C).fit(F[tr], labels[tr])
            pred = clf.predict(F[te])
            records.append({"fold": fold, "condition": cond,
                            "balanced_accuracy": balanced_accuracy_score(labels[te], pred),
                            "f1_macro": f1_score(labels[te], pred, average="macro")})
        print(f"  référence pli {fold + 1}/{n_splits} terminé")
    return pd.DataFrame(records)


def summarize(cv: pd.DataFrame) -> pd.DataFrame:
    return cv.groupby("condition")[["balanced_accuracy", "f1_macro"]].agg(["mean", "std"]).round(3)
