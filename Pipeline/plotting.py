"""Graphiques. Chaque fonction sauvegarde la figure si `path` est donné."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : on écrit dans des fichiers
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]


def _finish(fig, path):
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_subtype_similarity(mat: pd.DataFrame, path=None, title="Jaccard moyen des top-n maladies"):
    """Heatmap sous-type x sous-type : la diagonale doit dépasser le reste."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(mat.values.astype(float), cmap="viridis")
    ax.set_xticks(range(len(mat)), mat.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(mat)), mat.index)
    for i in range(len(mat)):
        for j in range(len(mat)):
            ax.text(j, i, f"{mat.values[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)
    ax.set_title(title)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    _finish(fig, path)


def plot_permutation_null(obs: float, null: np.ndarray, p: float, path=None):
    """Spécificité observée vs distribution obtenue en mélangeant les signatures."""
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.hist(null, bins=30, color=PALETTE[0], alpha=0.8, label="signatures mélangées")
    ax.axvline(obs, color=PALETTE[3], lw=2, label=f"observé (p = {p:.3f})")
    ax.set_xlabel("Spécificité (Jaccard intra - inter sous-type)")
    ax.set_ylabel("Fréquence")
    ax.legend()
    _finish(fig, path)


def plot_cv_results(cv: pd.DataFrame, path=None, metric="balanced_accuracy"):
    """Réel vs contrôles nuls, un point par pli."""
    conds = list(cv["condition"].unique())
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, c in enumerate(conds):
        v = cv.loc[cv["condition"] == c, metric].to_numpy()
        ax.bar(i, v.mean(), color=PALETTE[i % len(PALETTE)], alpha=0.8)
        ax.scatter(np.full(len(v), i), v, color="k", s=14, zorder=3)
    ax.set_xticks(range(len(conds)), conds)
    ax.set_ylabel(metric)
    ax.set_title("Prédiction du sous-type PAM50 (validation croisée)")
    _finish(fig, path)


def plot_degree_bias(freq_df: pd.DataFrame, rho: float, path=None):
    """Fréquence d'apparition dans les top-n en fonction du degré de la maladie."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(freq_df["degree"], freq_df["freq_in_top"], s=10, alpha=0.6, color=PALETTE[1])
    ax.set_xscale("log")
    ax.set_xlabel("Degré de la maladie (nb de voisins)")
    ax.set_ylabel("Fraction de patientes avec la maladie dans le top-n")
    ax.set_title(f"Biais de degré (Spearman = {rho:.2f})")
    _finish(fig, path)
