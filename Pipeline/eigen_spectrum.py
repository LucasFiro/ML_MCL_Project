"""Spectre de S = XᵀX / n (covariance des gènes, X = expression z-scorée, patientes x gènes),
comparé à la loi de Marchenko–Pastur d'une matrice de bruit pur de même taille, et à un null par
permutation (chaque gène mélangé indépendamment entre patientes : mêmes distributions, plus aucune
corrélation entre gènes). k = nb de valeurs propres au-dessus de la plus grande valeur propre du null.

Les valeurs propres non nulles de XᵀX/n sont celles de XXᵀ/n (n x n) : on passe par la SVD de X,
sans jamais construire la matrice gènes x gènes.

Usage :
    python eigen_spectrum.py --data-dir ../Data --out ../figures
Sorties : figures/eigen_spectrum.png, results/eigen_spectrum.csv (valeurs propres triées)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from main import load_inputs  # noqa: E402
from tools import zscore  # noqa: E402

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def mp_density(lam, gamma):
    """Densité de Marchenko–Pastur des valeurs propres NON NULLES de XᵀX/n (gamma = p/n > 1, variance 1)."""
    a, b = (np.sqrt(gamma) - 1) ** 2, (np.sqrt(gamma) + 1) ** 2
    d = np.zeros_like(lam, dtype=float)
    m = (lam > a) & (lam < b)
    d[m] = np.sqrt((b - lam[m]) * (lam[m] - a)) / (2 * np.pi * lam[m])
    return d  # normalisée sur les valeurs propres non nulles


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--data-dir", default="Data")
    p.add_argument("--omics", nargs="+", default=["transcriptomics"])
    p.add_argument("--mapping-csv", default=None)
    p.add_argument("--results", default="../results")
    p.add_argument("--out", default="../figures")
    p.add_argument("--n-perm", type=int, default=5, help="nb de permutations pour le null")
    args = p.parse_args()
    res, out = Path(args.results), Path(args.out)
    res.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    X, *_ = load_inputs(args, res)
    Z, _, std = zscore(X.astype(np.float64))
    Z = Z[:, std > 1e-8]                       # gènes constants : aucune variance, on les retire
    n, p_eff = Z.shape
    gamma = p_eff / n
    s = np.linalg.svd(Z, compute_uv=False)
    lam = np.sort(s ** 2 / n)[::-1]             # valeurs propres non nulles de S = ZᵀZ / n
    lam = lam[lam > 1e-8 * lam[0]]              # le centrage retire un degré de liberté : n - 1 non nulles
    edge = (1 + np.sqrt(gamma)) ** 2
    n_out = int((lam > edge).sum())

    # Null par permutation : chaque gène est mélangé indépendamment entre les patientes.
    # On garde la distribution de chaque gène mais on détruit toutes les corrélations entre gènes.
    rng = np.random.default_rng(0)
    null = []
    for i in range(args.n_perm):
        sp = np.linalg.svd(rng.permuted(Z, axis=0), compute_uv=False)
        lp = np.sort(sp ** 2 / n)[::-1]
        null.append(lp[lp > 1e-8 * lp[0]])
        print(f"  permutation {i + 1}/{args.n_perm} : plus grande valeur propre = {null[-1][0]:.1f}")
    thr = max(lp[0] for lp in null)              # plus grande valeur propre sur toutes les permutations
    k_perm = int((lam > thr).sum())
    null_all = np.concatenate(null)

    pd.Series(lam, name="eigenvalue").to_csv(res / "eigen_spectrum.csv", index_label="rank")
    print(f"n = {n} patientes, p = {p_eff} gènes, gamma = p/n = {gamma:.1f}")
    print(f"bord du bulk de Marchenko–Pastur (sigma2 = 1) : {edge:.1f}  ->  {n_out} au-dessus")
    print(f"seuil du null par permutation ({args.n_perm} perm.) : {thr:.1f}  ->  k = {k_perm} au-dessus")
    print("10 plus grandes :", np.round(lam[:10], 1))

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    # Gauche : tout le spectre, échelle log, avec le spectre des données permutées
    lo, hi = min(lam.min(), null_all.min()), lam.max()
    bins = np.logspace(np.log10(lo), np.log10(hi), 60)
    axes[0].hist(lam, bins=bins, color="C0", label="données")
    axes[0].hist(null_all, bins=bins, weights=np.full(len(null_all), 1 / args.n_perm),
                 color="0.5", alpha=0.6, label="gènes permutés")
    axes[0].set_xscale("log")
    axes[0].axvline(thr, color="k", ls="--", lw=1, label=f"seuil permutation ({thr:.0f})")
    axes[0].set_xlabel("valeur propre de S (échelle log)")
    axes[0].set_ylabel("nombre")
    axes[0].set_title(f"Spectre complet : k = {k_perm} au-dessus du null")
    axes[0].legend(fontsize=8)
    # Droite : le bulk, données vs permutations vs Marchenko–Pastur (sigma2 = 1)
    xmax = edge * 1.5
    zoom, zoom_null = lam[lam < xmax], null_all[null_all < xmax]
    b = np.linspace(0, xmax, 60)
    axes[1].hist(zoom, bins=b, density=True, color="C0", alpha=0.8, label="données")
    axes[1].hist(zoom_null, bins=b, density=True, color="0.5", alpha=0.5, label="gènes permutés")
    grid = np.linspace(1e-3, xmax, 500)
    axes[1].plot(grid, mp_density(grid, gamma) * len(lam) / len(zoom), color="C3", lw=1.5,
                 label="Marchenko–Pastur (σ² = 1)")
    axes[1].axvline(thr, color="k", ls="--", lw=1)
    axes[1].set_xlabel("valeur propre de S")
    axes[1].set_ylabel("densité")
    axes[1].set_title(f"Zoom sur le bulk (γ = p/n = {gamma:.1f})")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "eigen_spectrum.png", dpi=150)
    print(f"Figure : {(out / 'eigen_spectrum.png').resolve()}")


if __name__ == "__main__":
    main()
