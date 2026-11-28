"""Combien d'information garde la signature selon sa taille k ? (réunion Chaimae, 26 nov.)

Pour chaque k, on prédit le sous-type PAM50 (validation croisée stratifiée) à partir de :
    signature_binary    1 si le gène est dans le top-k de la patiente, 0 sinon (ce que voit le graphe)
    signature_weighted  le z-score du gène s'il est dans le top-k, 0 sinon (garde intensité et sens)
    graph (option)      scores de maladies du PageRank lancé depuis la signature
et on compare à l'expression brute (tous les gènes) et au hasard (1 / nb de sous-types).

Régularisation : la force C de la régression logistique est choisie par une validation
croisée INTERNE au pli d'entraînement (LogisticRegressionCV), pour chaque k. Avec un C fixe,
un k petit et un k grand ne seraient pas comparés à armes égales.

Usage :
    python signature_size.py --synthetic
    python signature_size.py --data-dir ../Data --out ../results
    python signature_size.py --data-dir ../Data --out ../results --graph      # + signature -> graphe (plus long)
Sorties : signature_size.csv (une ligne par pli x condition x k) et signature_size.png
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegressionCV  # noqa: E402
from sklearn.metrics import balanced_accuracy_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from cross_validation import _features  # noqa: E402
from main import load_inputs  # noqa: E402
from model import DEFAULT_PPR_RELATIONS, PatientToDrugModel, build_ppr_graph  # noqa: E402
from tools import top_k_indices, zscore  # noqa: E402

CS = np.logspace(-3, 1, 5)  # forces de régularisation testées dans le pli d'entraînement
warnings.filterwarnings("ignore", category=FutureWarning)  # annonces de changements de sklearn, sans effet ici


def classifier():
    return make_pipeline(StandardScaler(), LogisticRegressionCV(
        Cs=CS, cv=3, class_weight="balanced", scoring="balanced_accuracy", max_iter=2000))


def signature_features(Z: np.ndarray, k: int, keep: np.ndarray | None = None):
    """Matrices binaire et pondérée (z-score) des k gènes les plus atypiques de chaque patiente.
    keep : masque des gènes autorisés (filtre d'expression) ; None = tous."""
    score = np.abs(Z) if keep is None else np.where(keep, np.abs(Z), -np.inf)
    idx = top_k_indices(score, k)
    B = np.zeros_like(Z, dtype=np.float32)
    np.put_along_axis(B, idx, 1.0, axis=1)
    return B, B * Z


def run(X, labels, ks, n_splits=5, seed=0, graph_ks=(), kg=None, graph=None, col_nodes=None, min_expr=0.0):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rows = []

    def score(cond, k, F, tr, te, fold):
        clf = classifier().fit(F[tr], labels[tr])
        C = float(clf[-1].C_[0])
        rows.append({"fold": fold, "condition": cond, "k": k, "C": C,
                     "balanced_accuracy": balanced_accuracy_score(labels[te], clf.predict(F[te]))})

    for fold, (tr, te) in enumerate(skf.split(X, labels)):
        _, mean, std = zscore(X[tr])            # statistiques apprises sur l'entraînement seulement
        Z, _, _ = zscore(X, mean, std)
        keep = mean >= np.quantile(mean, min_expr) if min_expr > 0 else None  # filtre appris sur l'entraînement
        score("raw_expression", X.shape[1], X, tr, te, fold)
        for k in ks:
            B, W = signature_features(Z, k, keep)
            score("signature_binary", k, B, tr, te, fold)
            score("signature_weighted", k, W, tr, te, fold)
        for k in graph_ks:
            model = PatientToDrugModel(kg, graph, col_nodes, k=k, min_expr=min_expr).fit(X[tr])
            score("graph", k, _features(model.disease_scores(model.seeds(X))), tr, te, fold)
        print(f"  pli {fold + 1}/{n_splits} terminé")
    return pd.DataFrame(rows)


def plot(res: pd.DataFrame, n_classes: int, path: Path):
    stats = res.groupby(["condition", "k"])["balanced_accuracy"].agg(["mean", "std"]).reset_index()
    style = {"signature_binary": ("signature binaire (0/1)", "C0"),
             "signature_weighted": ("signature pondérée (z-score)", "C2"),
             "graph": ("signature binaire → graphe", "C3")}
    fig, ax = plt.subplots(figsize=(8.5, 4))
    for cond, (lab, col) in style.items():
        s = stats[stats.condition == cond]
        if len(s):
            ax.errorbar(s["k"], s["mean"], yerr=s["std"], fmt="o-", color=col, ms=4, capsize=3, label=lab)
    raw = stats[stats.condition == "raw_expression"].iloc[0]
    ax.axhline(raw["mean"], color="C1", ls="-", lw=1.2, label=f"expression brute, tous les gènes ({raw['mean']:.2f})")
    ax.axhline(1 / n_classes, color="k", ls="--", lw=0.8, label="hasard")
    ax.set_xscale("log")
    ax.set_xlabel("taille de la signature k (nb de gènes, échelle log)")
    ax.set_ylabel("balanced accuracy (CV)")
    ax.set_ylim(0, 1)
    ax.set_title("Prédiction du sous-type PAM50 selon la taille de la signature")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--data-dir", default="Data")
    p.add_argument("--omics", nargs="+", default=["transcriptomics"], choices=["transcriptomics", "proteomics"])
    p.add_argument("--mapping-csv", default=None)
    p.add_argument("--ks", type=int, nargs="+", default=[10, 25, 50, 100, 200, 500, 1000, 2000, 5000])
    p.add_argument("--graph", action="store_true", help="ajoute signature -> graphe (PageRank, plus long)")
    p.add_argument("--graph-ks", type=int, nargs="+", default=[25, 50, 100, 200, 500])
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--min-expr", type=float, default=0.0,
                   help="exclut de la signature les gènes dont l'expression moyenne est sous ce quantile")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"_minexpr{args.min_expr:g}" if args.min_expr > 0 else ""  # ne pas écraser les sorties sans filtre

    X, labels, _, kg, col_nodes, _ = load_inputs(args, out)
    ks = [k for k in args.ks if k < X.shape[1]]
    graph_ks, graph = (), None
    if args.graph:
        graph = build_ppr_graph(kg, DEFAULT_PPR_RELATIONS)
        graph_ks = [k for k in args.graph_ks if k < X.shape[1]]

    res = run(X, labels, ks, args.n_splits, graph_ks=graph_ks, kg=kg, graph=graph, col_nodes=col_nodes,
              min_expr=args.min_expr)
    res.to_csv(out / f"signature_size{tag}.csv", index=False)
    plot(res, len(np.unique(labels)), out / f"signature_size{tag}.png")

    pd.set_option("display.width", 200)
    table = res.pivot_table(index="k", columns="condition", values="balanced_accuracy").round(3)
    print("\nBalanced accuracy moyenne (CV) selon k :")
    print(table.to_string())
    print("\nC choisi (médiane sur les plis) :")
    print(res.pivot_table(index="k", columns="condition", values="C", aggfunc="median").to_string())
    print(f"\nFigure : {(out / f'signature_size{tag}.png').resolve()}")


if __name__ == "__main__":
    main()