"""La signature parle-t-elle de cancer du sein ?

Idée : si une forte part des k gènes d'une patiente sont des gènes du cancer du sein, la
méthode devrait retrouver le cancer du sein. On mesure donc, pour chaque patiente, la part de
sa signature qui appartient à deux listes de référence :
    literature  gènes connus du cancer du sein : les 50 gènes PAM50 + des gènes moteurs connus
    graph       gènes reliés (arête disease_protein) à une maladie 'breast' du graphe TxGNN
et on la compare aux mêmes signatures remplacées par des gènes au hasard ('random') ou au
hasard de même connectivité ('degree_matched').

Lecture :
  - réel >> contrôles : la signature contient bien du cancer du sein. Si la méthode ne retrouve
    pas la maladie malgré tout, le problème est en aval (graphe / embeddings).
  - réel ≈ contrôles : la signature ne parle pas de cancer du sein (attendu, car les z-scores
    comparent les patientes entre elles : ce qui est commun à toutes disparaît).
Enfin, on regarde si les patientes qui ont le plus de gènes « sein » ont aussi les maladies
'breast' les mieux classées par le PageRank (corrélation de Spearman).

Usage :
    python signature_validation.py --synthetic
    python signature_validation.py --data-dir ../Data --out ../results
    python signature_validation.py --data-dir ../Data --out ../results --min-expr 0.5   # filtre les gènes peu exprimés
Sorties : signature_validation*.csv, signature_top_genes*.csv, signature_validation*.png
(suffixe _minexpr<q> quand --min-expr > 0)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from analysis import make_null_seeds  # noqa: E402
from evaluation import target_diseases  # noqa: E402
from load_data import DISEASE, GENE, KnowledgeGraph  # noqa: E402
from main import load_inputs  # noqa: E402
from model import DEFAULT_PPR_RELATIONS, PatientToDrugModel, build_ppr_graph  # noqa: E402
from tools import zscore  # noqa: E402

# Les 50 gènes du classifieur PAM50 (Parker et al., J Clin Oncol 2009)
PAM50_GENES = [
    "ACTR3B", "ANLN", "BAG1", "BCL2", "BIRC5", "BLVRA", "CCNB1", "CCNE1", "CDC20", "CDC6",
    "CDH3", "CENPF", "CEP55", "CXXC5", "EGFR", "ERBB2", "ESR1", "EXO1", "FGFR4", "FOXA1",
    "FOXC1", "GPR160", "GRB7", "KIF2C", "KRT14", "KRT17", "KRT5", "MAPT", "MDM2", "MELK",
    "MIA", "MKI67", "MLPH", "MMP11", "MYBL2", "MYC", "NAT1", "NDC80", "NUF2", "ORC6",
    "PGR", "PHGDH", "PTTG1", "RRM2", "SFRP1", "SLC39A6", "TMEM45B", "TYMS", "UBE2C", "UBE2T",
]
# Gènes de prédisposition et gènes moteurs fréquemment mutés dans le cancer du sein
DRIVER_GENES = [
    "BRCA1", "BRCA2", "PALB2", "CHEK2", "ATM", "TP53", "PTEN", "CDH1", "STK11",
    "PIK3CA", "AKT1", "GATA3", "MAP3K1", "MAP2K4", "KMT2C", "CBFB", "RUNX1", "TBX3", "NF1", "RB1",
]
LITERATURE_GENES = sorted(set(PAM50_GENES + DRIVER_GENES))


def graph_genes(kg: KnowledgeGraph, pattern: str = "breast") -> np.ndarray:
    """Indices globaux des gènes reliés (disease_protein) à une maladie dont le nom contient `pattern`."""
    dis = kg.nodes_of_type(DISEASE)
    targets = set(dis[target_diseases(kg.names(dis), pattern)])
    e = kg.edges[kg.edges["relation"] == "disease_protein"]
    x, y = e["x_index"].to_numpy(), e["y_index"].to_numpy()
    genes = np.r_[y[np.isin(x, list(targets))], x[np.isin(y, list(targets))]]
    return np.unique(genes[kg.node_type[genes] == GENE])


def reference_sets(kg, col_nodes, pattern="breast", literature=LITERATURE_GENES) -> dict:
    """{nom: masque booléen sur les colonnes de X} des gènes de chaque liste de référence."""
    names = pd.Series(kg.names(col_nodes)).str.upper().to_numpy()
    sets = {"graph": np.isin(col_nodes, graph_genes(kg, pattern))}
    if literature:
        sets["literature"] = np.isin(names, [g.upper() for g in literature])
    for name, mask in sets.items():
        print(f"  liste '{name}' : {mask.sum()} gènes parmi les {len(col_nodes)} de X")
    return sets


def fractions(seeds: list, col_nodes: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Part de chaque signature (indices globaux) qui tombe dans la liste `mask`."""
    ref = set(np.asarray(col_nodes)[mask])
    return np.array([np.mean([g in ref for g in s]) for s in seeds])


def best_target_rank(disease_scores: np.ndarray, target_pos: np.ndarray) -> np.ndarray:
    """Rang (1 = meilleur) de la maladie cible la mieux classée, pour chaque patiente."""
    ranks = (-disease_scores).argsort(axis=1).argsort(axis=1) + 1
    return ranks[:, target_pos].min(axis=1)


def top_genes(X, col_nodes, kg, seeds_idx, sets, n=30) -> pd.DataFrame:
    """Gènes qui reviennent le plus souvent dans les signatures, avec leur z-score moyen."""
    Z, _, _ = zscore(X)
    counts = np.bincount(seeds_idx.ravel(), minlength=X.shape[1])
    order = np.argsort(-counts)[:n]
    in_sig = np.zeros(X.shape, dtype=bool)
    np.put_along_axis(in_sig, seeds_idx, True, axis=1)
    rows = []
    for j in order:
        z = Z[in_sig[:, j], j]  # z-scores du gène chez les patientes où il est dans la signature
        rows.append({"gene": kg.names([col_nodes[j]])[0],
                     "pct_patients": round(100 * counts[j] / len(X), 1),
                     "mean_abs_z": round(float(np.abs(z).mean()), 2),
                     "pct_up": round(100 * float((z > 0).mean()), 1),  # % de fois où il est SUR-exprimé
                     **{f"in_{name}": bool(mask[j]) for name, mask in sets.items()}})
    return pd.DataFrame(rows)


def plot(frac: pd.DataFrame, rank_df: pd.DataFrame, rho: dict, path: Path):
    sets = [c for c in frac.columns if c != "condition"]
    conds = ["real", "random", "degree_matched"]
    colors = {"real": "C0", "random": "0.7", "degree_matched": "0.45"}
    labels = {"real": "réel", "random": "gènes au hasard", "degree_matched": "gènes même degré"}
    fig, axes = plt.subplots(1, len(sets) + 1, figsize=(4.2 * (len(sets) + 1), 3.8))
    for ax, s in zip(axes, sets):
        data = [100 * frac.loc[frac.condition == c, s].to_numpy() for c in conds]
        bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.6)
        for patch, c in zip(bp["boxes"], conds):
            patch.set_facecolor(colors[c])
        ax.set_xticks(range(1, len(conds) + 1), [labels[c] for c in conds], rotation=15, fontsize=8)
        ax.set_ylabel("% de la signature")
        ax.set_title(f"gènes « sein » ({s})", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    ax = axes[-1]
    s = sets[0]
    ax.scatter(100 * rank_df[s], rank_df["best_rank"], s=6, alpha=0.4, color="C0")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.invert_yaxis()
    ax.set_xlabel(f"% de la signature dans la liste '{s}'")
    ax.set_ylabel("rang de la 1re maladie « sein » (log)")
    ax.set_title(f"plus de gènes « sein » → maladie mieux classée ?\nSpearman ρ = {rho[s]:.2f}", fontsize=10)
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
    p.add_argument("--k", type=int, default=100)
    p.add_argument("--min-expr", type=float, default=0.0,
                   help="exclut les gènes dont l'expression moyenne est sous ce quantile (ex. 0.25, 0.5)")
    p.add_argument("--target", default="breast")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"_minexpr{args.min_expr:g}" if args.min_expr > 0 else ""  # ne pas écraser les sorties sans filtre

    X, labels, _, kg, col_nodes, _ = load_inputs(args, out)
    literature = LITERATURE_GENES
    if args.synthetic:  # pas de vrais noms de gènes ni de maladie 'breast' dans le jeu factice
        args.target, literature = "LumA", None

    # 1. Signatures réelles et contrôles
    graph = build_ppr_graph(kg, DEFAULT_PPR_RELATIONS)
    model = PatientToDrugModel(kg, graph, col_nodes, k=args.k, min_expr=args.min_expr).fit(X)
    keep = model.extractor.keep_
    print(f"Gènes autorisés dans la signature : {keep.sum()} / {len(keep)} (min_expr = {args.min_expr})")
    seeds_idx = model.extractor.transform(X)
    real = [col_nodes[row] for row in seeds_idx]
    # Contrôles tirés parmi les MÊMES gènes autorisés, sinon la comparaison serait biaisée
    pool, gdeg = col_nodes[keep], graph.degree[graph.local_of[col_nodes[keep]]]
    conditions = {"real": real,
                  "random": make_null_seeds("random", real, pool, gdeg),
                  "degree_matched": make_null_seeds("degree_matched", real, pool, gdeg)}

    # 2. Part de chaque signature dans les listes de référence
    print("Listes de référence :")
    sets = reference_sets(kg, col_nodes, args.target, literature)
    frac = pd.concat([pd.DataFrame({"condition": c, **{s: fractions(seeds, col_nodes, m) for s, m in sets.items()}})
                      for c, seeds in conditions.items()], ignore_index=True)
    frac.to_csv(out / f"signature_validation{tag}.csv", index=False)
    summary = (100 * frac.groupby("condition")[list(sets)].mean()).round(2)
    print(f"\n% moyen de la signature (k = {args.k}) dans chaque liste :")
    print(summary.loc[["real", "random", "degree_matched"]].to_string())

    # 3. Plus de gènes « sein » -> maladie « sein » mieux classée ?
    tgt = target_diseases(kg.names(graph.disease_nodes), args.target)
    rank_df = frac[frac.condition == "real"].reset_index(drop=True)
    rank_df["best_rank"] = best_target_rank(model.disease_scores(real), tgt)
    rho = {s: spearmanr(rank_df[s], rank_df["best_rank"])[0] for s in sets}
    print(f"\nRang médian de la 1re maladie '{args.target}' : {rank_df['best_rank'].median():.0f} "
          f"sur {len(graph.disease_nodes)}")
    for s, r in rho.items():
        print(f"Spearman (% liste '{s}' vs rang) : {r:.2f}   (négatif = plus de gènes -> mieux classé)")

    # 4. Gènes les plus fréquents dans les signatures (pour la recherche bibliographique)
    tops = top_genes(X, col_nodes, kg, seeds_idx, sets)
    tops.to_csv(out / f"signature_top_genes{tag}.csv", index=False)
    print("\nGènes les plus fréquents dans les signatures :")
    print(tops.head(15).to_string(index=False))

    plot(frac, rank_df, rho, out / f"signature_validation{tag}.png")
    print(f"\nFigure : {(out / f'signature_validation{tag}.png').resolve()}")


if __name__ == "__main__":
    main()