"""Comparaison graphique AVANT / APRÈS les améliorations, une amélioration à la fois.

Chaque étape AJOUTE une amélioration à la précédente (ablation cumulative) :
    0. original                 la version d'origine (z-scores / cohorte, |z|, alpha 0.15, ...)
    1. tumeurs seules           les échantillons de tissu normal ne sont plus des « patientes »
    2. réf. tissu normal        z-scores calculés par rapport au tissu normal, pas à la cohorte
    3. gènes sur-exprimés       signature = top-k des z les plus POSITIFS (sig_mode='up')
    4. PPR alpha = 0.5          PageRank plus local (moins de masse qui file vers les hubs)
    5. maladies >= 5 gènes      les maladies quasi isolées ne peuvent plus être en tête
    6. correction médicaments   chaque médicament est z-scoré contre des maladies au hasard

Toutes les étapes sont évaluées sur les MÊMES patientes (tumeurs étiquetées) avec les mêmes
contrôles nuls ; l'étape 0 apprend toutefois ses z-scores comme le faisait l'original
(tumeurs + éventuels échantillons normaux). Les étapes 1-2 sont sautées s'il n'y a pas de tissu
normal dans les données.

Usage :
    python compare_versions.py --synthetic
    python compare_versions.py --data-dir ../Data --out ../results/compare
    python compare_versions.py --data-dir ../Data --out ../results/compare --cv     # + CV sous-type (long)
Sorties : compare_versions.csv, compare_1_maladies.png, compare_2_medicaments.png (+ compare_3_cv.png)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import analysis  # noqa: E402
from analysis import make_null_seeds  # noqa: E402
from cross_validation import cross_validate  # noqa: E402
from evaluation import (DRUG_GROUPS_BRCA, drug_ranks, hit_rate, indicated_drugs,  # noqa: E402
                        personalization_metrics, reference_drugs, target_diseases)
from main import ORIGINAL, indication_vector, load_inputs  # noqa: E402
from model import DEFAULT_PPR_RELATIONS, DEGREE_MODES, ImprovedPatientToDrugModel, build_ppr_graph  # noqa: E402

# (nom affiché, changement par rapport à l'étape précédente)
STEPS = [
    ("original", {}),
    ("tumeurs seules", {"tumor_only": True}),
    ("réf. tissu normal", {"zref": "normal"}),
    ("gènes sur-exprimés", {"sig_mode": "up"}),
    ("PPR α = 0.5", {"alpha": 0.5}),
    ("maladies ≥ 5 gènes", {"min_disease_genes": 5}),
    ("correction médicaments", {"drug_correct": "null_z"}),
]
COND = {"real": ("réel", "C0"), "random": ("gènes au hasard", "0.75"), "degree_matched": ("gènes même degré", "0.45")}
SYN_SUBTYPES = ["LumA", "LumB", "Basal", "Her2", "Normal"]

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


def cumulative_configs(has_normals: bool, has_ref: bool):
    cfg, out = dict(ORIGINAL), []
    for name, change in STEPS:
        if "tumor_only" in change and not has_normals:
            print(f"  étape '{name}' sautée : aucun échantillon de tissu normal parmi les patientes")
            cfg.update(change)
            continue
        if "zref" in change and not has_ref:
            print(f"  étape '{name}' sautée : pas assez de tissu normal pour servir de référence")
            continue
        cfg.update(change)
        out.append((name, dict(cfg)))
    return out


def evaluate_step(model, X, labels, tgt, groups, drug_pool, top_n, top=20, seed=0):
    """Mêmes métriques que evaluation.py, mais un seul PageRank par condition."""
    real = model.seeds(X)
    pool = model.col_nodes[model.extractor.keep_]
    gdeg = model.graph.degree[model.graph.local_of[pool]]
    conditions = {"real": real, **{k: make_null_seeds(k, real, pool, gdeg, seed=seed)
                                   for k in ("random", "degree_matched")}}
    rows, ref, dpool = [], None, None
    for cond, seeds in conditions.items():
        pred = model.predict(X, seeds=seeds)
        if ref is None:
            ref = reference_drugs(model.kg, model.graph.disease_nodes, tgt, pred["drug_nodes"])
            dpool = indicated_drugs(model.kg, pred["drug_nodes"]) if drug_pool == "indicated" else None
            names = model.kg.names(pred["drug_nodes"])
        _, spec = analysis.subtype_similarity(pred["disease_scores"], labels, top_n)
        freq = analysis.disease_frequency(pred["disease_scores"], np.arange(len(model.graph.disease_local)),
                                          model.graph.degree[model.graph.disease_local], top_n)
        rows.append({"condition": cond, **hit_rate(pred["disease_scores"], tgt),
                     **drug_ranks(pred["drug_scores"], ref, pool=dpool),
                     "disease_subtype_spec": spec, "degree_bias_rho": analysis.degree_bias(freq),
                     **personalization_metrics(pred["drug_scores"], names, labels, ref, groups, top)})
    return pd.DataFrame(rows), len(ref), len(names)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def _bars(ax, res, steps, col, scale=1.0):
    x = np.arange(len(steps))
    for j, (c, (lab, color)) in enumerate(COND.items()):
        v = [res[(res.step == s) & (res.condition == c)][col].iloc[0] * scale for s in steps]
        ax.bar(x + (j - 1) * 0.27, v, 0.27, color=color, label=lab)
    ax.set_xticks(x, steps, rotation=30, ha="right")


def _legend(fig, ax):
    """Légende commune sous la figure (ne cache aucune barre)."""
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(lab), fontsize=8, frameon=False)


def _gap_line(ax, res, steps, col, label=None, color="C3"):
    """Réel moins le meilleur contrôle nul (métrique où plus haut = mieux)."""
    gaps = [res[res.step == s].set_index("condition")[col].pipe(lambda d: d["real"] - d.drop("real").max())
            for s in steps]
    ax.plot(np.arange(len(steps)), gaps, "o-", color=color, ms=4, label=label)
    ax.axhline(0, color="k", lw=0.8)


def fig_diseases(res, steps, target, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    _bars(axes[0], res, steps, "hit@10", 100)
    axes[0].set_ylabel("% de patientes")
    axes[0].set_title(f"Maladie « {target} » dans le top 10")
    _legend(fig, axes[0])
    _gap_line(axes[1], res, steps, "hit@10")
    axes[1].set_xticks(range(len(steps)), steps, rotation=30, ha="right")
    axes[1].set_ylabel("hit@10 réel − meilleur contrôle")
    axes[1].set_title("Ce qu'apporte la patiente (> 0 = mieux que le hasard)")
    _bars(axes[2], res, steps, "disease_subtype_spec")
    axes[2].set_ylabel("Jaccard intra − inter sous-type")
    axes[2].set_title("Top maladies propres au sous-type")
    fig.suptitle("Sous-objectif 1 : profil → maladies, avant / après", fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  {path}")


def fig_drugs(res, steps, groups, n_drugs, path):
    shift_cols = [f"{g}_shift" for g in groups if f"{g}_shift" in res and res[f"{g}_shift"].notna().any()]
    fig, axes = plt.subplots(1, 2 + (len(shift_cols) > 0), figsize=(13, 4))
    _bars(axes[0], res, steps, "median_rank")
    axes[0].axhline(n_drugs / 2, color="k", ls="--", lw=0.8, label="hasard (n/2)")
    axes[0].set_ylabel(f"rang médian (sur {n_drugs} ; plus bas = mieux)")
    axes[0].set_title("Médicaments de référence, toutes patientes")
    _legend(fig, axes[0])
    _bars(axes[1], res, steps, "jaccard_top20_spec")
    axes[1].set_ylabel("Jaccard intra − inter sous-type")
    axes[1].set_title("Top-20 médicaments propres au sous-type")
    if shift_cols:
        ax = axes[2]
        for i, c in enumerate(shift_cols):
            _gap_line(ax, res, steps, c, label=c.replace("_shift", ""), color=f"C{i + 1}")
        ax.set_xticks(range(len(steps)), steps, rotation=30, ha="right")
        ax.set_ylabel("gain de rang réel − meilleur contrôle")
        ax.set_title("Bon médicament chez la bonne patiente\n(rang chez les autres − chez les visées)")
        ax.legend(fontsize=7)
    fig.suptitle("Sous-objectif 2 : profil → médicaments, avant / après", fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  {path}")


def fig_cv(cv, steps, n_classes, path):
    stats = cv.groupby(["step", "condition"])["balanced_accuracy"].agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(steps))
    for j, (c, (lab, color)) in enumerate(COND.items()):
        m = [stats.loc[(s, c), "mean"] for s in steps]
        e = [stats.loc[(s, c), "std"] for s in steps]
        ax.bar(x + (j - 1) * 0.27, m, 0.27, yerr=e, capsize=2, color=color, label=lab)
    ax.axhline(1 / n_classes, color="k", ls="--", lw=0.8, label="hasard")
    ax.set_xticks(x, steps, rotation=30, ha="right")
    ax.set_ylabel("balanced accuracy (CV)")
    ax.set_ylim(0, 1)
    ax.set_title("Sous-type PAM50 prédit à partir des scores de maladies")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--data-dir", default="Data")
    p.add_argument("--omics", nargs="+", default=["transcriptomics"], choices=["transcriptomics", "proteomics"])
    p.add_argument("--mapping-csv", default=None)
    p.add_argument("--k", type=int, default=100)
    p.add_argument("--top-n", type=int, default=10)
    p.add_argument("--degree-correct", default="stationary", choices=DEGREE_MODES)
    p.add_argument("--emb-mode", default="mix", choices=["genes", "diseases", "mix"])
    p.add_argument("--rel", default="auto", choices=["auto", "none"])
    p.add_argument("--drug-pool", default="all", choices=["all", "indicated"])
    p.add_argument("--target", default="breast")
    p.add_argument("--cv", action="store_true", help="ajoute la CV du sous-type pour chaque étape (long)")
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--out", default="results/compare")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Tumeurs seules + tissu normal à part (le synthétique en reçoit 40 pour tester ce chemin)
    args.zref, args.tumor_only, args.synthetic_normals = "normal", True, True
    X, labels, _, kg, col_nodes, expected, ref = load_inputs(args, out, with_ref=True)
    X_orig_fit = np.vstack([X, ref["X_excluded"]])  # ce que la version d'origine voyait
    if args.synthetic:
        args.target = "LumA" if args.target == "breast" else args.target
        groups = {st: (drugs, [st]) for st, drugs in expected.items()}
    else:
        groups = DRUG_GROUPS_BRCA

    graph = build_ppr_graph(kg, DEFAULT_PPR_RELATIONS)
    rel = indication_vector(kg, args.rel)
    tgt = target_diseases(kg.names(graph.disease_nodes), args.target)
    print(f"{len(tgt)} maladies cibles ('{args.target}')")

    configs = cumulative_configs(len(ref["X_excluded"]) > 0, ref["X_ref"] is not None)

    def fit_ref(cfg):
        """Référence des z-scores : tissu normal, tumeurs seules (None), ou tout ce que voyait l'original."""
        if cfg["zref"] == "normal":
            return ref["X_ref"]
        return None if cfg["tumor_only"] else X_orig_fit

    def make_model(cfg, X_ref=None):
        return ImprovedPatientToDrugModel(kg, graph, col_nodes, k=args.k, top_n=args.top_n,
                                          degree_correct=args.degree_correct, emb_mode=args.emb_mode, rel=rel,
                                          sig_mode=cfg["sig_mode"], alpha=cfg["alpha"], X_ref=X_ref,
                                          min_disease_genes=cfg["min_disease_genes"],
                                          drug_correct=cfg["drug_correct"])

    res, cvs = [], []
    for name, cfg in configs:
        print(f"\n=== {name}")
        model = make_model(cfg, fit_ref(cfg)).fit(X)
        df, n_ref, n_drugs = evaluate_step(model, X, labels, tgt, groups, args.drug_pool, args.top_n)
        res.append(df.assign(step=name))
        print(df.set_index("condition")[["hit@10", "median_rank", "disease_subtype_spec",
                                         "jaccard_top20_spec"]].round(3).to_string())
        if args.cv:
            # Origine : z-scores appris sur le pli d'entraînement (comme cross_validation.py)
            Xr = ref["X_ref"] if cfg["zref"] == "normal" else None
            cv = cross_validate(X, labels, lambda c=cfg, r=Xr: make_model(c, r), n_splits=args.n_splits)
            cvs.append(cv.assign(step=name))

    res = pd.concat(res, ignore_index=True)
    res.to_csv(out / "compare_versions.csv", index=False)
    steps = [n for n, _ in configs]
    if args.drug_pool == "indicated":
        n_drugs = len(indicated_drugs(kg, kg.nodes_of_type("drug")))
    print(f"\n{n_ref} médicaments de référence. Figures :")
    fig_diseases(res, steps, args.target, out / "compare_1_maladies.png")
    fig_drugs(res, steps, groups, n_drugs, out / "compare_2_medicaments.png")
    if cvs:
        cv = pd.concat(cvs, ignore_index=True)
        cv.to_csv(out / "compare_versions_cv.csv", index=False)
        fig_cv(cv, steps, len(np.unique(labels)), out / "compare_3_cv.png")

    pd.set_option("display.width", 220)
    print("\nRésumé (réel) :")
    cols = ["hit@3", "hit@10", "median_rank", "disease_subtype_spec", "jaccard_top20_spec", "degree_bias_rho"]
    print(res[res.condition == "real"].set_index("step")[cols].round(3).to_string())


if __name__ == "__main__":
    main()
