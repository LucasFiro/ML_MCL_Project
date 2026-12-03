"""Point d'entrée.

Test rapide sans les vraies données :
    python main.py --synthetic

Vraies données (transcriptomique seule, première version) :
    python main.py --data-dir "C:/Users/lucas/ML_MCL_Project/Data" --k 100

Options utiles :
    --degree-correct none|stationary|null_z   correction du biais de degré (défaut : stationary)
    --emb-mode genes|diseases|mix             pseudo-maladie (genes = méthode 2, sans PageRank)
    --rel auto|none                           auto = ligne 'indication' de w_rels trouvée par AUROC
    --target breast                           motif des maladies cibles (sous-objectif 1)
    --min-expr 0.5                            exclut de la signature les gènes peu exprimés (quantile)
    --seed-weight uniform|z                   z : gènes de départ du PageRank pondérés par |z|
    --drug-pool all|indicated                 indicated : classer seulement parmi les médicaments avec une indication

Améliorations (optionnelles ; sans ces options = version d'origine, résultats dans results/improved/) :
    --zref normal                             z-scores par rapport au tissu NORMAL (sinon : à la cohorte)
    --tumor-only                              retire les échantillons de tissu normal des « patientes »
    --sig-mode abs|up|down                    up : seulement les gènes sur-exprimés
    --alpha 0.5                               probabilité de retour du PageRank (0.15 = d'origine)
    --min-disease-genes 5                     ignore les maladies reliées à moins de 5 gènes
    --drug-correct null_z                     score médicament z-scoré contre des maladies au hasard
    --improved                                raccourci : toutes les options ci-dessus (cf. IMPROVED)
    Comparaison graphique avant/après : python compare_versions.py --data-dir ...

Variante ancrée (optionnelle, n'affecte pas la version d'origine) :
    --anchor breast|subtype|subtype_pred      part d'un vrai nœud maladie + écart propre à la patiente
    --lam 0.5                                 poids de l'écart (0 = ancre seule)
    --cv-baseline                             CV de référence : expression brute, signature binaire
    Sorties dans results/anchor_<ancre>_lam<lam>/ (dont personalization_vs_nulls.csv).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import analysis
import plotting
from sklearn.metrics import balanced_accuracy_score

from cross_validation import baseline_cv, cross_validate, predict_subtypes_cv, summarize
from evaluation import DRUG_GROUPS_BRCA, evaluate_personalization, evaluate_vs_nulls
from load_data import (PAM50, align_to_kg, build_gene_matrix, ensembl_to_symbol, load_kg, load_omics,
                       make_synthetic, make_synthetic_with_normals, sample_kind)
from model import DEFAULT_PPR_RELATIONS, DEGREE_MODES, ImprovedPatientToDrugModel, PatientToDrugModel, build_ppr_graph
from relations import find_relation_row
from tools import strip_ensembl_version


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--synthetic", action="store_true", help="jeu de données factice pour tester la chaîne")
    p.add_argument("--data-dir", default="Data")
    p.add_argument("--omics", nargs="+", default=["transcriptomics"], choices=["transcriptomics", "proteomics"])
    p.add_argument("--mapping-csv", default=None, help="CSV (colonnes ensembl,symbol) au lieu de mygene")
    p.add_argument("--k", type=int, default=100, help="taille de la signature par patiente")
    p.add_argument("--top-n", type=int, default=10, help="nb de maladies gardées (3, 5, 10...)")
    p.add_argument("--min-expr", type=float, default=0.0,
                   help="exclut de la signature les gènes dont l'expression moyenne est sous ce quantile")
    p.add_argument("--seed-weight", default="uniform", choices=["uniform", "z"],
                   help="z : chaque gène de départ pèse selon son |z| dans le PageRank")
    p.add_argument("--drug-pool", default="all", choices=["all", "indicated"],
                   help="indicated : classer les médicaments de référence seulement parmi ceux qui ont une indication")
    p.add_argument("--degree-correct", default="stationary", choices=DEGREE_MODES)
    p.add_argument("--emb-mode", default="mix", choices=["genes", "diseases", "mix"])
    p.add_argument("--rel", default="auto", choices=["auto", "none"],
                   help="auto : vecteur 'indication' de w_rels ; none : produit scalaire simple")
    p.add_argument("--target", default="breast", help="motif des maladies cibles (sous-objectif 1)")
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--skip-cv", action="store_true")
    p.add_argument("--out", default="results")
    # --- améliorations (optionnelles ; défauts = version d'origine) ---
    p.add_argument("--zref", default="cohort", choices=["cohort", "normal"],
                   help="référence des z-scores : cohorte (origine) ou tissu normal (si présent dans les données)")
    p.add_argument("--tumor-only", action="store_true", help="exclut les échantillons de tissu normal des patientes")
    p.add_argument("--sig-mode", default="abs", choices=["abs", "up", "down"])
    p.add_argument("--alpha", type=float, default=0.15, help="probabilité de retour du PageRank")
    p.add_argument("--min-disease-genes", type=int, default=0, help="ignore les maladies reliées à moins de n gènes")
    p.add_argument("--drug-correct", default="none", choices=["none", "null_z"])
    p.add_argument("--improved", action="store_true", help="active toutes les améliorations (cf. IMPROVED)")
    # --- variante ancrée (optionnelle ; 'none' = comportement d'origine) ---
    p.add_argument("--anchor", default="none", choices=["none", "breast", "subtype", "subtype_pred"],
                   help="breast : ancre 'breast cancer' ; subtype : ancre du vrai sous-type PAM50 ; "
                        "subtype_pred : ancre du sous-type prédit hors pli à partir de l'expression")
    p.add_argument("--lam", type=float, default=0.5, help="poids de l'écart propre à la patiente")
    p.add_argument("--anchor-node", default=None, help="nom du nœud d'ancrage (défaut : 'breast cancer')")
    p.add_argument("--cv-baseline", action="store_true",
                   help="ajoute à la CV les références expression brute et signature binaire")
    args = p.parse_args()
    if args.improved:
        for k, v in IMPROVED.items():
            setattr(args, k, v)
    return args


# Réglages « améliorés » (cf. compare_versions.py pour l'effet de chacun, pas à pas)
IMPROVED = {"zref": "normal", "tumor_only": True, "sig_mode": "up", "alpha": 0.5,
            "min_disease_genes": 5, "drug_correct": "null_z"}
ORIGINAL = {"zref": "cohort", "tumor_only": False, "sig_mode": "abs", "alpha": 0.15,
            "min_disease_genes": 0, "drug_correct": "none"}


def is_original(args) -> bool:
    return all(getattr(args, k, v) == v for k, v in ORIGINAL.items())


SYN_SUBTYPES = ["LumA", "LumB", "Basal", "Her2", "Normal"]  # ordre de make_synthetic


def anchor_setup(args, X, labels, expected):
    """Variante ancrée -> (kwargs du modèle, sous-type de chaque patiente ou None, groupes de médicaments)."""
    if args.anchor == "none":
        return {}, None, None
    kw = {"anchor": "breast" if args.anchor == "breast" else "subtype", "lam": args.lam}
    if args.synthetic:  # pas de 'breast cancer' : ancre = une maladie de fond, un nœud par sous-type
        kw["anchor_node"] = args.anchor_node or "disease_bg_20"
        kw["subtype_nodes"] = {st: f"disease_{st}_{4 * m}" for m, st in enumerate(SYN_SUBTYPES)}
        groups = {st: (drugs, [st]) for st, drugs in expected.items()}
    else:
        if args.anchor_node:
            kw["anchor_node"] = args.anchor_node
        groups = DRUG_GROUPS_BRCA
    subtypes = None
    if args.anchor == "subtype":
        subtypes = labels
    elif args.anchor == "subtype_pred":
        subtypes = predict_subtypes_cv(X, labels, args.n_splits)
        print(f"Sous-type prédit hors pli : accuracy équilibrée = {balanced_accuracy_score(labels, subtypes):.3f}")
    return kw, subtypes, groups


def load_inputs(args, out: Path, with_ref: bool = False):
    """Charge le KG et les omiques. Retourne X, labels, patients, kg, col_nodes, expected.

    with_ref=True ajoute un 7e élément, un dict :
        X_ref       référence des z-scores (tissu normal si args.zref == 'normal' et qu'il y en a
                    assez, sinon None = la cohorte elle-même)
        X_excluded  échantillons étiquetés retirés par --tumor-only (ceux que la version d'origine
                    gardait comme patientes) : sert à reproduire l'origine dans compare_versions.py
    """
    zref = getattr(args, "zref", "cohort")
    tumor_only = getattr(args, "tumor_only", False) or zref == "normal"
    if args.synthetic:
        if zref == "normal" or tumor_only or getattr(args, "synthetic_normals", False):
            X_df, meta, kg, expected = make_synthetic_with_normals()
        else:
            X_df, meta, kg, expected = make_synthetic()
    else:
        data = Path(args.data_dir)
        kg = load_kg(data / "TxGNN")
        omics = load_omics(data / "TCGA_BRCA", args.omics)
        mapping = None
        if "transcriptomics" in omics:
            ens = strip_ensembl_version(omics["transcriptomics"]["expr"].columns)
            mapping = ensembl_to_symbol(ens, cache=out / "ensembl2symbol.csv", mapping_csv=args.mapping_csv)
        X_df, meta = build_gene_matrix(omics, mapping)
        expected = analysis.EXPECTED_DRUGS_BRCA

    X_df, col_nodes = align_to_kg(X_df, kg)
    labels = meta.loc[X_df.index, PAM50].to_numpy()
    kinds = sample_kind(X_df.index, meta)
    normal = kinds == "normal"
    keep = pd.notna(labels)
    print(f"Types d'échantillons : {pd.Series(kinds).value_counts().to_dict()}")
    if (normal & keep).any() and not tumor_only:
        print(f"⚠️ {int((normal & keep).sum())} échantillons de TISSU NORMAL sont traités comme des patientes "
              f"(avec le PAM50 de la tumeur). Utiliser --tumor-only ou --zref normal.")
    excluded = keep & normal if tumor_only else np.zeros(len(keep), dtype=bool)
    if tumor_only:
        keep &= ~normal
    X_ref = None
    if zref == "normal":
        if normal.sum() >= 10:
            X_ref = X_df.to_numpy(dtype=np.float32)[normal]
            print(f"Référence des z-scores : {len(X_ref)} échantillons de tissu normal")
        else:
            print(f"⚠️ --zref normal : seulement {int(normal.sum())} échantillons normaux -> référence = cohorte")
    X, labels = X_df.to_numpy(dtype=np.float32)[keep], labels[keep].astype(str)
    counts = {k: int(v) for k, v in pd.Series(labels).value_counts().items()}
    print(f"{len(labels)} patientes | {X.shape[1]} gènes | sous-types : {counts}")

    out = (X, labels, X_df.index[keep], kg, col_nodes, expected)
    if not with_ref:
        return out
    return out + ({"X_ref": X_ref, "X_excluded": X_df.to_numpy(dtype=np.float32)[excluded]},)


def indication_vector(kg, mode: str = "auto"):
    """Vecteur w_rel de la relation 'indication' (ou None = produit scalaire)."""
    if mode == "none" or kg.w_rels is None:
        return None
    try:
        table = find_relation_row(kg, "indication")
    except ValueError as e:
        print(f"⚠️ {e} -> produit scalaire simple")
        return None
    print(table.head(4).to_string(index=False))
    best = table[table["row"] != "dot product (no w_rel)"].iloc[0]
    print(f"-> ligne {best['row']} de w_rels utilisée (AUROC {best['auroc']:.3f})")
    return kg.w_rels[int(best["row"])]


def main():
    args = parse_args()
    if args.out == "results":  # ne pas écraser les résultats de la version d'origine
        parts = ([] if is_original(args) else ["improved"]) + \
                ([f"anchor_{args.anchor}_lam{args.lam:g}"] if args.anchor != "none" else [])
        args.out = "/".join(["results"] + parts)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- 1. Chargement ---------------------------------------------------
    X, labels, patients, kg, col_nodes, expected, ref = load_inputs(args, out, with_ref=True)
    X_ref = ref["X_ref"]
    if args.synthetic and args.target == "breast":
        args.target = "LumA"  # le jeu synthétique n'a pas de maladie "breast"

    # ---- 2. Modèle -------------------------------------------------------
    graph = build_ppr_graph(kg, DEFAULT_PPR_RELATIONS)
    rel = indication_vector(kg, args.rel)

    anchor_kw, subtypes, groups = anchor_setup(args, X, labels, expected)

    def factory(**extra):
        common = dict(k=args.k, top_n=args.top_n, degree_correct=args.degree_correct, emb_mode=args.emb_mode,
                      rel=rel, min_expr=args.min_expr, seed_weight=args.seed_weight, **extra)
        if is_original(args):  # exactement la classe d'origine
            return PatientToDrugModel(kg, graph, col_nodes, **common)
        return ImprovedPatientToDrugModel(kg, graph, col_nodes, sig_mode=args.sig_mode, alpha=args.alpha,
                                          X_ref=X_ref, min_disease_genes=args.min_disease_genes,
                                          drug_correct=args.drug_correct, **common)

    model = factory(**anchor_kw).fit(X)
    pred = model.predict(X, subtypes=subtypes)
    print("Prédictions : maladies", pred["disease_scores"].shape, "| médicaments", pred["drug_scores"].shape)

    # ---- 3. Analyse ------------------------------------------------------
    dis_names = kg.names(graph.disease_nodes)
    drug_names = kg.names(pred["drug_nodes"])

    mat, spec = analysis.subtype_similarity(pred["disease_scores"], labels, args.top_n)
    obs, null, pval = analysis.permutation_null(pred["disease_scores"], labels, args.top_n)
    print(f"\nSpécificité par sous-type : {spec:.3f} (p de permutation = {pval:.3f})")
    plotting.plot_subtype_similarity(mat, out / "subtype_similarity.png")
    plotting.plot_permutation_null(obs, null, pval, out / "permutation_null.png")

    freq = analysis.disease_frequency(pred["disease_scores"], dis_names,
                                      graph.degree[graph.disease_local], args.top_n)
    rho = analysis.degree_bias(freq)
    print(f"Biais de degré (Spearman fréquence/degré) : {rho:.2f}")
    print(freq.head(8).to_string(index=False))
    plotting.plot_degree_bias(freq, rho, out / "degree_bias.png")

    ranks = analysis.expected_drug_ranks(pred["drug_scores"], drug_names, labels, expected)
    print("\nRang des médicaments attendus (1 = meilleur) :")
    print(ranks.to_string())

    # ---- 4. Sous-objectifs 1 et 2 : réel vs contrôles nuls ----------------------
    print("\nÉvaluation (réel vs contrôles nuls) :")
    ev = evaluate_vs_nulls(model, X, args.target, subtypes=subtypes, drug_pool=args.drug_pool)
    print(ev.to_string())
    ev.to_csv(out / "evaluation_vs_nulls.csv")

    # ---- 4 bis. Variante ancrée : personnalisation, réel vs contrôles nuls -------
    if args.anchor != "none":
        print(f"\nPersonnalisation (ancre '{args.anchor}', lam = {args.lam:g}) : réel vs contrôles nuls")
        print("  <groupe>_shift > 0 : le groupe est mieux classé chez les patientes visées")
        pers = evaluate_personalization(model, X, labels, subtypes, groups, args.target)
        print(pers.to_string())
        pers.to_csv(out / "personalization_vs_nulls.csv")

    # ---- 5. Export des classements par patiente ---------------------------------
    top_d = np.argsort(-pred["disease_scores"], axis=1)[:, :args.top_n]
    top_m = np.argsort(-pred["drug_scores"], axis=1)[:, :args.top_n]
    pd.DataFrame({"patient": patients, "subtype": labels,
                  "top_diseases": ["; ".join(dis_names[r]) for r in top_d],
                  "top_drugs": ["; ".join(drug_names[r]) for r in top_m]}).to_csv(
        out / "patient_rankings.csv", index=False)

    # ---- 6. Validation croisée contre les contrôles nuls -------------------------
    if not args.skip_cv:
        print("\nValidation croisée (réel vs contrôles nuls)...")
        # La CV n'utilise que les scores de maladies : l'ancre n'y joue aucun rôle -> modèle d'origine.
        cv = cross_validate(X, labels, factory, n_splits=args.n_splits)  # X_ref passe par factory
        if args.cv_baseline:
            cv = pd.concat([cv, baseline_cv(X, labels, args.k, args.n_splits)], ignore_index=True)
        print(summarize(cv))
        cv.to_csv(out / "cv_results.csv", index=False)
        plotting.plot_cv_results(cv, out / "cv_results.png")

    print(f"\nRésultats écrits dans {out.resolve()}")


if __name__ == "__main__":
    main()