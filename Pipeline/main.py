"""Point d'entrée.

Test rapide sans les vraies données :
    python main.py --synthetic

Vraies données (transcriptomique seule, première version) :
    python main.py --data-dir "C:/Users/lucas/ML_MCL_Project/Data" --k 100
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import analysis
import plotting
from cross_validation import cross_validate, summarize
from load_data import (PAM50, align_to_kg, build_gene_matrix, ensembl_to_symbol, load_kg, load_omics,
                       make_synthetic)
from model import DEFAULT_PPR_RELATIONS, PatientToDrugModel, build_ppr_graph
from tools import strip_ensembl_version


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--synthetic", action="store_true", help="jeu de données factice pour tester la chaîne")
    p.add_argument("--data-dir", default="Data")
    p.add_argument("--omics", nargs="+", default=["transcriptomics"], choices=["transcriptomics", "proteomics"])
    p.add_argument("--mapping-csv", default=None, help="CSV (colonnes ensembl,symbol) au lieu de mygene")
    p.add_argument("--k", type=int, default=100, help="taille de la signature par patiente")
    p.add_argument("--top-n", type=int, default=10, help="nb de maladies gardées (3, 5, 10...)")
    p.add_argument("--no-degree-correct", action="store_true")
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--skip-cv", action="store_true")
    p.add_argument("--out", default="results")
    return p.parse_args()


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- 1. Chargement ---------------------------------------------------
    if args.synthetic:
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
    keep = pd.notna(labels)
    X, labels = X_df.to_numpy(dtype=np.float32)[keep], labels[keep].astype(str)
    print(f"{len(labels)} patientes | {X.shape[1]} gènes | sous-types : {{k: int(v) for k, v in pd.Series(labels).value_counts().items()}}")

    # ---- 2. Modèle -------------------------------------------------------
    graph = build_ppr_graph(kg, DEFAULT_PPR_RELATIONS)

    def factory():
        return PatientToDrugModel(kg, graph, col_nodes, k=args.k, top_n=args.top_n,
                                  degree_correct=not args.no_degree_correct)

    model = factory().fit(X)
    pred = model.predict(X)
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

    # ---- 4. Export des classements par patiente ---------------------------------
    patients = X_df.index[keep]
    top_d = np.argsort(-pred["disease_scores"], axis=1)[:, :args.top_n]
    top_m = np.argsort(-pred["drug_scores"], axis=1)[:, :args.top_n]
    pd.DataFrame({"patient": patients, "subtype": labels,
                  "top_diseases": ["; ".join(dis_names[r]) for r in top_d],
                  "top_drugs": ["; ".join(drug_names[r]) for r in top_m]}).to_csv(
        out / "patient_rankings.csv", index=False)

    # ---- 5. Validation croisée contre les contrôles nuls -------------------------
    if not args.skip_cv:
        print("\nValidation croisée (réel vs contrôles nuls)...")
        cv = cross_validate(X, labels, factory, n_splits=args.n_splits)
        print(summarize(cv))
        cv.to_csv(out / "cv_results.csv", index=False)
        plotting.plot_cv_results(cv, out / "cv_results.png")

    print(f"\nRésultats écrits dans {out.resolve()}")


if __name__ == "__main__":
    main()
