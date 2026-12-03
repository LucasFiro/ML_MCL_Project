"""
Single entry point of the project: one sub-command per experiment.

    python main.py <command> [options]          (python main.py <command> -h for help)

Commands
    run                   full pipeline on one configuration (default command)
    specificity           MAIN QUESTION: is the prediction specific to the patient?
    compare               before / after comparison, one improvement at a time
    signature-size        signature size (k = 10 ... 5000) vs raw expression
    signature-validation  does the signature contain breast cancer genes?
    experiments           grid over k / degree correction / top_n / pseudo-disease
    anchor-grid           anchored variant (anchor + lam * patient's own deviation)
    decoder               diagnostic of the TxGNN decoder on real disease nodes
    summary               summary figures from the CSV files already produced

Run from ML_MCL_Project/Pipeline. By default the data are read in ../Data, the tables are
written in ../results/<experiment>/ and the figures in ../figures/<experiment>/.

Examples
    python main.py --synthetic                  # quick test (= run)
    python main.py run --cv-baseline            # original pipeline on the real data
    python main.py specificity                  # main question
    python main.py compare --cv                 # before / after

Code organisation
    load_data.py   reading of the files (TxGNN graph, omics, synthetic dataset)
    clean_data.py  ids -> genes, patients x genes matrix, tumour / normal (load_inputs)
    model.py       signature -> PageRank -> pseudo-disease -> decoder (+ improved version)
    analysis.py    metrics, null controls, evaluation, cross-validation, experiments
    plotting.py    all the figures
    tools.py       small computation helpers
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import analysis as an
import plotting as pl
from clean_data import load_inputs
from load_data import DRUG, load_kg
from model import (DEFAULT_PPR_RELATIONS, DEGREE_MODES, ImprovedPatientToDrugModel, PatientToDrugModel,
                   build_ppr_graph, indication_vector)


#############################
#------------ Shared options --------------------#
#############################
def add_data_args(p, out="../results"):
    """
    Add the data options shared by the commands.
    ---
    Input:
    - p (type:argparse.ArgumentParser): Parser of the command
    - out (type:str): Default output folder
    ---
    Output:
    - None
    """
    p.add_argument("--synthetic", action="store_true", help="fake dataset to test the whole chain")
    p.add_argument("--data-dir", default="../Data")
    p.add_argument("--omics", nargs="+", default=["transcriptomics"], choices=["transcriptomics", "proteomics"])
    p.add_argument("--mapping-csv", default=None, help="CSV (columns ensembl,symbol) instead of mygene")
    p.add_argument("--out", default=out)
    p.add_argument("--fig-dir", default="../figures",
                   help="folder of the figures (one sub-folder per experiment, named after --out)")


def fig_path(args, name):
    """
    Path of a figure: <fig-dir>/<last folder of --out>/<name> (folder created if needed).
    ---
    Input:
    - args (type:argparse.Namespace): Command line options (fig_dir, out)
    - name (type:str): File name of the figure
    ---
    Output:
    - path(type:pathlib.Path): Where to save the figure
    """
    folder = Path(args.fig_dir) / Path(args.out).name
    folder.mkdir(parents=True, exist_ok=True)
    return folder / name


def cache_dir(args):
    """
    Folder of the files shared by every experiment (Ensembl -> symbol cache): parent of --out.
    ---
    Input:
    - args (type:argparse.Namespace): Command line options (out)
    ---
    Output:
    - folder(type:pathlib.Path): Shared folder, created if needed
    """
    folder = Path(args.out).parent
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def add_model_args(p, k=True):
    """
    Add the model options shared by the commands.
    ---
    Input:
    - p (type:argparse.ArgumentParser): Parser of the command
    - k (type:bool): Also add --k
    ---
    Output:
    - None
    """
    if k:
        p.add_argument("--k", type=int, default=100, help="signature size per patient")
    p.add_argument("--top-n", type=int, default=10, help="number of diseases kept (3, 5, 10...)")
    p.add_argument("--degree-correct", default="stationary", choices=DEGREE_MODES)
    p.add_argument("--rel", default="auto", choices=["auto", "none"],
                   help="auto: 'indication' vector of w_rels ; none: plain dot product")
    p.add_argument("--target", default="breast", help="pattern of the target diseases (sub-goal 1)")


def setup(args):
    """
    Output folder, data, diffusion graph and 'indication' vector.
    ---
    Input:
    - args (type:argparse.Namespace): Command line options
    ---
    Output:
    - out(type:pathlib.Path): Output folder
    - X(type:numpy.ndarray): Expression matrix (patients x genes)
    - labels(type:numpy.ndarray): Subtype of every patient
    - patients(type:pandas.Index): Patient identifiers
    - kg(type:KnowledgeGraph): Knowledge graph
    - col_nodes(type:numpy.ndarray): Global node index of every gene column
    - expected(type:dict): Subtype -> expected drugs
    - graph(type:PPRGraph): Diffusion graph
    - rel(type:numpy.ndarray or None): 'indication' relation vector
    """
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    X, labels, patients, kg, col_nodes, expected = load_inputs(args, cache_dir(args))
    graph = build_ppr_graph(kg, DEFAULT_PPR_RELATIONS)
    rel = indication_vector(kg, args.rel) if hasattr(args, "rel") else None
    return out, X, labels, patients, kg, col_nodes, expected, graph, rel


#############################
#------------ run: full pipeline --------------------#
#############################
def cmd_run(args):
    """
    Full pipeline on one configuration: analyses, evaluation vs null controls, cross-validation.
    ---
    Input:
    - args (type:argparse.Namespace): Options of the 'run' command
    ---
    Output:
    - None
    """
    if args.improved:
        for key, v in an.IMPROVED.items():
            setattr(args, key, v)
    if args.out is None:  # do not overwrite the results of the original version
        name = "run" if an.is_original(args) else "improved"
        if args.anchor != "none":
            name += f"_anchor_{args.anchor}_lam{args.lam:g}"
        args.out = f"../results/{name}"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    #############################
    #------------ 1. Loading --------------------#
    #############################
    X, labels, patients, kg, col_nodes, expected, ref = load_inputs(args, cache_dir(args), with_ref=True)
    X_ref = ref["X_ref"]
    if args.synthetic and args.target == "breast":
        args.target = "LumA"  # the synthetic dataset has no "breast" disease

    #############################
    #------------ 2. Model --------------------#
    #############################
    graph = build_ppr_graph(kg, DEFAULT_PPR_RELATIONS)
    rel = indication_vector(kg, args.rel)
    anchor_kw, subtypes, groups = an.anchor_setup(args, X, labels, expected)

    def factory(**extra):
        """
        New unfitted model with the chosen options (original class if no improvement is used).
        ---
        Input:
        - **extra (type:dict): Extra model arguments (anchored variant)
        ---
        Output:
        - model(type:PatientToDrugModel): Unfitted model
        """
        common = dict(k=args.k, top_n=args.top_n, degree_correct=args.degree_correct, emb_mode=args.emb_mode,
                      rel=rel, min_expr=args.min_expr, seed_weight=args.seed_weight, **extra)
        if an.is_original(args):  # exactly the original class
            return PatientToDrugModel(kg, graph, col_nodes, **common)
        return ImprovedPatientToDrugModel(kg, graph, col_nodes, sig_mode=args.sig_mode, alpha=args.alpha,
                                          X_ref=X_ref, min_disease_genes=args.min_disease_genes,
                                          drug_correct=args.drug_correct, **common)

    model = factory(**anchor_kw).fit(X)
    pred = model.predict(X, subtypes=subtypes)
    print("Prédictions : maladies", pred["disease_scores"].shape, "| médicaments", pred["drug_scores"].shape)

    #############################
    #------------ 3. Analysis --------------------#
    #############################
    dis_names = kg.names(graph.disease_nodes)
    drug_names = kg.names(pred["drug_nodes"])

    mat, spec = an.subtype_similarity(pred["disease_scores"], labels, args.top_n)
    obs, null, pval = an.permutation_null(pred["disease_scores"], labels, args.top_n)
    print(f"\nSpécificité par sous-type : {spec:.3f} (p de permutation = {pval:.3f})")
    pl.plot_subtype_similarity(mat, fig_path(args, "subtype_similarity.png"))
    pl.plot_permutation_null(obs, null, pval, fig_path(args, "permutation_null.png"))

    freq = an.disease_frequency(pred["disease_scores"], dis_names, graph.degree[graph.disease_local], args.top_n)
    rho = an.degree_bias(freq)
    print(f"Biais de degré (Spearman fréquence/degré) : {rho:.2f}")
    print(freq.head(8).to_string(index=False))
    pl.plot_degree_bias(freq, rho, fig_path(args, "degree_bias.png"))

    ranks = an.expected_drug_ranks(pred["drug_scores"], drug_names, labels, expected)
    print("\nRang des médicaments attendus (1 = meilleur) :")
    print(ranks.to_string())

    #############################
    #------------ 4. Sub-goals 1 and 2: real vs null controls --------------------#
    #############################
    print("\nÉvaluation (réel vs contrôles nuls) :")
    ev = an.evaluate_vs_nulls(model, X, args.target, subtypes=subtypes, drug_pool=args.drug_pool)
    print(ev.to_string())
    ev.to_csv(out / "evaluation_vs_nulls.csv")

    #############################
    #------------ 4 bis. Anchored variant: personalisation, real vs null controls --------------------#
    #############################
    if args.anchor != "none":
        print(f"\nPersonnalisation (ancre '{args.anchor}', lam = {args.lam:g}) : réel vs contrôles nuls")
        print("  <groupe>_shift > 0 : le groupe est mieux classé chez les patientes visées")
        pers = an.evaluate_personalization(model, X, labels, subtypes, groups, args.target)
        print(pers.to_string())
        pers.to_csv(out / "personalization_vs_nulls.csv")

    #############################
    #------------ 5. Rankings per patient --------------------#
    #############################
    top_d = np.argsort(-pred["disease_scores"], axis=1)[:, :args.top_n]
    top_m = np.argsort(-pred["drug_scores"], axis=1)[:, :args.top_n]
    pd.DataFrame({"patient": patients, "subtype": labels,
                  "top_diseases": ["; ".join(dis_names[r]) for r in top_d],
                  "top_drugs": ["; ".join(drug_names[r]) for r in top_m]}).to_csv(
        out / "patient_rankings.csv", index=False)

    #############################
    #------------ 6. Cross-validation vs null controls (disease scores only: no anchor) --------------------#
    #############################
    if not args.skip_cv:
        print("\nValidation croisée (réel vs contrôles nuls)...")
        cv = an.cross_validate(X, labels, factory, n_splits=args.n_splits)  # X_ref is passed through factory
        if args.cv_baseline:
            cv = pd.concat([cv, an.baseline_cv(X, labels, args.k, args.n_splits)], ignore_index=True)
        print(an.summarize_cv(cv))
        cv.to_csv(out / "cv_results.csv", index=False)
        pl.plot_cv_results(cv, fig_path(args, "cv_results.png"))

    print(f"\nRésultats écrits dans {out.resolve()}")


#############################
#------------ specificity: main question --------------------#
#############################
def cmd_specificity(args):
    """
    Main question: is the prediction specific to the patient? AUROC per target vs 3 controls.
    ---
    Input:
    - args (type:argparse.Namespace): Options of the 'specificity' command
    ---
    Output:
    - None
    """
    out, X, labels, _, kg, col_nodes, expected, graph, rel = setup(args)
    dis_names = kg.names(graph.disease_nodes)
    drug_names = kg.names(kg.nodes_of_type(DRUG))
    print("Cibles :")
    dis_t = an.disease_targets(dis_names, args.synthetic, sorted(set(labels)))
    drg_t = an.drug_targets(drug_names, args.synthetic, expected)
    breast = an.target_diseases(dis_names, "LumA" if args.synthetic else "breast")

    res = []
    for cfg in args.configs:
        print(f"\n=== {cfg}")
        model = ImprovedPatientToDrugModel(kg, graph, col_nodes, k=args.k, top_n=args.top_n,
                                           degree_correct=args.degree_correct, emb_mode=args.emb_mode, rel=rel,
                                           **an.SPECIFICITY_CONFIGS[cfg]).fit(X)
        res.append(an.specificity_metrics(model, X, labels, dis_t, drg_t, breast).assign(config=cfg))
    res = pd.concat(res, ignore_index=True)
    res.to_csv(out / "patient_specificity.csv", index=False)

    v = an.specificity_verdicts(res)
    v.to_csv(out / "patient_specificity_verdict.csv", index=False)
    pd.set_option("display.width", 250)
    print("\nVERDICT : la prédiction est-elle propre à la patiente ?")
    print(v.to_string(index=False))
    pl.plot_specificity(res, fig_path(args, "patient_specificity.png"))


#############################
#------------ compare: before / after --------------------#
#############################
def cmd_compare(args):
    """
    Before / after comparison, one improvement at a time.
    ---
    Input:
    - args (type:argparse.Namespace): Options of the 'compare' command
    ---
    Output:
    - None
    """
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # Tumours only + normal tissue apart (the synthetic dataset gets 40 to test this path)
    args.zref, args.tumor_only, args.synthetic_normals = "normal", True, True
    X, labels, _, kg, col_nodes, expected, ref = load_inputs(args, cache_dir(args), with_ref=True)
    X_orig_fit = np.vstack([X, ref["X_excluded"]])  # what the original version saw
    if args.synthetic:
        args.target = "LumA" if args.target == "breast" else args.target
        groups = {st: (drugs, [st]) for st, drugs in expected.items()}
    else:
        groups = an.DRUG_GROUPS_BRCA

    graph = build_ppr_graph(kg, DEFAULT_PPR_RELATIONS)
    rel = indication_vector(kg, args.rel)
    tgt = an.target_diseases(kg.names(graph.disease_nodes), args.target)
    print(f"{len(tgt)} maladies cibles ('{args.target}')")
    configs = an.cumulative_configs(len(ref["X_excluded"]) > 0, ref["X_ref"] is not None)

    def fit_ref(cfg):
        """
        Z-score reference of a step: normal tissue, tumours only (None) or what the original used.
        ---
        Input:
        - cfg (type:dict): Settings of the step
        ---
        Output:
        - X_ref(type:numpy.ndarray or None): Reference matrix
        """
        if cfg["zref"] == "normal":
            return ref["X_ref"]
        return None if cfg["tumor_only"] else X_orig_fit

    def make_model(cfg, X_ref=None):
        """
        New unfitted model with the settings of a step.
        ---
        Input:
        - cfg (type:dict): Settings of the step
        - X_ref (type:numpy.ndarray or None): Fixed z-score reference
        ---
        Output:
        - model(type:ImprovedPatientToDrugModel): Unfitted model
        """
        return ImprovedPatientToDrugModel(kg, graph, col_nodes, k=args.k, top_n=args.top_n,
                                          degree_correct=args.degree_correct, emb_mode=args.emb_mode, rel=rel,
                                          sig_mode=cfg["sig_mode"], alpha=cfg["alpha"], X_ref=X_ref,
                                          min_disease_genes=cfg["min_disease_genes"],
                                          drug_correct=cfg["drug_correct"])

    res, cvs = [], []
    for name, cfg in configs:
        print(f"\n=== {name}")
        model = make_model(cfg, fit_ref(cfg)).fit(X)
        df, n_ref, n_drugs = an.compare_step(model, X, labels, tgt, groups, args.drug_pool, args.top_n)
        res.append(df.assign(step=name))
        print(df.set_index("condition")[["hit@10", "median_rank", "disease_subtype_spec",
                                         "jaccard_top20_spec"]].round(3).to_string())
        if args.cv:
            Xr = ref["X_ref"] if cfg["zref"] == "normal" else None
            cv = an.cross_validate(X, labels, lambda c=cfg, r=Xr: make_model(c, r), n_splits=args.n_splits)
            cvs.append(cv.assign(step=name))

    res = pd.concat(res, ignore_index=True)
    res.to_csv(out / "compare_versions.csv", index=False)
    steps = [n for n, _ in configs]
    if args.drug_pool == "indicated":
        n_drugs = len(an.indicated_drugs(kg, kg.nodes_of_type(DRUG)))
    print(f"\n{n_ref} médicaments de référence. Figures :")
    pl.fig_diseases(res, steps, args.target, fig_path(args, "compare_1_maladies.png"))
    pl.fig_drugs(res, steps, groups, n_drugs, fig_path(args, "compare_2_medicaments.png"))
    if cvs:
        cv = pd.concat(cvs, ignore_index=True)
        cv.to_csv(out / "compare_versions_cv.csv", index=False)
        pl.fig_cv(cv, steps, len(np.unique(labels)), fig_path(args, "compare_3_cv.png"))

    pd.set_option("display.width", 220)
    print("\nRésumé (réel) :")
    cols = ["hit@3", "hit@10", "median_rank", "disease_subtype_spec", "jaccard_top20_spec", "degree_bias_rho"]
    print(res[res.condition == "real"].set_index("step")[cols].round(3).to_string())


#############################
#------------ signature-size / signature-validation --------------------#
#############################
def cmd_signature_size(args):
    """
    How much information does the signature keep depending on its size?
    ---
    Input:
    - args (type:argparse.Namespace): Options of the 'signature-size' command
    ---
    Output:
    - None
    """
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"_minexpr{args.min_expr:g}" if args.min_expr > 0 else ""  # do not overwrite the outputs without filter
    X, labels, _, kg, col_nodes, _ = load_inputs(args, cache_dir(args))
    ks = [k for k in args.ks if k < X.shape[1]]
    graph_ks, graph = (), None
    if args.graph:
        graph = build_ppr_graph(kg, DEFAULT_PPR_RELATIONS)
        graph_ks = [k for k in args.graph_ks if k < X.shape[1]]

    res = an.signature_size_cv(X, labels, ks, args.n_splits, graph_ks=graph_ks, kg=kg, graph=graph,
                               col_nodes=col_nodes, min_expr=args.min_expr)
    res.to_csv(out / f"signature_size{tag}.csv", index=False)
    pl.plot_signature_size(res, len(np.unique(labels)), fig_path(args, f"signature_size{tag}.png"))

    pd.set_option("display.width", 200)
    print("\nBalanced accuracy moyenne (CV) selon k :")
    print(res.pivot_table(index="k", columns="condition", values="balanced_accuracy").round(3).to_string())
    print("\nC choisi (médiane sur les plis) :")
    print(res.pivot_table(index="k", columns="condition", values="C", aggfunc="median").to_string())
    print(f"\nFigure : {fig_path(args, f'signature_size{tag}.png').resolve()}")


def cmd_signature_validation(args):
    """
    Does the signature contain breast cancer genes?
    ---
    Input:
    - args (type:argparse.Namespace): Options of the 'signature-validation' command
    ---
    Output:
    - None
    """
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"_minexpr{args.min_expr:g}" if args.min_expr > 0 else ""
    X, labels, _, kg, col_nodes, _ = load_inputs(args, cache_dir(args))
    literature = an.LITERATURE_GENES
    if args.synthetic:  # no real gene names nor 'breast' disease in the fake dataset
        args.target, literature = "LumA", None
    graph = build_ppr_graph(kg, DEFAULT_PPR_RELATIONS)
    r = an.signature_validation(X, kg, graph, col_nodes, args.k, args.min_expr, args.target, literature)

    r["frac"].to_csv(out / f"signature_validation{tag}.csv", index=False)
    print(f"\n% moyen de la signature (k = {args.k}) dans chaque liste :")
    print(r["summary"].to_string())
    print(f"\nRang médian de la 1re maladie '{args.target}' : {r['rank_df']['best_rank'].median():.0f} "
          f"sur {r['n_diseases']}")
    for s, v in r["rho"].items():
        print(f"Spearman (% liste '{s}' vs rang) : {v:.2f}   (négatif = plus de gènes -> mieux classé)")
    r["tops"].to_csv(out / f"signature_top_genes{tag}.csv", index=False)
    print("\nGènes les plus fréquents dans les signatures :")
    print(r["tops"].head(15).to_string(index=False))
    pl.plot_signature_validation(r["frac"], r["rank_df"], r["rho"], fig_path(args, f"signature_validation{tag}.png"))
    print(f"\nFigure : {fig_path(args, f'signature_validation{tag}.png').resolve()}")


#############################
#------------ experiments / anchor-grid / decoder / summary --------------------#
#############################
def cmd_experiments(args):
    """
    Grid over k, degree correction, top_n and pseudo-disease mode.
    ---
    Input:
    - args (type:argparse.Namespace): Options of the 'experiments' command
    ---
    Output:
    - None
    """
    out, X, labels, _, kg, col_nodes, _, graph, rel = setup(args)
    if args.synthetic and args.target == "breast":
        args.target = "LumA"
    res = an.run_grid(kg, graph, X, col_nodes, args.target, ks=tuple(args.ks), rel=rel)
    res.to_csv(out / "experiments.csv", index=False)
    sub1, sub2 = an.grid_summaries(res)
    pd.set_option("display.width", 200)
    print("\nSous-objectif 1 : hit@10 (part des patientes avec une maladie cible dans le top 10)")
    print(sub1.to_string())
    print("\nSous-objectif 2 : rang médian des médicaments de référence (plus bas = mieux)")
    print(sub2.to_string())
    print(f"\nTableau complet : {(out / 'experiments.csv').resolve()}")


def cmd_anchor_grid(args):
    """
    Grid of the anchored variant (anchor x lam x pseudo-disease).
    ---
    Input:
    - args (type:argparse.Namespace): Options of the 'anchor-grid' command
    ---
    Output:
    - None
    """
    out, X, labels, _, kg, col_nodes, expected, graph, rel = setup(args)
    if args.synthetic and args.target == "breast":
        args.target = "LumA"
    res, group_names = an.anchor_grid(args, X, labels, kg, graph, col_nodes, expected, rel)
    res.to_csv(out / "anchor_experiments.csv", index=False)
    an.anchor_summaries(res, group_names)
    print(f"\nTableau complet : {(out / 'anchor_experiments.csv').resolve()}")


def cmd_decoder(args):
    """
    Diagnostic of the TxGNN decoder on real disease nodes (real data only).
    ---
    Input:
    - args (type:argparse.Namespace): Options of the 'decoder' command
    ---
    Output:
    - None
    """
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    kg = load_kg(Path(args.data_dir) / "TxGNN")
    graph = build_ppr_graph(kg, DEFAULT_PPR_RELATIONS)
    rel = indication_vector(kg, "auto")
    res = an.decoder_diagnostic(kg, graph, rel, args.target, args.n_random)
    res.to_csv(out / "decoder_diagnostic.csv", index=False)
    print(res.to_string(index=False))


def cmd_summary(args):
    """
    Summary figures built from the CSV files already produced (no recomputation).
    ---
    Input:
    - args (type:argparse.Namespace): Options of the 'summary' command
    ---
    Output:
    - None
    """
    res, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def find(sub, name):
        """
        CSV of an experiment: <results>/<sub>/<name>, or <results>/<name> (old flat layout).
        ---
        Input:
        - sub (type:str): Sub-folder of the experiment
        - name (type:str): File name
        ---
        Output:
        - path(type:pathlib.Path): Existing path (raises an error if none exists)
        """
        for path in (res / sub / name, res / name):
            if path.exists():
                return path
        raise FileNotFoundError(f"{res / sub / name} introuvable : lancer d'abord la commande correspondante")

    print("Figures :")
    grid = pd.read_csv(find("anchor_grid", "anchor_experiments.csv"))
    pl.fig_part1_hit(pd.read_csv(find("run", "evaluation_vs_nulls.csv"), index_col=0), out / "summary_1_part1_hit.png")
    cv_file = res / "cv_results_with_baselines.csv"
    cv = pd.read_csv(cv_file if cv_file.exists() else find("run", "cv_results.csv"))
    if {"raw_expression", "signature_binary"} <= set(cv["condition"]):
        pl.fig_information(cv, out / "summary_2_information.png")
    else:
        print("  (summary_2 ignorée : lancer 'python main.py run --cv-baseline' pour avoir les références)")
    try:
        pl.fig_decoder(pd.read_csv(find("decoder", "decoder_diagnostic.csv")), grid, out / "summary_3_decoder.png")
    except FileNotFoundError:
        print("  (decoder_diagnostic.csv absent : lancer python main.py decoder)")
    pl.fig_target_ranks(grid, out / "summary_4_target_ranks.png")
    pl.fig_personalization_gain(grid, out / "summary_5_personalization_gain.png")
    pl.fig_lambda_tradeoff(grid, out / "summary_6_lambda.png")


#############################
#------------ Command line --------------------#
#############################
def build_parser():
    """
    Command line parser with one sub-command per experiment.
    ---
    Input:
    - None
    ---
    Output:
    - parser(type:argparse.ArgumentParser): The parser
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command")

    p = sub.add_parser("run", help="full pipeline (default command)")
    add_data_args(p, out=None)
    add_model_args(p)
    p.add_argument("--min-expr", type=float, default=0.0,
                   help="exclude from the signature the genes whose mean expression is under this quantile")
    p.add_argument("--seed-weight", default="uniform", choices=["uniform", "z"],
                   help="z: every start gene weighs its |z| in the PageRank")
    p.add_argument("--drug-pool", default="all", choices=["all", "indicated"],
                   help="indicated: rank only among drugs with an indication")
    p.add_argument("--emb-mode", default="mix", choices=["genes", "diseases", "mix"])
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--skip-cv", action="store_true")
    g = p.add_argument_group("improvements (defaults = original version ; outputs in results/improved/)")
    g.add_argument("--zref", default="cohort", choices=["cohort", "normal"],
                   help="z-score reference: cohort (original) or normal tissue (if present)")
    g.add_argument("--tumor-only", action="store_true", help="exclude normal tissue from the patients")
    g.add_argument("--sig-mode", default="abs", choices=["abs", "up", "down"])
    g.add_argument("--alpha", type=float, default=0.15, help="PageRank restart probability")
    g.add_argument("--min-disease-genes", type=int, default=0, help="ignore the diseases linked to < n genes")
    g.add_argument("--drug-correct", default="none", choices=["none", "null_z"])
    g.add_argument("--improved", action="store_true", help="turn on every improvement (see analysis.IMPROVED)")
    g = p.add_argument_group("anchored variant (default 'none' = original version)")
    g.add_argument("--anchor", default="none", choices=["none", "breast", "subtype", "subtype_pred"])
    g.add_argument("--lam", type=float, default=0.5, help="weight of the patient's own deviation")
    g.add_argument("--anchor-node", default=None, help="name of the anchor node (default: 'breast cancer')")
    g.add_argument("--cv-baseline", action="store_true", help="add raw expression and binary signature to the CV")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("specificity", help="is the prediction specific to the patient?")
    add_data_args(p, out="../results/specificity")
    add_model_args(p)
    p.add_argument("--emb-mode", default="mix", choices=["genes", "diseases", "mix"])
    p.add_argument("--configs", nargs="+", default=list(an.SPECIFICITY_CONFIGS), choices=list(an.SPECIFICITY_CONFIGS))
    p.set_defaults(func=cmd_specificity)

    p = sub.add_parser("compare", help="before / after comparison")
    add_data_args(p, out="../results/compare")
    add_model_args(p)
    p.add_argument("--emb-mode", default="mix", choices=["genes", "diseases", "mix"])
    p.add_argument("--drug-pool", default="all", choices=["all", "indicated"])
    p.add_argument("--cv", action="store_true", help="add the subtype CV for every step (slow)")
    p.add_argument("--n-splits", type=int, default=5)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("signature-size", help="signature size")
    add_data_args(p, out="../results/signature_size")
    p.add_argument("--ks", type=int, nargs="+", default=[10, 25, 50, 100, 200, 500, 1000, 2000, 5000])
    p.add_argument("--graph", action="store_true", help="add signature -> graph (PageRank, slower)")
    p.add_argument("--graph-ks", type=int, nargs="+", default=[25, 50, 100, 200, 500])
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--min-expr", type=float, default=0.0)
    p.set_defaults(func=cmd_signature_size)

    p = sub.add_parser("signature-validation", help="does the signature talk about breast cancer?")
    add_data_args(p, out="../results/signature_validation")
    p.add_argument("--k", type=int, default=100)
    p.add_argument("--min-expr", type=float, default=0.0,
                   help="exclude the genes whose mean expression is under this quantile (e.g. 0.25, 0.5)")
    p.add_argument("--target", default="breast")
    p.set_defaults(func=cmd_signature_validation)

    p = sub.add_parser("experiments", help="hyperparameter grid")
    add_data_args(p, out="../results/experiments")
    add_model_args(p, k=False)
    p.add_argument("--ks", type=int, nargs="+", default=[50, 100, 200])
    p.set_defaults(func=cmd_experiments)

    p = sub.add_parser("anchor-grid", help="anchored variant: anchor x lam x pseudo-disease")
    add_data_args(p, out="../results/anchor_grid")
    add_model_args(p)
    p.add_argument("--lams", type=float, nargs="+", default=[0, 0.25, 0.5, 1, 2])
    p.add_argument("--emb-modes", nargs="+", default=list(an.EMB_MODES), choices=an.EMB_MODES)
    p.add_argument("--top", type=int, default=20, help="size of the top-N lists for the overlap")
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--anchor-node", default=None)
    p.set_defaults(func=cmd_anchor_grid)

    p = sub.add_parser("decoder", help="decoder diagnostic (real data only)")
    p.add_argument("--data-dir", default="../Data")
    p.add_argument("--target", default="breast")
    p.add_argument("--n-random", type=int, default=200)
    p.add_argument("--out", default="../results/decoder")
    p.set_defaults(func=cmd_decoder)

    p = sub.add_parser("summary", help="summary figures from the CSV files")
    p.add_argument("--results", default="../results")
    p.add_argument("--out", default="../figures/summary")
    p.set_defaults(func=cmd_summary)
    return parser


def main(argv=None):
    """
    Parse the command line and run the chosen command ('run' by default).
    ---
    Input:
    - argv (type:list or None): Arguments (None = sys.argv[1:])
    ---
    Output:
    - None
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    commands = set(parser._subparsers._group_actions[0].choices)
    if not argv or (argv[0] not in commands and argv[0] not in ("-h", "--help")):
        argv = ["run"] + argv  # 'python main.py --synthetic' = 'python main.py run --synthetic'
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
