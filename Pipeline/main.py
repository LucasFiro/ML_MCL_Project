"""
Single entry point of the project: one action per experiment.

    python main.py <action>

Actions
    run                   full pipeline on one configuration
    eigen                 eigenvalue spectrum of the gene covariance, justifies r = 93
    signature-size        signature size (k = 10 ... 5000) vs raw expression, justifies k = 100
    versions              the earlier figures of the project: what the healthy tissue, the PCA
                          shrinked profile, the signed z weights and each correction add
    pagerank              which PageRank (degree correction, restart probability, small diseases) on
                          the best model, and which diseases come out of it
    healthy               cohort reference vs healthy tissue reference, on the model of that comparison
    flow                  what survives of the patient at every stage of the pipeline
    final                 held-out evaluation: the WHOLE pipeline is fitted on a training split only,
                          every patient is then predicted by a model that never saw her
    none                  do nothing (default)


The settings of every action are defined in ACTION_SETTINGS at the end of this file.

Run from ML_MCL_Project/Pipeline. By default the data are read in ../Data, the tables are
written in ../results/<experiment>/ and the figures in ../figures/<experiment>/.

Code organisation is defined in the README.md file in the root directory of the project. 
"""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

import analysis as an
import plotting as pl
from clean_data import load_inputs
from load_data import DRUG, restrict_drugs
from model import (BREAST_NODE, DEFAULT_PPR_RELATIONS, ImprovedPatientToDrugModel,
                   OverlapPatientToDrugModel, PatientToDrugModel, build_ppr_graph,
                   indication_vector, vote_drug_scores)

###################################################################
#------------ Argparser new version hand made --------------------#
###################################################################
#--------------------- Parse command line arguments --------------#
ACTIONS = ["run", "eigen", "signature-size", "versions", "pagerank", "healthy", "flow",
           "final", "none"]

parser = argparse.ArgumentParser()
parser.add_argument(
    "action",
    type=str,
    choices=ACTIONS,
    nargs="?",
    default="none",
    help="Action demanded: 'run', 'eigen', 'signature-size', 'versions', 'pagerank', 'healthy', "
         "See the README.md file in the root directory of the project."
)
args = parser.parse_args()
action = args.action


#--------------------- Print the action demanded ---------------------#
print(50 * "#")
print(f"Demanded action : {action}")
print(50 * "#")


##################################################
#------------ Shared helpers --------------------#
##################################################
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




######################################################
#------------ run: full pipeline --------------------#
######################################################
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
        args.out = f"../results/{name}"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ##############################################
    #------------ 1. Loading --------------------#
    ##############################################
    X, labels, patients, kg, col_nodes, ref = load_inputs(args, cache_dir(args), with_ref=True)
    X_ref = ref["X_ref"]

    ############################################
    #------------ 2. Model --------------------#
    ############################################
    graph = build_ppr_graph(kg, DEFAULT_PPR_RELATIONS)
    rel = indication_vector(kg, args.rel)

    def factory():
        """
        New unfitted model with the chosen options (original class if no improvement is used).
        ---
        Input:
        - None
        ---
        Output:
        - model(type:PatientToDrugModel): Unfitted model
        """
        common = dict(k=args.k, top_n=args.top_n, degree_correct=args.degree_correct, emb_mode=args.emb_mode,
                      rel=rel, min_expr=args.min_expr, seed_weight=args.seed_weight)
        if an.is_original(args):  # exactly the original class
            return PatientToDrugModel(kg, graph, col_nodes, **common)
        return ImprovedPatientToDrugModel(kg, graph, col_nodes, sig_mode=args.sig_mode, alpha=args.alpha,
                                          X_ref=X_ref, min_disease_genes=args.min_disease_genes,
                                          drug_correct=args.drug_correct, std_floor_q=args.std_floor_q,
                                          drug_method=args.drug_method, **common)

    model = factory().fit(X)
    pred = model.predict(X)
    print("Predictions: diseases", pred["disease_scores"].shape, "| drugs", pred["drug_scores"].shape)

    ###############################################
    #------------ 3. Analysis --------------------#
    ###############################################
    dis_names = kg.names(graph.disease_nodes)
    drug_names = kg.names(pred["drug_nodes"])

    freq = an.disease_frequency(pred["disease_scores"], dis_names, graph.degree[graph.disease_local], args.top_n)
    rho = an.degree_bias(freq)
    print(f"Degree bias (Spearman frequency/degree): {rho:.2f}")
    print(freq.head(8).to_string(index=False))
    pl.plot_degree_bias(freq, rho, fig_path(args, "degree_bias.png"))

    ###############################################################################
    #------------ 4. Sub-goals 1 and 2: real vs null controls --------------------#
    ###############################################################################
    print("\nEvaluation (real vs null controls):")
    ev = an.evaluate_vs_nulls(model, X, args.target)
    print(ev.to_string())
    ev.to_csv(out / "evaluation_vs_nulls.csv")

    ###########################################################
    #------------ 5. Rankings per patient --------------------#
    ###########################################################
    top_d = np.argsort(-pred["disease_scores"], axis=1)[:, :args.top_n]
    top_m = np.argsort(-pred["drug_scores"], axis=1)[:, :args.top_n]
    pd.DataFrame({"patient": patients, "subtype": labels,
                  "top_diseases": ["; ".join(dis_names[r]) for r in top_d],
                  "top_drugs": ["; ".join(drug_names[r]) for r in top_m]}).to_csv(
        out / "patient_rankings.csv", index=False)

    #########################################################################################
    #------------ 6. Cross-validation vs null controls (disease scores) --------------------#
    #########################################################################################
    if not args.skip_cv:
        print("\nCross-validation (real vs null controls)...")
        cv = an.cross_validate(X, labels, factory, n_splits=args.n_splits)  # X_ref is passed through factory
        print(cv.groupby("condition")[["balanced_accuracy", "f1_macro"]].agg(["mean", "std"]).round(3))
        cv.to_csv(out / "cv_results.csv", index=False)
        pl.plot_cv_results(cv, fig_path(args, "cv_results.png"))

    print(f"\nResults written in {out.resolve()}")


##################################################
#------------ signature-size --------------------#
##################################################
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
    X, labels, _, kg, col_nodes = load_inputs(args, cache_dir(args))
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
    print("\nMean balanced accuracy (CV) by k:")
    print(res.pivot_table(index="k", columns="condition", values="balanced_accuracy").round(3).to_string())
    print("\nC selected (median over the folds):")
    print(res.pivot_table(index="k", columns="condition", values="C", aggfunc="median").to_string())
    print(f"\nFigure : {fig_path(args, f'signature_size{tag}.png').resolve()}")




###############################################################################################
#------------ vote / pagerank: best model (PCA shrinked + healthy tissue) --------------------#
###############################################################################################
def best_model_inputs(args) -> dict:
    """
    Data of the best model so far (healthy tissue reference, tumours only, drug pool), and the
    targets of sub-goals 1 and 2. Shared by the 'vote' and 'pagerank' actions.
    ---
    Input:
    - args (type:argparse.Namespace): Options (drug_pool, target, rel, ...); args.out gets '_indicated'
    ---
    Output:
    - inp(type:dict): out, X, labels, kg, col_nodes, X_ref, graph, rel, drug_nodes, tgt, ref_drugs,
      dis_t, drg_t, train, test
    ---
    Note:
    args.split says which patients the action works on. 'train' (default) hands back the training
    patients ONLY: every option study runs there, so the test patients play no part in the choice
    of the settings. 'full' hands back everybody plus the indices 'train' and 'test', for the final
    evaluation. 'all' switches the split off (old behaviour, nothing held out).
    """
    args.out += "_indicated" if args.drug_pool == "indicated" else ""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    args.zref, args.tumor_only = "normal", True
    X, labels, _, kg, col_nodes, ref = load_inputs(args, cache_dir(args), with_ref=True)
    if ref["X_ref"] is None:
        raise SystemExit("No normal tissue: put normal_<omics>.pkl in the Data/ folder.")
    graph = build_ppr_graph(kg, DEFAULT_PPR_RELATIONS)
    rel = indication_vector(kg, args.rel)          # found on the whole graph, before the drug pool
    kg = restrict_drugs(kg, args.drug_pool)
    drug_nodes = kg.nodes_of_type(DRUG)
    dis_names = kg.names(graph.disease_nodes)
    tgt = an.target_diseases(dis_names, args.target)
    ref_drugs = an.reference_drugs(kg, graph.disease_nodes, tgt, drug_nodes)
    print(f"{len(tgt)} target diseases, {len(ref_drugs)} reference drugs ('{args.target}')")
    labels = np.asarray(labels)
    mode = getattr(args, "split", "train")
    train = test = None
    if mode != "all":
        train, test = an.patient_split(labels, getattr(args, "test_size", 0.25),
                                       getattr(args, "split_seed", 0))
        print(f"Split of the patients (seed {getattr(args, 'split_seed', 0)}): "
              f"{len(train)} train / {len(test)} test")
        if mode == "train":                      # option studies: the test patients stay unseen
            X, labels, train, test = X[train], labels[train], None, None
            print(f"  -> this action works on the {len(X)} training patients")
    print("Specificity targets:")
    return dict(out=out, X=X, labels=labels, kg=kg, col_nodes=col_nodes, X_ref=ref["X_ref"], graph=graph,
                rel=rel, drug_nodes=drug_nodes, dis_names=dis_names, tgt=tgt, ref_drugs=ref_drugs,
                dis_t=an.disease_targets(dis_names), drg_t=an.drug_targets(kg.names(drug_nodes)),
                train=train, test=test)


def best_model(args, inp: dict, X_fit=None, **ppr):
    """
    Fitted best model so far: PCA shrinked profile + healthy tissue + signed PageRank weighted by z +
    drug null_z (= overlap_healthy.config(True, True, "z_signed", drug_correct="null_z")).
    ---
    Input:
    - args (type:argparse.Namespace): Options (k, top_n, emb_mode, r, std_floor_q, seed_weight, drug_correct)
    - inp (type:dict): Output of best_model_inputs
    - X_fit (type:numpy.ndarray or None): Patients the model is FITTED on (None = all of them).
      Give a training split here: the cohort statistics, the PCA basis and the null statistics are
      then learned on that split only.
    - **ppr (type:dict): PageRank settings (degree_correct, degree_power, alpha, min_disease_genes);
      none = the settings used so far ('stationary', alpha 0.15, no gene filter)
    ---
    Output:
    - model(type:OverlapPatientToDrugModel): Fitted model (drug_method='pseudo')
    """
    kw = dict(k=args.k, top_n=args.top_n, emb_mode=args.emb_mode, rel=inp["rel"], X_ref=inp["X_ref"],
              r=args.r, sig_mode="abs", seed_weight=args.seed_weight, std_floor_q=args.std_floor_q,
              drug_correct=args.drug_correct, degree_correct=args.degree_correct,
              vote_anchor=getattr(args, "vote_anchor", None),
              vote_anchor_w=getattr(args, "vote_anchor_w", 0.0))
    kw.update(ppr)        # the caller wins: PageRank settings, and any argument swept by 'sweep'
    return OverlapPatientToDrugModel(inp["kg"], inp["graph"], inp["col_nodes"],
                                     **kw).fit(inp["X"] if X_fit is None else X_fit)






def cached_tables(files: list, compute, force: bool = False, valid=lambda tables: True) -> list:
    """
    Read the CSV tables if they all exist and still match the settings (valid), else compute and save them.
    ---
    Input:
    - files (type:list): CSV paths, one per table
    - compute (type:callable): compute() -> tables (same order as files)
    - force (type:bool): Recompute even if the files exist
    - valid (type:callable): valid(tables) -> False if the files come from other settings
    ---
    Output:
    - tables(type:list): pandas.DataFrame tables
    """
    if not force and all(f.exists() for f in files):
        tables = [pd.read_csv(f) for f in files]
        if valid(tables):
            print(f"  read from {[f.name for f in files]} (force=True to recompute)")
            return tables
        print("  existing files were produced with other settings: recomputing")
    tables = list(compute())
    for t, f in zip(tables, files):
        t.to_csv(f, index=False)
    return tables


def cmd_pagerank(args):
    """
    Which PageRank? On the best model: (1) grid of PageRank settings (degree correction x restart
    probability x small diseases) against the null controls, chosen on sub-goal 1 only;
    (2) which diseases come out of the PageRank, current vs best settings;
    (3) pseudo-disease vs rank vote for the n_candidates best settings and several numbers of
    voting diseases. Three figures. The tables are read from the CSV files when they exist.
    ---
    Input:
    - args (type:argparse.Namespace): Options of the 'pagerank' command
    ---
    Output:
    - None
    """
    inp = best_model_inputs(args)
    out, g, X = inp["out"], inp["graph"], inp["X"]
    current = an.ppr_setting_name(*args.current)
    model = best_model(args, inp, **an.ppr_model_kwargs(*args.current))

    print("\n1. PageRank setting grid (one PageRank per alpha, corrections replayed on top):")
    expected = {an.ppr_setting_name(c, a, m) for c, a, m in product(args.corrections, args.alphas, args.min_genes)}
    res, spec = cached_tables(
        [out / "pagerank_grid.csv", out / "pagerank_grid_specificity.csv"],
        lambda: an.pagerank_grid(model, X, inp["labels"], inp["tgt"], inp["dis_t"], inp["ref_drugs"],
                                 alphas=tuple(args.alphas), corrections=tuple(args.corrections),
                                 min_genes=tuple(args.min_genes), n_vote=args.top_n),
        args.force, valid=lambda t: set(t[0]["config"]) == expected)
    choice = an.pagerank_choice(res, spec)
    choice.to_csv(out / "pagerank_choice.csv", index=False)
    an.specificity_verdicts(spec).to_csv(out / "pagerank_grid_verdicts.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\nSettings ranked (score = gap to the best control, controls counted at 0.5 at least):")
    print(choice.round(3).to_string(index=False))
    cands = choice.head(args.n_candidates)
    names = list(cands["config"])
    print(f"\n-> best settings: {names}   (current: {current})")

    print("\nFigures :")
    pl.fig_pagerank_grid(res, spec, choice, current, len(inp["drug_nodes"]), len(inp["dis_names"]),
                         fig_path(args, "pagerank_1_grid.png"))

    models = {n: best_model(args, inp, **an.ppr_model_kwargs(r["correction"], float(r["alpha"]),
                                                              int(r["min_disease_genes"])))
              for n, (_, r) in zip(names, cands.iterrows())}
    print("\n2. Diseases coming out of the PageRank (real patients):")
    tops = {current: an.real_top_diseases(model, X), **{n: an.real_top_diseases(m, X) for n, m in models.items()}}
    table = an.top_disease_table(tops, inp["dis_names"], g.degree[g.disease_local], list(dict.fromkeys(tops)),
                                 n=args.n_show)
    table.to_csv(out / "pagerank_top_diseases.csv", index=False)
    print(table.round(1).to_string(index=False))
    titles = {current: f"current: {current}", **{n: f"n°{i + 1} : {n}" for i, n in enumerate(names)}}
    pl.fig_top_diseases(table, fig_path(args, "pagerank_2_diseases.png"), titles=titles)

    print(f"\n3. Pseudo-disease vs vote ({args.vote_ns} diseases) for the settings {names} :")

    def compute_vote():
        """Vote comparison of every candidate setting."""
        sums, specs = [], []
        for n, m in models.items():
            print(f"\n=== PageRank {n}")
            su, sp = an.vote_comparison(m, X, inp["labels"], inp["drg_t"], inp["ref_drugs"], args.vote_ns,
                                        with_linear=False)
            sums.append(su.assign(pagerank=n))
            specs.append(sp.assign(pagerank=n))
        return pd.concat(sums, ignore_index=True), pd.concat(specs, ignore_index=True)

    def vote_ok(t):
        """Cached vote tables computed with the same settings and numbers of voting diseases."""
        su = t[0]
        return ("pagerank" in su and set(su["pagerank"]) == set(names)
                and set(su.loc[su.kind == "rrf", "n_vote"]) == set(args.vote_ns))

    summary, vspec = cached_tables([out / "pagerank_3_vote_summary.csv", out / "pagerank_3_vote_specificity.csv"],
                                   compute_vote, args.force, valid=vote_ok)
    verdicts = an.specificity_verdicts(vspec.assign(config=vspec["pagerank"] + " | " + vspec["config"]))
    verdicts.to_csv(out / "pagerank_3_vote_verdicts.csv", index=False)
    ceiling = an.vote_ceiling_rank(model, inp["ref_drugs"])
    print("\nSummary (real / random genes / degree-matched):")
    print(summary.pivot_table(index=["pagerank", "method"], columns="condition", sort=False,
                              values=["median_rank", "bacc_drugs", "list_similarity"]).round(3).to_string())
    print(f"Ceiling (true node '{an.CEILING_NODE}'): median rank {ceiling:.0f} of {len(inp['drug_nodes'])}")
    print("\nSpecificity VERDICT (drugs):")
    print(verdicts.to_string(index=False))
    pool = "indicated drugs" if args.drug_pool == "indicated" else "all drugs"
    pl.fig_vote_n(summary, vspec, len(inp["drug_nodes"]), len(set(inp["labels"])), ceiling,
                  fig_path(args, "pagerank_3_vote.png"),
                  f"Disease vote by PageRank setting — PCA shrinked + healthy tissue, signed z, null_z — {pool}",
                  ceiling_node=an.CEILING_NODE)




def cmd_final(args):
    """
    Final held-out evaluation: n_splits-fold cross-validation over the WHOLE pipeline. For every fold
    the model (cohort statistics, PCA basis, null statistics) is fitted on the training patients
    only, then applied to the held-out patients. The out-of-fold predictions are concatenated: one
    prediction per patient, by a model that never saw her. One figure, the same 3 configurations as
    the 'steps' action.
    ---
    Input:
    - args (type:argparse.Namespace): Options of the 'final' command
    ---
    Output:
    - None
    """
    inp = best_model_inputs(args)
    out = inp["out"]
    configs = [(n, tuple(p), d) for n, p, d in args.steps]
    names = [n for n, _, _ in configs]

    train, test = inp["train"], inp["test"]
    splits = None if train is None else [(train, test)]
    if splits is None:
        print(f"\nCross-validation {args.n_splits} folds over the whole pipeline "
              f"(vote on {args.vote_n} diseases):")
    else:
        print(f"\nFinal evaluation on the {len(test)} HELD-OUT patients "
              f"(fitted on the {len(train)} others, vote on {args.vote_n} diseases):")

    def compute():
        """Fit on the training patients, then the metrics on the patients left out."""
        preds, model = an.holdout_predictions(
            lambda Xf, **kw: best_model(args, inp, X_fit=Xf, **kw), inp["X"], inp["labels"],
            configs=configs, n_splits=args.n_splits, vote_n=args.vote_n, splits=splits)
        su, sp = an.holdout_metrics(preds, inp["labels"], inp["tgt"], inp["ref_drugs"],
                                    inp["dis_t"], inp["drg_t"], rows=test)
        return su, sp

    summary, spec = cached_tables([out / "final_summary.csv", out / "final_specificity.csv"],
                                  compute, args.force,
                                  valid=lambda t: list(dict.fromkeys(t[0]["config"])) == names)
    verdicts = an.specificity_verdicts(spec)
    verdicts.to_csv(out / "final_verdicts.csv", index=False)
    ceiling = an.vote_ceiling_rank(
        best_model(args, inp, X_fit=None if train is None else inp["X"][train],
                   **an.ppr_model_kwargs(*configs[-1][1])), inp["ref_drugs"])

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    cols = ["pam50_diseases", "pam50_drugs", "hit@10", "breast_rank_median", "median_rank",
            "list_similarity"]
    print("\nHeld-out summary (real / random genes / degree-matched):")
    print(summary.pivot_table(index="config", columns="condition", values=cols,
                              sort=False).round(3).to_string())
    print(f"Chance: balanced accuracy {1 / len(set(inp['labels'])):.2f}, "
          f"drug rank {len(inp['drug_nodes']) / 2:.0f}")
    print(f"Ceiling (true node '{an.CEILING_NODE}'): median rank {ceiling:.0f} "
          f"of {len(inp['drug_nodes'])}")
    print("\nSpecificity VERDICT (held out):")
    print(verdicts.to_string(index=False))
    print("\nFigure :")
    pl.fig_final(summary, spec, names, len(inp["drug_nodes"]), len(inp["dis_names"]),
                 len(set(inp["labels"])), args.n_splits, fig_path(args, "final.png"),
                 ceiling=ceiling, ceiling_node=an.CEILING_NODE)


############################################################
#------------ Settings of every action --------------------#
############################################################
# Shared data settings (formerly add_data_args)
DATA_SETTINGS = dict(data_dir="../Data", omics=["transcriptomics"], mapping_csv=None,
                     fig_dir="../figures")
# Shared model settings (formerly add_model_args)
MODEL_SETTINGS = dict(k=100, top_n=10, degree_correct="stationary", rel="auto", target="breast")

# Best model so far (overlap_healthy.config(True, True, "z_signed", drug_correct="null_z")), 'vote' and 'pagerank'
BEST_MODEL_SETTINGS = dict(
    emb_mode="mix",                     # pseudo-disease of the 'before' bars
    drug_pool="indicated",              # "all" drugs or only those with a known indication
    r=93,                               # PCA directions of the shrinked profile (all out of the bulk)
    std_floor_q=0.1,
    seed_weight="z_signed",             # signed PageRank weighted by z
    drug_correct="null_z",              # hub drugs corrected (per disease, before the vote)
    vote_ns=[10, 50],                   # numbers of voting diseases tested (rank vote)
    align_normals=True,
    # Anchor inside the vote: 'breast cancer' votes for every patient, her own diseases share the
    # rest. 0.0 = plain vote, 1.0 = every patient gets the anchor's ranking ('ceiling' line).
    vote_anchor=None,                   # None or a disease name, e.g. model.BREAST_NODE
    vote_anchor_w=0.0,                  # weight of the anchor in [0, 1]
    # Train / test split of the patients, drawn once (same in every action: same size, same seed).
    # 'train' = this action only sees the training patients, 'full' = final evaluation on the test
    # patients, 'all' = no split at all (old behaviour).
    split="train",
    test_size=0.25,                     # share kept for the final figure
    split_seed=0,                       # fixed: the split must not change between actions
)


###################################################################################
#------------ Healthy tissue reference (figure of the report) --------------------#
###################################################################################
HEALTHY_CONFIGS = ["cohort (original)", "normal |z|"]   # keys of analysis.NORMAL_REF_CONFIGS


def cmd_healthy(args):
    """
    Cohort reference vs healthy tissue reference, on the model of that comparison: no PCA shrinked
    profile, no gene filter, no drug correction. Only the z-score reference changes. Real
    signatures vs the two null controls; CSV tables, printed summary and journal-format figure.
    ---
    Input:
    - args (type:argparse.Namespace): Options of the 'healthy' command
    ---
    Output:
    - None
    """
    inp = best_model_inputs(args)
    out, names = inp["out"], list(args.configs)
    sets = an.reference_sets(inp["kg"], inp["col_nodes"], args.target, an.LITERATURE_GENES)

    def compute():
        """
        Metrics of every configuration (one fit and one PageRank per condition).
        ---
        Output:
        - tables(type:tuple): (summary, specificity) with a 'config' column
        """
        summaries, specs = [], []
        for name in names:
            cfg = dict(an.NORMAL_REF_CONFIGS[name])
            use_normal = cfg.pop("ref") == "normal"
            print(f"=== {name}", flush=True)
            model = ImprovedPatientToDrugModel(inp["kg"], inp["graph"], inp["col_nodes"], k=args.k,
                                               top_n=args.top_n, degree_correct=args.degree_correct,
                                               emb_mode=args.emb_mode, rel=inp["rel"],
                                               X_ref=inp["X_ref"] if use_normal else None,
                                               **cfg).fit(inp["X"])
            s, _, sp = an.normal_ref_metrics(model, inp["X"], inp["labels"], inp["col_nodes"], sets,
                                             inp["tgt"], inp["ref_drugs"], inp["dis_t"], inp["drg_t"])
            summaries.append(s.assign(config=name))
            specs.append(sp.assign(config=name))
        return pd.concat(summaries, ignore_index=True), pd.concat(specs, ignore_index=True)

    summary, spec = cached_tables([out / "healthy_summary.csv", out / "healthy_specificity.csv"],
                                  compute, args.force,
                                  valid=lambda t: list(dict.fromkeys(t[0]["config"])) == names)
    verdicts = an.specificity_verdicts(spec)
    verdicts.to_csv(out / "healthy_verdicts.csv", index=False)

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    cols = [c for c in summary.columns if c.startswith("pct_")] + \
           ["hit@10", "breast_rank_median", "median_rank"]
    print("\nSummary (real / random genes / degree-matched):")
    print(summary.pivot_table(index="config", columns="condition", values=cols,
                              sort=False).round(3).to_string())
    print(f"Chance: disease rank {len(inp['dis_names']) / 2:.0f}, "
          f"drug rank {len(inp['drug_nodes']) / 2:.0f}")
    print("\nSpecificity VERDICT:")
    print(verdicts.to_string(index=False))
    print("\nFigure :")
    pl.fig_healthy(summary, spec, names, len(inp["drug_nodes"]), len(inp["dis_names"]),
                   fig_path(args, "healthy.png"), gene_set=args.gene_set)



##############################################################################################
#------------ Information flow along the pipeline (figure of the report) --------------------#
##############################################################################################
def cmd_flow(args):
    """
    What survives of the patient at every stage of the pipeline, for the three configurations of
    the 'final' action: cross-validated PAM50 balanced accuracy and between-patient similarity,
    real signatures vs the null controls. CSV table, printed summary and journal-format figure.
    ---
    Input:
    - args (type:argparse.Namespace): Options of the 'flow' command
    ---
    Output:
    - None
    """
    inp = best_model_inputs(args)
    out, names = inp["out"], [c[0] for c in args.steps]

    def compute():
        """
        Stage table of every configuration.
        ---
        Output:
        - tables(type:tuple): (stages,)
        """
        return (an.flow_metrics(lambda **ppr: best_model(args, inp, **ppr), inp["X"], inp["labels"],
                                inp["col_nodes"], configs=args.steps, vote_n=args.vote_n),)

    stages, = cached_tables([out / "flow_stages.csv"], compute, args.force,
                            valid=lambda t: list(dict.fromkeys(t[0]["config"])) == names)

    # The pseudo-disease is not part of the final pipeline: its stage is hidden by default. The
    # table keeps it, only the figure and the printed summary drop it.
    show_pseudo = getattr(args, "show_pseudo", False)
    shown = [(k, l) for k, l in an.FLOW_STAGES if show_pseudo or k != "pseudo"]
    keys = [k for k, _ in shown]
    labels = [l for _, l in shown]

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    for col in ("balanced_accuracy", "similarity"):
        print(f"\n{col} (real signature):")
        real = stages[stages.condition == "real"]
        print(real.pivot_table(index="config", columns="stage", values=col, sort=False)
              .reindex(columns=keys).round(3).to_string())
    print(f"Chance: balanced accuracy {1 / len(set(inp['labels'])):.2f}")
    print("\nFigure :")
    n_cls = len(set(inp["labels"]))
    pl.fig_flow(stages, names, keys, labels, n_cls, fig_path(args, "flow.png"),
                skipped="pseudo" if show_pseudo else None)
    pl.fig_flow_compact(stages, names, keys, labels, n_cls, fig_path(args, "flow_compact.png"))




#####################################################################################
#------------ eigen: eigenvalue spectrum of the gene covariance --------------------#
#####################################################################################
def cmd_eigen(args):
    """
    Spectrum of the gene covariance against the Marchenko-Pastur law and a permutation null:
    how many directions carry real structure. This is what justifies the r of the PCA shrinked
    profile.
    ---
    Input:
    - args (type:argparse.Namespace): Options of the 'eigen' command
    ---
    Output:
    - None
    """
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    X, *_ = load_inputs(args, cache_dir(args))
    res = an.eigen_spectrum(X, n_perm=args.n_perm)
    pd.Series(res["lam"], name="eigenvalue").to_csv(out / "eigen_spectrum.csv", index_label="rank")
    print(f"n = {res['n']} patients, p = {res['p_eff']} genes, gamma = p/n = {res['gamma']:.1f}")
    print(f"Marchenko-Pastur bulk edge (sigma2 = 1): {res['edge']:.1f}  ->  {res['n_out']} above")
    print(f"permutation null threshold ({res['n_perm']} perm.): {res['thr']:.1f}"
          f"  ->  k = {res['k_perm']} above")
    print("10 largest:", np.round(res["lam"][:10], 1))
    path = fig_path(args, "eigen_spectrum.png")
    pl.fig_eigen_spectrum(res, path)
    print(f"\nFigure: {path.resolve()}")


##################################################################################################
#------------ versions: the earlier figures of the project (versions 1 to 5) --------------------#
##################################################################################################
# PCA shrinked profile with the healthy tissue as reference, built by adding one change at a time.
# Two versions of the start weights of the PageRank:
#     signed   : +1 / -1 for an over / under-expressed gene ('abs_w' = z with its sign)
#     unsigned : 1 for every gene ('abs_w' = |z|)
# The signature is always the 100 genes with the largest |z|; only the reference, the profile and
# the weights change.
#     fig1 : original -> + healthy tissue -> + PCA shrinked -> + abs_w   (signed and unsigned)
#     fig2 : the corrections one at a time on the last configuration of fig1 (signed only)
VERSION_WEIGHTS = {"signed": ("sign", "z_signed"), "unsigned": ("uniform", "z")}
VERSION_MDG = 3                 # correction: diseases linked to fewer genes are never ranked first


def version_configs(which: str, version: str) -> dict:
    """
    Configurations of one figure of the version ladder.
    ---
    Input:
    - which (type:str): 'fig1' (what each ingredient adds) or 'fig2' (the corrections)
    - version (type:str): 'signed' or 'unsigned' (start weights of the PageRank)
    ---
    Output:
    - configs(type:dict): Name -> (PCA shrinked, healthy tissue, seed_weight, corrections)
    """
    flat, zw = VERSION_WEIGHTS[version]
    if which == "fig1":
        last = "abs_w" if version == "signed" else "abs_w |z|"
        return {f"original: cohort reference, {version}": (False, False, flat, {}),
                f"healthy tissue ref., {version}": (False, True, flat, {}),
                f"PCA shrinked + healthy tissue, {version}": (True, True, flat, {}),
                f"PCA shrinked + healthy tissue, {last}": (True, True, zw, {})}
    return {"no correction": (True, True, zw, {}),
            f"diseases >= {VERSION_MDG} genes": (True, True, zw, {"min_disease_genes": VERSION_MDG}),
            "drugs null_z": (True, True, zw, {"drug_correct": "null_z"}),
            "both corrections": (True, True, zw, {"min_disease_genes": VERSION_MDG,
                                                  "drug_correct": "null_z"})}


def version_model(args, inp: dict, pca: bool, healthy: bool, weight: str, corrections: dict):
    """
    Fitted model of one configuration of the version ladder.
    ---
    Input:
    - args (type:argparse.Namespace): Options (k, top_n, degree_correct, emb_mode, r, std_floor_q)
    - inp (type:dict): Output of best_model_inputs
    - pca (type:bool): PCA shrinked profile (else plain z-scores)
    - healthy (type:bool): Healthy tissue as reference (else the tumour cohort)
    - weight (type:str): seed_weight of the PageRank
    - corrections (type:dict): min_disease_genes and / or drug_correct
    ---
    Output:
    - model(type:ImprovedPatientToDrugModel): Fitted model
    """
    kw = dict(sig_mode="abs", seed_weight=weight, **corrections)
    if healthy:
        kw["std_floor_q"] = args.std_floor_q
    cls = OverlapPatientToDrugModel if pca else ImprovedPatientToDrugModel
    extra = {"r": args.r} if pca else {}
    return cls(inp["kg"], inp["graph"], inp["col_nodes"], k=args.k, top_n=args.top_n,
               degree_correct=args.degree_correct, emb_mode=args.emb_mode, rel=inp["rel"],
               X_ref=inp["X_ref"] if healthy else None, **extra, **kw).fit(inp["X"])


def cmd_versions(args):
    """
    The earlier figures of the project: what the healthy tissue, the PCA shrinked profile, the
    signed z weights and then each correction add, real signatures vs the null controls. One
    folder per figure, as in the first runs.
    ---
    Input:
    - args (type:argparse.Namespace): Options of the 'versions' command
    ---
    Output:
    - None
    """
    inp = best_model_inputs(args)
    sets = an.reference_sets(inp["kg"], inp["col_nodes"], args.target, an.LITERATURE_GENES)
    suffix = "_indicated" if args.drug_pool == "indicated" else ""
    jobs = []
    if args.figure in ("fig1", "all"):
        for v in VERSION_WEIGHTS:
            jobs.append((f"fig1_{'signature' if v == 'signed' else 'unsigned'}",
                         version_configs("fig1", v)))
    if args.figure in ("fig2", "all"):
        jobs.append(("fig2_corrections_signed", version_configs("fig2", "signed")))

    for folder, configs in jobs:
        out = Path(args.out).parent / (folder + suffix)
        out.mkdir(parents=True, exist_ok=True)
        names = list(configs)

        def compute(configs=configs, names=names):
            """
            Metrics of every configuration of this figure.
            ---
            Output:
            - tables(type:tuple): (summary, per_patient, specificity) with a 'config' column
            """
            tables = [[], [], []]
            for name in names:
                print(f"\n=== {folder} | {name}", flush=True)
                model = version_model(args, inp, *configs[name])
                res = an.normal_ref_metrics(model, inp["X"], inp["labels"], inp["col_nodes"], sets,
                                            inp["tgt"], inp["ref_drugs"], inp["dis_t"], inp["drg_t"])
                for t, df in zip(tables, res):
                    t.append(df.assign(config=name))
            return tuple(pd.concat(t, ignore_index=True) for t in tables)

        summary, per_patient, spec = cached_tables(
            [out / f"normal_ref_{n}.csv" for n in ("summary", "per_patient", "specificity")],
            compute, args.force, valid=lambda t: list(dict.fromkeys(t[0]["config"])) == names)
        verdicts = an.specificity_verdicts(spec)
        verdicts.to_csv(out / "normal_ref_verdicts.csv", index=False)
        fig = Path(args.fig_dir) / (folder + suffix)
        fig.mkdir(parents=True, exist_ok=True)
        pl.fig_normal_summary(summary, per_patient, spec, names, len(inp["drug_nodes"]),
                              len(inp["dis_names"]), args.target, fig / "normal_ref_2_summary.png")
        pl.plot_specificity(spec, fig / "normal_ref_3_specificity.png")
        print("\nSpecificity VERDICT:")
        print(verdicts.to_string(index=False), flush=True)


#############################
#------------ sweep: one setting at a time (appendix studies) --------------------#
#############################
# One generic action for every single-parameter appendix study. Two paths, because the cost is not
# the same: 'model' changes the signature, so the whole pipeline is refitted for every value;
# 'vote' only changes the last step, so ONE PageRank is computed and the votes are re-aggregated
# for every value (a sweep of rrf_k costs one PageRank, not six).
SWEEPS = {
    "k":             dict(values=[10, 50, 100, 500, 1000], kind="model", log_x=True),
    "std_floor_q":   dict(values=[0.0, 0.05, 0.1, 0.2, 0.3], kind="model"),
    "r":             dict(values=[10, 40, 93, 200], kind="model"),
    "rrf_k":         dict(values=[1, 10, 30, 60, 120, 200], kind="vote", arg="rrf_k", log_x=True),
    "vote_n":        dict(values=[10, 50, 100, 200], kind="vote", arg="n", log_x=True),
    "vote_anchor_w": dict(values=[0.0, 0.25, 0.5, 0.75, 1.0], kind="vote", arg="anchor_w",
                          extra=dict(anchor_node=BREAST_NODE)),
}


def cmd_sweep(args):
    """
    Appendix study of ONE setting: every value against the two null controls, the three metrics of
    the appendix (breast drug rank, specificity AUROC, between-patient similarity) and one figure.
    Runs on the TRAINING patients only. The drug step is the vote, as in the final pipeline.
    ---
    Input:
    - args (type:argparse.Namespace): Options of the 'sweep' command (param, ppr, vote_n, force, ...)
    ---
    Output:
    - None
    """
    if args.param not in SWEEPS:
        raise SystemExit(f"param must be one of {list(SWEEPS)}")
    spec_of = SWEEPS[args.param]
    values, kind = spec_of["values"], spec_of["kind"]
    args.out = f"{args.out}_{args.param}"
    inp = best_model_inputs(args)
    out = inp["out"]
    ppr = an.ppr_model_kwargs(*args.ppr)
    null_z = args.drug_correct == "null_z"

    def drug_scores(model, D, **over):
        """Drug scores of the vote, with the settings of this value of the swept parameter."""
        return vote_drug_scores(model.kg, model.graph, D, model.rel,
                                model.drug_mean_ if null_z else None,
                                model.drug_std_ if null_z else None,
                                **{"n": args.vote_n, **spec_of.get("extra", {}), **over})[0]

    def compute():
        """One (summary, specificity) pair per value, concatenated."""
        sums, specs = [], []
        shared = None
        for v in values:
            if kind == "vote":                     # one fit and one PageRank for every value
                if shared is None:
                    m = best_model(args, inp, **ppr)
                    conds = an.null_conditions(m, inp["X"])
                    shared = (m, {c: m.predict(inp["X"], seeds=s) for c, s in conds.items()})
                m, preds = shared
                over = {spec_of["arg"]: v}
            else:                                  # the signature changes: full refit
                m = best_model(args, inp, **{**ppr, args.param: v})
                conds = an.null_conditions(m, inp["X"])
                preds = {c: m.predict(inp["X"], seeds=s) for c, s in conds.items()}
                over = {}
            scores = {c: (p["disease_scores"], drug_scores(m, p["disease_scores"], **over))
                      for c, p in preds.items()}
            su, sp = an.sweep_metrics(scores, inp["labels"], inp["tgt"], inp["ref_drugs"],
                                      inp["dis_t"], inp["drg_t"], args.param, v)
            sums.append(su)
            specs.append(sp)
            print(f"  {args.param} = {v} done", flush=True)
        return pd.concat(sums, ignore_index=True), pd.concat(specs, ignore_index=True)

    print(f"\nSweep of '{args.param}' ({kind} path, {len(values)} values): {values}")
    summary, spec = cached_tables([out / f"sweep_{args.param}_summary.csv",
                                   out / f"sweep_{args.param}_specificity.csv"],
                                  compute, args.force,
                                  valid=lambda t: sorted(map(str, set(t[0]["value"]))) ==
                                  sorted(map(str, values)))
    an.specificity_verdicts(spec).to_csv(out / f"sweep_{args.param}_verdicts.csv", index=False)
    ceiling = an.vote_ceiling_rank(best_model(args, inp, **ppr), inp["ref_drugs"])

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    print("\nSummary (real / random genes / degree-matched):")
    print(summary.pivot_table(index="value", columns="condition",
                              values=["median_rank", "list_similarity"], sort=False)
          .round(3).to_string())
    au = spec[(spec.objective == "2. drug") & spec.auroc.notna()]
    if len(au):
        target = list(dict.fromkeys(au["target"]))[0]
        print(f"\nDeciding metric — AUROC '{target}':")
        print(au[au.target == target].pivot_table(index="value", columns="condition",
                                                  values="auroc", sort=False).round(3).to_string())
    print("\nFigure :")
    pl.fig_sweep(summary, spec, args.param, fig_path(args, f"sweep_{args.param}.png"),
                 len(inp["drug_nodes"]), ceiling=ceiling, log_x=spec_of.get("log_x", False))


ACTION_SETTINGS = {
    "run": dict(
        **DATA_SETTINGS, **MODEL_SETTINGS,
        out=None,                 # None: ../results/run or ../results/improved (chosen in cmd_run)
        min_expr=0.0,             # exclude the genes whose mean expression is under this quantile
        seed_weight="uniform",    # "uniform" or "z" (every start gene weighs its |z| in the PageRank)
        emb_mode="mix",           # "genes", "diseases" or "mix"
        n_splits=5,
        skip_cv=False,
        # Improvements (defaults = original version)
        zref="cohort",            # "cohort" (original) or "normal" (normal tissue, if present)
        tumor_only=False,         # exclude normal tissue from the patients
        sig_mode="abs",           # "abs", "up" or "down"
        alpha=0.15,               # PageRank restart probability
        min_disease_genes=0,      # ignore the diseases linked to < n genes
        drug_correct="none",      # "none" or "null_z"
        std_floor_q=0.0,          # floor of the reference std (quantile; 0.1 advised with the normal tissue)
        drug_method="pseudo",     # "pseudo" (decoder on the pseudo-disease) or "vote" (vote of the top diseases)
        improved=False,           # turn on every improvement (see analysis.IMPROVED)
    ),
    "signature-size": dict(
        **DATA_SETTINGS,
        out="../results/signature_size",
        ks=[10, 25, 50, 100, 200, 500, 1000, 2000, 5000],
        graph=False,              # add signature -> graph (PageRank, slower)
        graph_ks=[25, 50, 100, 200, 500],
        n_splits=5,
        min_expr=0.0,
    ),
    "pagerank": dict(
        **DATA_SETTINGS, **MODEL_SETTINGS,
        out="../results/pagerank",          # '_indicated' added when drug_pool = 'indicated'
        **{**BEST_MODEL_SETTINGS, "vote_ns": [10, 50, 100, 200]},  # numbers of voting diseases tested
        current=("stationary", 0.15, 0),    # PageRank used so far: (correction, alpha, min_disease_genes)
        corrections=["stationary", "stationary_sqrt", "null_z"],  # see analysis.DEGREE_CORRECTIONS
        alphas=[0.15, 0.5],                 # restart probability (0.5 = stays close to the signature)
        min_genes=[0, 3],                   # min_disease_genes
        n_show=15,                          # diseases shown per setting (figure 2)
        n_candidates=2,                     # best settings retested with the vote (figure 3)
        force=True,                        # True: recompute even if the CSV tables exist
    ),
    "final": dict(
        **DATA_SETTINGS, **MODEL_SETTINGS,
        out="../results/final",             # '_indicated' added when drug_pool = 'indicated'
        # split='full': THE action evaluated on the held-out test patients
        **{**BEST_MODEL_SETTINGS, "vote_ns": None, "split": "full"},
        steps=an.HOLDOUT_CONFIGS,           # same 3 configurations as the 'steps' action
        n_splits=5,                         # folds, only used when split = 'all'
        vote_n=200,                         # voting diseases at the 'vote' configuration
        force=True,
    ),
    "flow": dict(
        **DATA_SETTINGS, **MODEL_SETTINGS,
        out="../results/flow",              # '_indicated' added when drug_pool = 'indicated'
        **{**BEST_MODEL_SETTINGS, "vote_ns": None},
        steps=an.HOLDOUT_CONFIGS,           # same 3 configurations as 'steps' and 'final'
        vote_n=200,                         # voting diseases at the 'vote' configuration
        show_pseudo=False,                  # the pseudo-disease stage is out of the figure
        force=True,
    ),
    "eigen": dict(
        **DATA_SETTINGS,
        out="../results/eigen",
        n_perm=5,                           # permutations of the null (one SVD each)
    ),
    "versions": dict(
        **DATA_SETTINGS, **MODEL_SETTINGS,
        out="../results/versions",          # the figures go to ../results/fig1_* and fig2_*
        **{**BEST_MODEL_SETTINGS, "vote_ns": None},
        figure="all",                       # "fig1", "fig2" or "all"
        force=False,
    ),
    "sweep": dict(
        **DATA_SETTINGS, **MODEL_SETTINGS,
        out="../results/sweep",             # '_<param>' and '_indicated' added
        **{**BEST_MODEL_SETTINGS, "vote_ns": None},
        param="rrf_k",                      # setting to sweep: a key of SWEEPS
        ppr=("null_z", 0.5, 3),             # PageRank of the final pipeline, fixed here
        vote_n=200,                         # voting diseases (overridden when param = 'vote_n')
        force=False,
    ),
    "healthy": dict(
        **DATA_SETTINGS, **MODEL_SETTINGS,
        out="../results/healthy",           # '_indicated' added when drug_pool = 'indicated'
        emb_mode="mix",
        drug_pool="indicated",              # "all" to reproduce the numbers of the 'normal-ref' run
        configs=HEALTHY_CONFIGS,            # see analysis.NORMAL_REF_CONFIGS
        gene_set="literature",              # panel A: 'literature' (PAM50 + drivers) or 'graph'
        align_normals=True,                 # remove the global tumour / normal offset
        force=False,
    ),
}

ACTION_FUNCTIONS = {
    "run": cmd_run,
    "signature-size": cmd_signature_size,
    "pagerank": cmd_pagerank,
    "final": cmd_final,
    "eigen": cmd_eigen,
    "versions": cmd_versions,
    "healthy": cmd_healthy,
    "flow": cmd_flow,
    "sweep": cmd_sweep,
}


###########################################################
#------------ Run the action demanded --------------------#
###########################################################
if __name__ == "__main__":
    if action == "none":
        print("No action demanded. Please refer to the README.md file in the root directory of the project.")
    else:
        ACTION_FUNCTIONS[action](argparse.Namespace(**ACTION_SETTINGS[action]))
