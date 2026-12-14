"""
Single entry point of the project: one action per experiment.

    python main.py <action>

Actions
    run                   full pipeline on one configuration
    specificity           MAIN QUESTION: is the prediction specific to the patient?
    normal-ref            healthy tissue (Data/normal_<omics>.pkl) as z-score reference vs cohort
    bottleneck            at which stage the patient's information is lost (one figure)
    anchor                anchored variant (real disease node + patient's deviation) vs no anchor
    signature-diag        which genes dominate the normal-reference signatures, and which selection
                          settings bring the marker genes back (then PageRank on the best ones)
    compare               before / after comparison, one improvement at a time
    signature-size        signature size (k = 10 ... 5000) vs raw expression
    decoder               diagnostic of the TxGNN decoder on real disease nodes
    vote                  drug scores by a vote of the real diseases (no pseudo-disease) vs pseudo-disease,
                          on the best model (PCA shrinked + healthy tissue + signed z weights + drug null_z)
    pagerank              which PageRank (degree correction, restart probability, small diseases) on the best
                          model, which diseases come out, then vote vs pseudo-disease with the 2 best settings
    steps                 ONE figure for the report: original -> + corrected PageRank -> + disease vote,
                          what every correction brings and what it does not bring
    final                 held-out evaluation: the WHOLE pipeline is fitted on a training split only,
                          every patient is then predicted by a model that never saw her
    none                  do nothing (default)

The settings of every action are defined in ACTION_SETTINGS at the end of this file.

Run from ML_MCL_Project/Pipeline. By default the data are read in ../Data, the tables are
written in ../results/<experiment>/ and the figures in ../figures/<experiment>/.

Examples
    python main.py run                          # original pipeline on the real data
    python main.py specificity                  # main question
    python main.py normal-ref                   # healthy tissue as reference (figures in ../figures/normal_ref)
    python main.py vote                         # disease vote vs pseudo-disease (figures in ../figures/vote_indicated)
    python main.py pagerank                     # best PageRank, then vote again (figures in ../figures/pagerank_indicated)
    python main.py steps                        # figure de synthese (figures in ../figures/steps_indicated)
    python main.py final                        # evaluation hors echantillon (figures in ../figures/final_indicated)

Code organisation
    load_data.py   reading of the files (TxGNN graph, omics, normal tissue)
    clean_data.py  ids -> genes, patients x genes matrix, tumour / normal (load_inputs)
    model.py       signature -> PageRank -> pseudo-disease -> decoder (+ improved version, + disease vote)
    analysis.py    metrics, null controls, evaluation, cross-validation, experiments
    plotting.py    all the figures
    tools.py       small computation helpers
"""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

import analysis as an
import plotting as pl
from clean_data import load_inputs
from load_data import DRUG, load_kg, restrict_drugs
from model import (DEFAULT_PPR_RELATIONS, ImprovedPatientToDrugModel, PatientToDrugModel,
                   SignatureExtractor, build_ppr_graph, indication_vector)
from signature_denoising import OverlapPatientToDrugModel

##########################################################
#------------ Argparser new version hand made --------------------#
##########################################################
#--------------------- Parse command line arguments ------------------#
ACTIONS = ["run", "specificity", "normal-ref", "signature-diag", "bottleneck", "anchor", "compare",
           "signature-size", "decoder", "vote", "pagerank", "steps", "final", "healthy", "flow", "none"]

parser = argparse.ArgumentParser()
parser.add_argument(
    "action",
    type=str,
    choices=ACTIONS,
    nargs="?",
    default="none",
    help="Action demanded: 'run', 'specificity', 'normal-ref', 'signature-diag', 'bottleneck', 'anchor', 'compare', "
         "'signature-size', 'decoder', 'vote', 'pagerank', 'steps', 'final', or 'none', for informations about each "
         "functions please refer to the README.md file in the root directory of the project."
)
args = parser.parse_args()
action = args.action


#--------------------- Print the action demanded ---------------------#
print(50 * "#")
print(f"Demanded action : {action}")
print(50 * "#")


#############################
#------------ Shared helpers --------------------#
#############################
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
    - graph(type:PPRGraph): Diffusion graph
    - rel(type:numpy.ndarray or None): 'indication' relation vector
    """
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    X, labels, patients, kg, col_nodes = load_inputs(args, cache_dir(args))
    graph = build_ppr_graph(kg, DEFAULT_PPR_RELATIONS)
    rel = indication_vector(kg, args.rel) if hasattr(args, "rel") else None
    return out, X, labels, patients, kg, col_nodes, graph, rel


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
        args.out = f"../results/{name}"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    #############################
    #------------ 1. Loading --------------------#
    #############################
    X, labels, patients, kg, col_nodes, ref = load_inputs(args, cache_dir(args), with_ref=True)
    X_ref = ref["X_ref"]

    #############################
    #------------ 2. Model --------------------#
    #############################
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
    print("Prédictions : maladies", pred["disease_scores"].shape, "| médicaments", pred["drug_scores"].shape)

    #############################
    #------------ 3. Analysis --------------------#
    #############################
    dis_names = kg.names(graph.disease_nodes)
    drug_names = kg.names(pred["drug_nodes"])

    freq = an.disease_frequency(pred["disease_scores"], dis_names, graph.degree[graph.disease_local], args.top_n)
    rho = an.degree_bias(freq)
    print(f"Biais de degré (Spearman fréquence/degré) : {rho:.2f}")
    print(freq.head(8).to_string(index=False))
    pl.plot_degree_bias(freq, rho, fig_path(args, "degree_bias.png"))

    #############################
    #------------ 4. Sub-goals 1 and 2: real vs null controls --------------------#
    #############################
    print("\nÉvaluation (réel vs contrôles nuls) :")
    ev = an.evaluate_vs_nulls(model, X, args.target)
    print(ev.to_string())
    ev.to_csv(out / "evaluation_vs_nulls.csv")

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
    #------------ 6. Cross-validation vs null controls (disease scores) --------------------#
    #############################
    if not args.skip_cv:
        print("\nValidation croisée (réel vs contrôles nuls)...")
        cv = an.cross_validate(X, labels, factory, n_splits=args.n_splits)  # X_ref is passed through factory
        print(cv.groupby("condition")[["balanced_accuracy", "f1_macro"]].agg(["mean", "std"]).round(3))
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
    out, X, labels, _, kg, col_nodes, graph, rel = setup(args)
    dis_names = kg.names(graph.disease_nodes)
    drug_names = kg.names(kg.nodes_of_type(DRUG))
    print("Cibles :")
    dis_t = an.disease_targets(dis_names)
    drg_t = an.drug_targets(drug_names)
    breast = an.target_diseases(dis_names, "breast")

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
#------------ normal-ref: healthy tissue as reference --------------------#
#############################
def cmd_normal_ref(args):
    """
    Healthy breast tissue (Data/normal_<omics>.pkl) as the z-score reference, compared with the
    original cohort reference: signature content, sub-goals 1 and 2, patient specificity, each
    against the null controls. Writes 4 figures and the CSV tables.
    ---
    Input:
    - args (type:argparse.Namespace): Options of the 'normal-ref' command
    ---
    Output:
    - None
    """
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    args.zref, args.tumor_only = "normal", True
    X, labels, _, kg, col_nodes, ref = load_inputs(args, cache_dir(args), with_ref=True)
    X_ref = ref["X_ref"]
    if X_ref is None:
        raise SystemExit("No normal tissue: put normal_<omics>.pkl in the Data/ folder.")
    literature = an.LITERATURE_GENES

    graph = build_ppr_graph(kg, DEFAULT_PPR_RELATIONS)
    rel = indication_vector(kg, args.rel)
    dis_names = kg.names(graph.disease_nodes)
    drug_nodes = kg.nodes_of_type(DRUG)
    tgt = an.target_diseases(dis_names, args.target)
    ref_drugs = an.reference_drugs(kg, graph.disease_nodes, tgt, drug_nodes)
    print(f"{len(tgt)} maladies cibles, {len(ref_drugs)} médicaments de référence ('{args.target}')")
    print("Listes de gènes :")
    sets = an.reference_sets(kg, col_nodes, args.target, literature)
    print("Cibles de spécificité :")
    dis_t = an.disease_targets(dis_names)
    drg_t = an.drug_targets(kg.names(drug_nodes))

    print("\nFigure de contrôle (échelle, ACP) :")
    pl.fig_normal_qc(X, X_ref, labels, fig_path(args, "normal_ref_0_controle.png"))

    summaries, pps, specs = [], [], []
    for name in args.configs:
        cfg = dict(an.NORMAL_REF_CONFIGS[name])
        use_normal = cfg.pop("ref") == "normal"
        print(f"\n=== {name}")
        model = ImprovedPatientToDrugModel(kg, graph, col_nodes, k=args.k, top_n=args.top_n,
                                           degree_correct=args.degree_correct, emb_mode=args.emb_mode, rel=rel,
                                           X_ref=X_ref if use_normal else None, **cfg).fit(X)
        s, pp, sp = an.normal_ref_metrics(model, X, labels, col_nodes, sets, tgt, ref_drugs, dis_t, drg_t)
        summaries.append(s.assign(config=name))
        pps.append(pp.assign(config=name))
        specs.append(sp.assign(config=name))
        print(s.set_index("condition").round(3).to_string())
    summary = pd.concat(summaries, ignore_index=True)
    per_patient = pd.concat(pps, ignore_index=True)
    spec = pd.concat(specs, ignore_index=True)
    summary.to_csv(out / "normal_ref_summary.csv", index=False)
    per_patient.to_csv(out / "normal_ref_per_patient.csv", index=False)
    spec.to_csv(out / "normal_ref_specificity.csv", index=False)
    verdicts = an.specificity_verdicts(spec)
    verdicts.to_csv(out / "normal_ref_verdicts.csv", index=False)

    # Marker genes: z-scores and signatures, cohort reference (original) vs normal tissue (up)
    exts = {"cohorte": SignatureExtractor(args.k, "abs").fit(X),
            "normal": SignatureExtractor(args.k, "up", std_floor_q=0.1).fit(X_ref)}
    markers = an.marker_table(X, labels, kg.names(col_nodes), exts)

    print("\nFigures :")
    if len(markers):
        markers.to_csv(out / "normal_ref_markers.csv", index=False)
        pl.fig_markers(markers, fig_path(args, "normal_ref_1_marqueurs.png"),
                       titles=("réf. = cohorte, |z| (original)", "réf. = tissu normal, gènes ↑"))
    else:
        print("  (aucun gène marqueur trouvé : figure des marqueurs ignorée)")
    pl.fig_normal_summary(summary, per_patient, spec, list(args.configs), len(drug_nodes), len(dis_names),
                          args.target, fig_path(args, "normal_ref_2_resume.png"))
    pl.plot_specificity(spec, fig_path(args, "normal_ref_3_specificite.png"))

    pd.set_option("display.width", 250)
    cols = [c for c in summary.columns if c.startswith("pct_")] + ["hit@10", "breast_rank_median", "median_rank"]
    print("\nRésumé (réel ; entre parenthèses : meilleur contrôle) :")
    real = summary[summary.condition == "real"].set_index("config")[cols]
    null = summary[summary.condition != "real"].groupby("config")[cols]
    best = pd.concat([null.max()[[c for c in cols if c.startswith("pct_") or c.startswith("hit")]],
                      null.min()[["breast_rank_median", "median_rank"]]], axis=1)[cols]
    print(real.round(3).astype(str).add(" (").add(best.loc[real.index].round(3).astype(str)).add(")")
          .to_string())
    print("\nVERDICT de spécificité :")
    print(verdicts.to_string(index=False))


def _setting_name(floor, me, k):
    """
    Short readable name of a signature selection setting.
    ---
    Input:
    - floor (type:float): std_floor_q
    - me (type:float): min_expr
    - k (type:int): Signature size
    ---
    Output:
    - name(type:str): e.g. 'k300 σ≥q0.5 expr≥q0.25'
    """
    return f"k{k} σ≥q{floor:g}" + (f" expr≥q{me:g}" if me > 0 else "")


def cmd_signature_diag(args):
    """
    Diagnostic of the signature selection with the normal tissue reference:
    1. target diseases of every subtype: are they in the diffusion graph, how many genes?
    2. genes that dominate the current signatures (and why: expression tumour / normal, std)
    3. grid over std floor x expression filter x k, without PageRank (fast)
    4. full evaluation (PageRank, sub-goals, specificity vs controls) of the best settings
    ---
    Input:
    - args (type:argparse.Namespace): Options of the 'signature-diag' command
    ---
    Output:
    - None
    """
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    args.zref, args.tumor_only = "normal", True
    X, labels, _, kg, col_nodes, ref = load_inputs(args, cache_dir(args), with_ref=True)
    X_ref = ref["X_ref"]
    if X_ref is None:
        raise SystemExit("No normal tissue: put normal_<omics>.pkl in the Data/ folder.")
    literature = an.LITERATURE_GENES
    gene_names = kg.names(col_nodes).astype(str)
    graph = build_ppr_graph(kg, DEFAULT_PPR_RELATIONS)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    print("\n1. Maladies cibles des sous-types (absentes du graphe de diffusion = jamais scorées) :")
    rep_t = an.target_disease_report(kg, graph)
    rep_t.to_csv(out / "target_diseases.csv", index=False)
    print(rep_t.to_string(index=False) if len(rep_t) else "  aucune")

    print("Listes de gènes :")
    sets = an.reference_sets(kg, col_nodes, args.target, literature)

    print(f"\n2. Gènes qui dominent la signature actuelle ({_setting_name(0.1, 0, args.k)}) :")
    cur = SignatureExtractor(args.k, "up", 0.0, 0.1).fit(X_ref)
    tops = an.dominant_genes(X, cur, gene_names, sets)
    tops.to_csv(out / "dominant_genes_current.csv", index=False)
    print(tops.head(25).to_string(index=False))

    print("\n3. Grille de réglages (sans PageRank) :")
    grid = an.signature_grid(X, X_ref, labels, gene_names, sets, ks=tuple(args.ks), floors=tuple(args.floors),
                             min_exprs=tuple(args.min_exprs))
    grid.to_csv(out / "signature_grid.csv", index=False)
    pl.fig_signature_grid(grid, fig_path(args, "signature_diag_1_grille.png"))
    key = "marker_recall" if grid["marker_recall"].notna().any() else \
        next(c for c in grid.columns if c.startswith("enrich_"))
    grid = grid.sort_values([key, "subtype_spec"], ascending=False)
    print(grid.round(3).to_string(index=False))

    current = (0.1, 0.0, args.k)
    best = [tuple(r) for r in grid[["std_floor_q", "min_expr", "k"]].itertuples(index=False)
            if tuple(r) != current][:args.n_best]
    for floor, me, k in best[:1]:
        name = _setting_name(floor, me, int(k))
        print(f"\nGènes qui dominent la signature du meilleur réglage ({name}) :")
        ext = SignatureExtractor(int(k), "up", me, floor).fit(X_ref)
        tb = an.dominant_genes(X, ext, gene_names, sets)
        tb.to_csv(out / "dominant_genes_best.csv", index=False)
        print(tb.head(25).to_string(index=False))

    print(f"\n4. Évaluation complète (PageRank) : original, réglage actuel et {len(best)} meilleur(s) réglage(s)")
    rel = indication_vector(kg, args.rel)
    dis_names = kg.names(graph.disease_nodes)
    drug_nodes = kg.nodes_of_type(DRUG)
    tgt = an.target_diseases(dis_names, args.target)
    ref_drugs = an.reference_drugs(kg, graph.disease_nodes, tgt, drug_nodes)
    dis_t = an.disease_targets(dis_names)
    drg_t = an.drug_targets(kg.names(drug_nodes))
    corr = {"min_disease_genes": args.min_disease_genes, "drug_correct": "null_z"}
    configs = {"cohorte (original)": dict(X_ref=None, sig_mode="abs", k=args.k)}
    for floor, me, k in [current] + best:
        configs[_setting_name(floor, me, int(k))] = dict(X_ref=X_ref, sig_mode="up", k=int(k), std_floor_q=floor,
                                                         min_expr=me, **corr)
    summaries, pps, specs = [], [], []
    for name, kw in configs.items():
        print(f"\n=== {name}")
        model = ImprovedPatientToDrugModel(kg, graph, col_nodes, top_n=args.top_n, degree_correct=args.degree_correct,
                                           emb_mode=args.emb_mode, rel=rel, **kw).fit(X)
        s, pp, sp = an.normal_ref_metrics(model, X, labels, col_nodes, sets, tgt, ref_drugs, dis_t, drg_t)
        summaries.append(s.assign(config=name))
        pps.append(pp.assign(config=name))
        specs.append(sp.assign(config=name))
        print(s.set_index("condition").round(3).to_string())
    summary = pd.concat(summaries, ignore_index=True)
    spec = pd.concat(specs, ignore_index=True)
    summary.to_csv(out / "signature_diag_summary.csv", index=False)
    spec.to_csv(out / "signature_diag_specificity.csv", index=False)
    verdicts = an.specificity_verdicts(spec)
    verdicts.to_csv(out / "signature_diag_verdicts.csv", index=False)
    print("\nFigures :")
    pl.fig_normal_summary(summary, pd.concat(pps, ignore_index=True), spec, list(configs), len(drug_nodes),
                          len(dis_names), args.target, fig_path(args, "signature_diag_2_resume.png"))
    pl.plot_specificity(spec, fig_path(args, "signature_diag_3_specificite.png"))
    print("\nVERDICT de spécificité :")
    print(verdicts.to_string(index=False))


def cmd_bottleneck(args):
    """
    At which stage is the patient's information lost? For every configuration and every stage
    (expression, signature, disease scores, pseudo-disease, drug scores): PAM50 subtype predicted
    in cross-validation and similarity between patients, real signatures vs null controls.
    Plus the TxGNN decoder alone on real disease nodes. One figure.
    ---
    Input:
    - args (type:argparse.Namespace): Options of the 'bottleneck' command
    ---
    Output:
    - None
    """
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    args.zref, args.tumor_only = "normal", True
    X, labels, _, kg, col_nodes, ref = load_inputs(args, cache_dir(args), with_ref=True)
    X_ref = ref["X_ref"]
    graph = build_ppr_graph(kg, DEFAULT_PPR_RELATIONS)
    rel = indication_vector(kg, args.rel)
    drug_nodes = kg.nodes_of_type(DRUG)
    tgt = an.target_diseases(kg.names(graph.disease_nodes), args.target)
    ref_drugs = an.reference_drugs(kg, graph.disease_nodes, tgt, drug_nodes)
    print(f"{len(ref_drugs)} médicaments de référence ('{args.target}')")

    configs = {"original (réf. cohorte)": dict(X_ref=None, sig_mode="abs")}
    if X_ref is not None:
        configs["réf. tissu sain"] = dict(X_ref=X_ref, sig_mode="up", std_floor_q=args.std_floor_q,
                                          min_disease_genes=args.min_disease_genes, drug_correct="null_z")
    else:
        print("⚠️ no normal tissue: only the original version is analysed")
    stages, decs = [], []
    for name, kw in configs.items():
        print(f"\n=== {name}")
        model = ImprovedPatientToDrugModel(kg, graph, col_nodes, k=args.k, top_n=args.top_n,
                                           degree_correct=args.degree_correct, emb_mode=args.emb_mode, rel=rel,
                                           **kw).fit(X)
        st, dec = an.bottleneck_metrics(model, X, labels, col_nodes, ref_drugs, rel)
        stages.append(st.assign(config=name))
        decs.append(dec.assign(config=name))
    stages = pd.concat(stages, ignore_index=True)
    dec_pipe = pd.concat(decs, ignore_index=True)
    dec_nodes = an.decoder_real_nodes(kg, ref_drugs, rel, args.target) if len(ref_drugs) else pd.DataFrame(
        columns=["input", "kind", "median_rank"])
    stages.to_csv(out / "bottleneck_stages.csv", index=False)
    dec_pipe.to_csv(out / "bottleneck_decoder_pipeline.csv", index=False)
    dec_nodes.to_csv(out / "bottleneck_decoder_nodes.csv", index=False)

    pd.set_option("display.width", 220)
    keys = [k for k, _ in an.STAGES]
    print("\nSous-type PAM50 retrouvé (balanced accuracy CV ; hasard = "
          f"{1 / len(set(labels)):.2f}) :")
    print(stages.pivot_table(index=["config", "condition"], columns="stage", values="balanced_accuracy")
          .reindex(columns=keys).round(3).to_string())
    print("\nRessemblance entre patientes (Spearman moyen ; 1 = tout le monde a la même sortie) :")
    print(stages.pivot_table(index=["config", "condition"], columns="stage", values="similarity")
          .reindex(columns=keys).round(3).to_string())
    print("\nDécodeur seul (rang médian des médicaments de référence) :")
    print(pd.concat([dec_nodes[["input", "median_rank"]],
                     dec_pipe.assign(input="pseudo-maladie " + dec_pipe["config"] + " / " + dec_pipe["condition"])
                     [["input", "median_rank"]]]).round(0).to_string(index=False))
    print("\nFigure :")
    pl.fig_bottleneck(stages, dec_pipe, dec_nodes, an.STAGES, len(set(labels)), len(drug_nodes),
                      fig_path(args, "bottleneck.png"))


#############################
#------------ anchor: anchored variant retested --------------------#
#############################
def cmd_anchor(args):
    """
    Anchored variant (start from a real disease node, move it with the patient's deviation) vs the
    pipeline without anchor, with the normal tissue reference. For every anchor and lam: rank of the
    breast drugs, AUROC anti-HER2 / hormono and similarity of the drug lists, real vs null controls.
    ---
    Input:
    - args (type:argparse.Namespace): Options of the 'anchor' command
    ---
    Output:
    - None
    """
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    args.zref, args.tumor_only = "normal", True
    X, labels, _, kg, col_nodes, ref = load_inputs(args, cache_dir(args), with_ref=True)
    X_ref = ref["X_ref"]
    if X_ref is None:
        raise SystemExit("No normal tissue: put normal_<omics>.pkl in the Data/ folder.")
    graph = build_ppr_graph(kg, DEFAULT_PPR_RELATIONS)
    rel = indication_vector(kg, args.rel)
    drug_nodes = kg.nodes_of_type(DRUG)
    tgt = an.target_diseases(kg.names(graph.disease_nodes), args.target)
    ref_drugs = an.reference_drugs(kg, graph.disease_nodes, tgt, drug_nodes)
    print(f"{len(ref_drugs)} médicaments de référence ('{args.target}')")
    drg_t = an.drug_targets(kg.names(drug_nodes))

    # Base model = best setting so far (normal tissue, over-expressed genes), WITHOUT anchor
    model = ImprovedPatientToDrugModel(kg, graph, col_nodes, k=args.k, top_n=args.top_n,
                                       degree_correct=args.degree_correct, emb_mode=args.emb_mode, rel=rel,
                                       X_ref=X_ref, sig_mode="up", std_floor_q=args.std_floor_q,
                                       min_disease_genes=args.min_disease_genes,
                                       drug_correct=args.drug_correct).fit(X)
    anchors = {"breast cancer": None}
    if "subtype_pred" in args.anchors:  # honest subtype anchor: PAM50 predicted out of fold, not the true one
        pred_st = an.predict_subtypes_cv(X, labels, args.n_splits)
        print(f"Sous-type prédit hors pli : balanced accuracy = "
              f"{balanced_accuracy_score(labels, pred_st):.3f}")
        anchors["sous-type prédit"] = pred_st
    print("\nComparaison des variantes :")
    summary, spec = an.anchor_comparison(model, X, labels, drg_t, ref_drugs, anchors, args.lams, top=args.top)
    summary.to_csv(out / "anchor_summary.csv", index=False)
    spec.to_csv(out / "anchor_specificity.csv", index=False)
    verdicts = an.specificity_verdicts(spec)
    verdicts.to_csv(out / "anchor_verdicts.csv", index=False)

    pd.set_option("display.width", 220)
    print("\nRang médian des médicaments du sein et ressemblance des listes, réel vs contrôles :")
    shown = summary.assign(lam=summary["lam"].map(lambda v: "-" if pd.isna(v) else f"{v:g}"))
    piv = shown.pivot_table(index=["anchor", "lam"], columns="condition", values=["median_rank", "list_similarity"],
                            sort=False)
    print(piv.round(3).to_string())
    print("\nVERDICT de spécificité (médicaments) :")
    print(verdicts.to_string(index=False))
    print("\nFigure :")
    pl.fig_anchor(summary, spec, len(drug_nodes), fig_path(args, "anchor.png"))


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
    # Tumours only + normal tissue apart
    args.zref, args.tumor_only = "normal", True
    X, labels, _, kg, col_nodes, ref = load_inputs(args, cache_dir(args), with_ref=True)
    X_orig_fit = np.vstack([X, ref["X_excluded"]])  # what the original version saw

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
                                          drug_correct=cfg["drug_correct"], std_floor_q=cfg["std_floor_q"])

    res, cvs = [], []
    for name, cfg in configs:
        print(f"\n=== {name}")
        model = make_model(cfg, fit_ref(cfg)).fit(X)
        df, n_ref, n_drugs = an.compare_step(model, X, labels, tgt, args.top_n)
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
    print(f"\n{n_ref} médicaments de référence. Figures :")
    pl.fig_diseases(res, steps, args.target, fig_path(args, "compare_1_maladies.png"))
    pl.fig_drugs(res, steps, n_drugs, fig_path(args, "compare_2_medicaments.png"))
    if cvs:
        cv = pd.concat(cvs, ignore_index=True)
        cv.to_csv(out / "compare_versions_cv.csv", index=False)
        pl.fig_cv(cv, steps, len(np.unique(labels)), fig_path(args, "compare_3_cv.png"))

    pd.set_option("display.width", 220)
    print("\nRésumé (réel) :")
    cols = ["hit@3", "hit@10", "median_rank", "disease_subtype_spec", "jaccard_top20_spec", "degree_bias_rho"]
    print(res[res.condition == "real"].set_index("step")[cols].round(3).to_string())


#############################
#------------ signature-size --------------------#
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
    print("\nBalanced accuracy moyenne (CV) selon k :")
    print(res.pivot_table(index="k", columns="condition", values="balanced_accuracy").round(3).to_string())
    print("\nC choisi (médiane sur les plis) :")
    print(res.pivot_table(index="k", columns="condition", values="C", aggfunc="median").to_string())
    print(f"\nFigure : {fig_path(args, f'signature_size{tag}.png').resolve()}")


#############################
#------------ decoder --------------------#
#############################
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
    tgt = an.target_diseases(kg.names(graph.disease_nodes), args.target)
    ref_drugs = an.reference_drugs(kg, graph.disease_nodes, tgt, kg.nodes_of_type(DRUG))
    print(f"{len(ref_drugs)} médicaments de référence")
    res = an.decoder_real_nodes(kg, ref_drugs, rel, args.target, args.n_random)
    res.to_csv(out / "decoder_diagnostic.csv", index=False)
    print(res.to_string(index=False))


#############################
#------------ vote / pagerank: best model (PCA shrinked + healthy tissue) --------------------#
#############################
def best_model_inputs(args) -> dict:
    """
    Data of the best model so far (healthy tissue reference, tumours only, drug pool), and the
    targets of sub-goals 1 and 2. Shared by the 'vote' and 'pagerank' actions.
    ---
    Input:
    - args (type:argparse.Namespace): Options (drug_pool, target, rel, ...); args.out gets '_indicated'
    ---
    Output:
    - inp(type:dict): out, X, labels, kg, col_nodes, X_ref, graph, rel, drug_nodes, tgt, ref_drugs, dis_t, drg_t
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
    print(f"{len(tgt)} maladies cibles, {len(ref_drugs)} médicaments de référence ('{args.target}')")
    print("Cibles de spécificité :")
    return dict(out=out, X=X, labels=np.asarray(labels), kg=kg, col_nodes=col_nodes, X_ref=ref["X_ref"], graph=graph,
                rel=rel, drug_nodes=drug_nodes, dis_names=dis_names, tgt=tgt, ref_drugs=ref_drugs,
                dis_t=an.disease_targets(dis_names), drg_t=an.drug_targets(kg.names(drug_nodes)))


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
    ppr = {"degree_correct": args.degree_correct, **ppr}
    return OverlapPatientToDrugModel(inp["kg"], inp["graph"], inp["col_nodes"], k=args.k, top_n=args.top_n,
                                     emb_mode=args.emb_mode, rel=inp["rel"], X_ref=inp["X_ref"], r=args.r,
                                     sig_mode="abs", seed_weight=args.seed_weight, std_floor_q=args.std_floor_q,
                                     drug_correct=args.drug_correct,
                                     **ppr).fit(inp["X"] if X_fit is None else X_fit)


def run_vote_comparison(args, inp: dict, model, name: str, title: str):
    """
    Pseudo-disease vs disease vote on one fitted model: CSV tables, printed summary and figure.
    ---
    Input:
    - args (type:argparse.Namespace): Options (vote_ns, drug_pool, fig_dir, out)
    - inp (type:dict): Output of best_model_inputs
    - model (type:ImprovedPatientToDrugModel): Fitted model
    - name (type:str): Prefix of the output files
    - title (type:str): Description of the model (figure title)
    ---
    Output:
    - None
    """
    out = inp["out"]
    print("\nComparaison pseudo-maladie / vote :")
    summary, spec = an.vote_comparison(model, inp["X"], inp["labels"], inp["drg_t"], inp["ref_drugs"], args.vote_ns)
    summary.to_csv(out / f"{name}_summary.csv", index=False)
    spec.to_csv(out / f"{name}_specificity.csv", index=False)
    verdicts = an.specificity_verdicts(spec)
    verdicts.to_csv(out / f"{name}_verdicts.csv", index=False)
    ceiling = an.vote_ceiling_rank(model, inp["ref_drugs"])

    pd.set_option("display.width", 220)
    print("\nRésumé (réel / gènes au hasard / même degré) :")
    print(summary.pivot_table(index="method", columns="condition", sort=False,
                              values=["median_rank", "recall@50", "bacc_drugs", "list_similarity"]).round(3).to_string())
    print(f"Plafond (vrai nœud '{an.CEILING_NODE}') : rang médian {ceiling:.0f} sur {len(inp['drug_nodes'])}")
    print("\nVERDICT de spécificité (médicaments) :")
    print(verdicts.to_string(index=False))
    pool = "médicaments indiqués" if args.drug_pool == "indicated" else "tous les médicaments"
    pl.fig_vote(summary, spec, len(inp["drug_nodes"]), len(set(inp["labels"])), ceiling,
                fig_path(args, f"{name}.png"), f"Vote des maladies vs pseudo-maladie — {title} — {pool}",
                ceiling_node=an.CEILING_NODE)


def cmd_vote(args):
    """
    Drug scores without pseudo-disease: every top disease of the PageRank is decoded separately and
    the diseases vote (model.py, section 4 ter), compared with the pseudo-disease on the best model,
    with the PageRank used so far. One PageRank per condition, every method only changes the last step.
    ---
    Input:
    - args (type:argparse.Namespace): Options of the 'vote' command
    ---
    Output:
    - None
    """
    inp = best_model_inputs(args)
    model = best_model(args, inp)
    run_vote_comparison(args, inp, model, "vote_vs_pseudo", "PCA shrinked + tissu sain, z signé, null_z")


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
            print(f"  lu depuis {[f.name for f in files]} (force=True pour recalculer)")
            return tables
        print("  fichiers existants obtenus avec d'autres réglages : recalcul")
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

    print("\n1. Grille de réglages du PageRank (un PageRank par α, corrections rejouées dessus) :")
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
    print("\nRéglages classés (score = écart au meilleur contrôle, contrôles comptés au moins à 0.5) :")
    print(choice.round(3).to_string(index=False))
    cands = choice.head(args.n_candidates)
    names = list(cands["config"])
    print(f"\n-> meilleurs réglages : {names}   (actuel : {current})")

    print("\nFigures :")
    pl.fig_pagerank_grid(res, spec, choice, current, len(inp["drug_nodes"]), len(inp["dis_names"]),
                         fig_path(args, "pagerank_1_grille.png"))

    models = {n: best_model(args, inp, **an.ppr_model_kwargs(r["correction"], float(r["alpha"]),
                                                              int(r["min_disease_genes"])))
              for n, (_, r) in zip(names, cands.iterrows())}
    print("\n2. Maladies qui sortent du PageRank (patientes réelles) :")
    tops = {current: an.real_top_diseases(model, X), **{n: an.real_top_diseases(m, X) for n, m in models.items()}}
    table = an.top_disease_table(tops, inp["dis_names"], g.degree[g.disease_local], list(dict.fromkeys(tops)),
                                 n=args.n_show)
    table.to_csv(out / "pagerank_top_diseases.csv", index=False)
    print(table.round(1).to_string(index=False))
    titles = {current: f"actuel : {current}", **{n: f"n°{i + 1} : {n}" for i, n in enumerate(names)}}
    pl.fig_top_diseases(table, fig_path(args, "pagerank_2_maladies.png"), titles=titles)

    print(f"\n3. Pseudo-maladie vs vote ({args.vote_ns} maladies) pour les réglages {names} :")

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
    print("\nRésumé (réel / gènes au hasard / même degré) :")
    print(summary.pivot_table(index=["pagerank", "method"], columns="condition", sort=False,
                              values=["median_rank", "bacc_drugs", "list_similarity"]).round(3).to_string())
    print(f"Plafond (vrai nœud '{an.CEILING_NODE}') : rang médian {ceiling:.0f} sur {len(inp['drug_nodes'])}")
    print("\nVERDICT de spécificité (médicaments) :")
    print(verdicts.to_string(index=False))
    pool = "médicaments indiqués" if args.drug_pool == "indicated" else "tous les médicaments"
    pl.fig_vote_n(summary, vspec, len(inp["drug_nodes"]), len(set(inp["labels"])), ceiling,
                  fig_path(args, "pagerank_3_vote.png"),
                  f"Vote des maladies selon le PageRank — PCA shrinked + tissu sain, z signé, null_z — {pool}",
                  ceiling_node=an.CEILING_NODE)


def cmd_steps(args):
    """
    Ablation en trois etapes sur le meilleur modele (PCA shrinked + tissu sain + z signe + null_z) :
    original, puis PageRank corrige, puis vote des maladies. Une seule figure, pensee pour le rapport :
    elle montre ce que chaque correction apporte, et sur quoi elle n'apporte rien.
    ---
    Input:
    - args (type:argparse.Namespace): Options of the 'steps' command
    ---
    Output:
    - None
    """
    inp = best_model_inputs(args)
    out = inp["out"]
    steps = [(n, tuple(p), d) for n, p, d in args.steps]
    names = [n for n, _, _ in steps]

    print(f"\nAblation en {len(steps)} etapes (vote sur {args.vote_n} maladies) :")
    summary, spec = cached_tables(
        [out / "steps_summary.csv", out / "steps_specificity.csv"],
        lambda: an.improvement_steps(lambda **kw: best_model(args, inp, **kw), inp["X"], inp["labels"],
                                     inp["tgt"], inp["ref_drugs"], inp["dis_t"], inp["drg_t"],
                                     steps=steps, vote_n=args.vote_n),
        args.force, valid=lambda t: list(dict.fromkeys(t[0]["step"])) == names)
    verdicts = an.specificity_verdicts(spec)
    verdicts.to_csv(out / "steps_verdicts.csv", index=False)
    ceiling = an.vote_ceiling_rank(best_model(args, inp, **an.ppr_model_kwargs(*steps[-1][1])),
                                   inp["ref_drugs"])

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    cols = ["hit@10", "breast_rank_median", "median_rank", "list_similarity", "bacc_drugs"]
    print("\nResume (reel / genes au hasard / memes degres) :")
    print(summary.pivot_table(index="step", columns="condition", values=cols, sort=False).round(3).to_string())
    print(f"Plafond (vrai noeud '{an.CEILING_NODE}') : rang median {ceiling:.0f} sur {len(inp['drug_nodes'])}")
    print("\nVERDICT de specificite :")
    print(verdicts.to_string(index=False))
    print("\nFigure :")
    pl.fig_steps(summary, spec, names, len(inp["drug_nodes"]), len(inp["dis_names"]), args.vote_n,
                 fig_path(args, "steps.png"), ceiling=ceiling, ceiling_node=an.CEILING_NODE,
                 conclusion=args.conclusion)


def cmd_final(args):
    """
    Evaluation finale hors echantillon : validation croisee en n_splits plis sur la pipeline ENTIERE.
    Pour chaque pli le modele (statistiques de cohorte, base PCA, statistiques nulles) est ajuste sur
    les patientes d'entrainement seulement, puis applique aux patientes laissees de cote. Les
    predictions hors pli sont mises bout a bout : une prediction par patiente, par un modele qui ne
    l'a jamais vue. Une figure, les memes 3 configurations que l'action 'steps'.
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

    print(f"\nValidation croisee {args.n_splits} plis sur la pipeline entiere "
          f"(vote sur {args.vote_n} maladies) :")

    def compute():
        """K-fold predictions, then the metrics on the pooled out-of-fold predictions."""
        preds, model = an.holdout_predictions(
            lambda Xf, **kw: best_model(args, inp, X_fit=Xf, **kw), inp["X"], inp["labels"],
            configs=configs, n_splits=args.n_splits, vote_n=args.vote_n)
        su, sp = an.holdout_metrics(preds, inp["labels"], inp["tgt"], inp["ref_drugs"],
                                    inp["dis_t"], inp["drg_t"])
        return su, sp

    summary, spec = cached_tables([out / "final_summary.csv", out / "final_specificity.csv"],
                                  compute, args.force,
                                  valid=lambda t: list(dict.fromkeys(t[0]["config"])) == names)
    verdicts = an.specificity_verdicts(spec)
    verdicts.to_csv(out / "final_verdicts.csv", index=False)
    ceiling = an.vote_ceiling_rank(best_model(args, inp, **an.ppr_model_kwargs(*configs[-1][1])),
                                   inp["ref_drugs"])

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    cols = ["pam50_diseases", "pam50_drugs", "hit@10", "breast_rank_median", "median_rank",
            "list_similarity"]
    print("\nResume hors echantillon (reel / genes au hasard / memes degres) :")
    print(summary.pivot_table(index="config", columns="condition", values=cols,
                              sort=False).round(3).to_string())
    print(f"Hasard : balanced accuracy {1 / len(set(inp['labels'])):.2f}, "
          f"rang medicament {len(inp['drug_nodes']) / 2:.0f}")
    print(f"Plafond (vrai noeud '{an.CEILING_NODE}') : rang median {ceiling:.0f} "
          f"sur {len(inp['drug_nodes'])}")
    print("\nVERDICT de specificite (hors echantillon) :")
    print(verdicts.to_string(index=False))
    print("\nFigure :")
    pl.fig_final(summary, spec, names, len(inp["drug_nodes"]), len(inp["dis_names"]),
                 len(set(inp["labels"])), args.n_splits, fig_path(args, "final.png"),
                 ceiling=ceiling, ceiling_node=an.CEILING_NODE)


#############################
#------------ Settings of every action --------------------#
#############################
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
)


#############################
#------------ Healthy tissue reference (figure of the report) --------------------#
#############################
HEALTHY_CONFIGS = ["cohorte (original)", "normal |z|"]   # keys of analysis.NORMAL_REF_CONFIGS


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
    print("\nResume (reel / genes au hasard / memes degres) :")
    print(summary.pivot_table(index="config", columns="condition", values=cols,
                              sort=False).round(3).to_string())
    print(f"Hasard : rang maladie {len(inp['dis_names']) / 2:.0f}, "
          f"rang medicament {len(inp['drug_nodes']) / 2:.0f}")
    print("\nVERDICT de specificite :")
    print(verdicts.to_string(index=False))
    print("\nFigure :")
    pl.fig_healthy(summary, spec, names, len(inp["drug_nodes"]), len(inp["dis_names"]),
                   fig_path(args, "healthy.png"), gene_set=args.gene_set)



#############################
#------------ Information flow along the pipeline (figure of the report) --------------------#
#############################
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

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    for col in ("balanced_accuracy", "similarity"):
        print(f"\n{col} (signature reelle) :")
        real = stages[stages.condition == "real"]
        print(real.pivot_table(index="config", columns="stage", values=col, sort=False)
              .reindex(columns=[k for k, _ in an.FLOW_STAGES]).round(3).to_string())
    print(f"Hasard : balanced accuracy {1 / len(set(inp['labels'])):.2f}")
    print("\nFigure :")
    pl.fig_flow(stages, names, [k for k, _ in an.FLOW_STAGES], [l for _, l in an.FLOW_STAGES],
                len(set(inp["labels"])), fig_path(args, "flow.png"))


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
    "specificity": dict(
        **DATA_SETTINGS, **MODEL_SETTINGS,
        out="../results/specificity",
        emb_mode="mix",
        configs=list(an.SPECIFICITY_CONFIGS),
    ),
    "normal-ref": dict(
        **DATA_SETTINGS, **MODEL_SETTINGS,
        out="../results/normal_ref",
        emb_mode="mix",
        configs=list(an.NORMAL_REF_CONFIGS),  # see analysis.NORMAL_REF_CONFIGS
        align_normals=True,       # remove the global tumour / normal offset (separate normalisations)
    ),
    "signature-diag": dict(
        **DATA_SETTINGS, **MODEL_SETTINGS,
        out="../results/signature_diag",
        emb_mode="mix",
        ks=[100, 300],                    # signature sizes of the grid (k=100 must stay: current setting)
        floors=[0.0, 0.1, 0.25, 0.5],     # std_floor_q
        min_exprs=[0.0, 0.25, 0.5],       # min_expr: genes under this quantile of NORMAL expression excluded
        n_best=2,                         # best settings evaluated with the PageRank
        min_disease_genes=3,              # 5 removed the Basal target disease itself
        align_normals=True,
    ),
    "bottleneck": dict(
        **DATA_SETTINGS, **MODEL_SETTINGS,
        out="../results/bottleneck",
        emb_mode="mix",
        std_floor_q=0.1,                  # best compromise found by signature-diag
        min_disease_genes=3,
        align_normals=True,
    ),
    "anchor": dict(
        **DATA_SETTINGS, **MODEL_SETTINGS,
        out="../results/anchor",
        emb_mode="mix",
        anchors=["breast", "subtype_pred"],  # 'breast cancer' node for all, or node of the PREDICTED subtype
        lams=[0, 0.25, 0.5, 1, 2],           # weight of the patient's deviation (0 = anchor only)
        std_floor_q=0.1,                     # same base model as bottleneck
        min_disease_genes=3,
        drug_correct="null_z",
        top=20,                              # size of the top-N drug lists
        n_splits=5,                          # folds of the predicted subtype
        align_normals=True,
    ),
    "compare": dict(
        **DATA_SETTINGS, **MODEL_SETTINGS,
        out="../results/compare",
        emb_mode="mix",
        cv=False,                 # add the subtype CV for every step (slow)
        n_splits=5,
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
    "decoder": dict(
        data_dir="../Data",
        target="breast",
        n_random=200,
        out="../results/decoder",
    ),
    "vote": dict(
        **DATA_SETTINGS, **MODEL_SETTINGS,
        out="../results/vote",              # '_indicated' added when drug_pool = 'indicated'
        **BEST_MODEL_SETTINGS,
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
        force=False,                        # True: recompute even if the CSV tables exist
    ),
    "steps": dict(
        **DATA_SETTINGS, **MODEL_SETTINGS,
        out="../results/steps",             # '_indicated' added when drug_pool = 'indicated'
        **{**BEST_MODEL_SETTINGS, "vote_ns": None},
        # (name, PageRank settings, drug step): each line adds ONE change to the previous one
        steps=[("original", ("stationary", 0.15, 0), "pseudo"),
               ("+ PageRank corrigé", ("null_z", 0.5, 3), "pseudo"),
               ("+ vote des maladies", ("null_z", 0.5, 3), "vote")],
        vote_n=200,                         # voting diseases at the last step (best of the pagerank run)
        conclusion=None,                    # first line of the figure title (None = default sentence)
        force=False,
    ),
    "final": dict(
        **DATA_SETTINGS, **MODEL_SETTINGS,
        out="../results/final",             # '_indicated' added when drug_pool = 'indicated'
        **{**BEST_MODEL_SETTINGS, "vote_ns": None},
        steps=an.HOLDOUT_CONFIGS,           # same 3 configurations as the 'steps' action
        n_splits=5,                         # folds of the held-out evaluation
        vote_n=200,                         # voting diseases at the 'vote' configuration
        force=False,
    ),
    "flow": dict(
        **DATA_SETTINGS, **MODEL_SETTINGS,
        out="../results/flow",              # '_indicated' added when drug_pool = 'indicated'
        **{**BEST_MODEL_SETTINGS, "vote_ns": None},
        steps=an.HOLDOUT_CONFIGS,           # same 3 configurations as 'steps' and 'final'
        vote_n=200,                         # voting diseases at the 'vote' configuration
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
    "specificity": cmd_specificity,
    "normal-ref": cmd_normal_ref,
    "signature-diag": cmd_signature_diag,
    "bottleneck": cmd_bottleneck,
    "anchor": cmd_anchor,
    "compare": cmd_compare,
    "signature-size": cmd_signature_size,
    "decoder": cmd_decoder,
    "vote": cmd_vote,
    "pagerank": cmd_pagerank,
    "steps": cmd_steps,
    "final": cmd_final,
    "healthy": cmd_healthy,
    "flow": cmd_flow,
}


#############################
#------------ Run the action demanded --------------------#
#############################
if __name__ == "__main__":
    if action == "none":
        print("No action demanded. Please refer to the README.md file in the root directory of the project.")
    else:
        ACTION_FUNCTIONS[action](argparse.Namespace(**ACTION_SETTINGS[action]))
