"""
Single entry point of the project: one action per experiment.

    python main.py <action>

Actions
    run                   full pipeline on one configuration
    specificity           MAIN QUESTION: is the prediction specific to the patient?
    normal-ref            healthy tissue (Data/normal_<omics>.pkl) as z-score reference vs cohort
    bottleneck            at which stage the patient's information is lost (one figure)
    signature-diag        which genes dominate the normal-reference signatures, and which selection
                          settings bring the marker genes back (then PageRank on the best ones)
    compare               before / after comparison, one improvement at a time
    signature-size        signature size (k = 10 ... 5000) vs raw expression
    signature-validation  does the signature contain breast cancer genes?
    experiments           grid over k / degree correction / top_n / pseudo-disease
    anchor-grid           anchored variant (anchor + lam * patient's own deviation)
    decoder               diagnostic of the TxGNN decoder on real disease nodes
    summary               summary figures from the CSV files already produced
    none                  do nothing (default)

The settings of every action are defined in ACTION_SETTINGS at the end of this file.

Run from ML_MCL_Project/Pipeline. By default the data are read in ../Data, the tables are
written in ../results/<experiment>/ and the figures in ../figures/<experiment>/.

Examples
    python main.py run                          # original pipeline on the real data
    python main.py specificity                  # main question
    python main.py normal-ref                   # healthy tissue as reference (figures in ../figures/normal_ref)

Code organisation
    load_data.py   reading of the files (TxGNN graph, omics, normal tissue)
    clean_data.py  ids -> genes, patients x genes matrix, tumour / normal (load_inputs)
    model.py       signature -> PageRank -> pseudo-disease -> decoder (+ improved version)
    analysis.py    metrics, null controls, evaluation, cross-validation, experiments
    plotting.py    all the figures
    tools.py       small computation helpers
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import analysis as an
import plotting as pl
from clean_data import load_inputs
from load_data import DRUG, load_kg
from model import (DEFAULT_PPR_RELATIONS, ImprovedPatientToDrugModel, PatientToDrugModel,
                   SignatureExtractor, build_ppr_graph, indication_vector)

##########################################################
#------------ Argparser new version hand made --------------------#
##########################################################
#--------------------- Parse command line arguments ------------------#
ACTIONS = ["run", "specificity", "normal-ref", "signature-diag", "bottleneck", "compare", "signature-size", "signature-validation",
           "experiments", "anchor-grid", "decoder", "summary", "none"]

parser = argparse.ArgumentParser()
parser.add_argument(
    "action",
    type=str,
    choices=ACTIONS,
    nargs="?",
    default="none",
    help="Action demanded: 'run', 'specificity', 'normal-ref', 'signature-diag', 'bottleneck', 'compare', 'signature-size', 'signature-validation', "
         "'experiments', 'anchor-grid', 'decoder', 'summary', or 'none', for informations about each "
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
                                          drug_correct=args.drug_correct, std_floor_q=args.std_floor_q, **common)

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
    X, labels, _, kg, col_nodes, expected, ref = load_inputs(args, cache_dir(args), with_ref=True)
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
    X, labels, _, kg, col_nodes, expected, ref = load_inputs(args, cache_dir(args), with_ref=True)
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
    X, labels, _, kg, col_nodes, _, ref = load_inputs(args, cache_dir(args), with_ref=True)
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
    X, labels, _, kg, col_nodes, expected, ref = load_inputs(args, cache_dir(args), with_ref=True)
    X_orig_fit = np.vstack([X, ref["X_excluded"]])  # what the original version saw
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
                                          drug_correct=cfg["drug_correct"], std_floor_q=cfg["std_floor_q"])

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
        raise FileNotFoundError(f"{res / sub / name} not found: run the corresponding command first")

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
#------------ Settings of every action --------------------#
#############################
# Shared data settings (formerly add_data_args)
DATA_SETTINGS = dict(data_dir="../Data", omics=["transcriptomics"], mapping_csv=None,
                     fig_dir="../figures")
# Shared model settings (formerly add_model_args)
MODEL_SETTINGS = dict(k=100, top_n=10, degree_correct="stationary", rel="auto", target="breast")

ACTION_SETTINGS = {
    "run": dict(
        **DATA_SETTINGS, **MODEL_SETTINGS,
        out=None,                 # None: ../results/run or ../results/improved (chosen in cmd_run)
        min_expr=0.0,             # exclude the genes whose mean expression is under this quantile
        seed_weight="uniform",    # "uniform" or "z" (every start gene weighs its |z| in the PageRank)
        drug_pool="all",          # "all" or "indicated" (rank only among drugs with an indication)
        emb_mode="mix",           # "genes", "diseases" or "mix"
        n_splits=5,
        skip_cv=False,
        cv_baseline=False,        # add raw expression and binary signature to the CV
        # Improvements (defaults = original version)
        zref="cohort",            # "cohort" (original) or "normal" (normal tissue, if present)
        tumor_only=False,         # exclude normal tissue from the patients
        sig_mode="abs",           # "abs", "up" or "down"
        alpha=0.15,               # PageRank restart probability
        min_disease_genes=0,      # ignore the diseases linked to < n genes
        drug_correct="none",      # "none" or "null_z"
        std_floor_q=0.0,          # floor of the reference std (quantile; 0.1 advised with the normal tissue)
        improved=False,           # turn on every improvement (see analysis.IMPROVED)
        # Anchored variant (default "none" = original version)
        anchor="none",            # "none", "breast", "subtype" or "subtype_pred"
        lam=0.5,                  # weight of the patient's own deviation
        anchor_node=None,         # name of the anchor node (default: 'breast cancer')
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
    "compare": dict(
        **DATA_SETTINGS, **MODEL_SETTINGS,
        out="../results/compare",
        emb_mode="mix",
        drug_pool="all",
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
    "signature-validation": dict(
        **DATA_SETTINGS,
        out="../results/signature_validation",
        k=100,
        min_expr=0.0,             # e.g. 0.25, 0.5
        target="breast",
    ),
    "experiments": dict(
        **DATA_SETTINGS, **{key: v for key, v in MODEL_SETTINGS.items() if key != "k"},
        out="../results/experiments",
        ks=[50, 100, 200],
    ),
    "anchor-grid": dict(
        **DATA_SETTINGS, **MODEL_SETTINGS,
        out="../results/anchor_grid",
        lams=[0, 0.25, 0.5, 1, 2],
        emb_modes=list(an.EMB_MODES),
        top=20,                   # size of the top-N lists for the overlap
        n_splits=5,
        anchor_node=None,
    ),
    "decoder": dict(
        data_dir="../Data",
        target="breast",
        n_random=200,
        out="../results/decoder",
    ),
    "summary": dict(
        results="../results",
        out="../figures/summary",
    ),
}

ACTION_FUNCTIONS = {
    "run": cmd_run,
    "specificity": cmd_specificity,
    "normal-ref": cmd_normal_ref,
    "signature-diag": cmd_signature_diag,
    "bottleneck": cmd_bottleneck,
    "compare": cmd_compare,
    "signature-size": cmd_signature_size,
    "signature-validation": cmd_signature_validation,
    "experiments": cmd_experiments,
    "anchor-grid": cmd_anchor_grid,
    "decoder": cmd_decoder,
    "summary": cmd_summary,
}


#############################
#------------ Run the action demanded --------------------#
#############################
if __name__ == "__main__":
    if action == "none":
        print("No action demanded. Please refer to the README.md file in the root directory of the project.")
    else:
        ACTION_FUNCTIONS[action](argparse.Namespace(**ACTION_SETTINGS[action]))
