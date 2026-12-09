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
from sklearn.metrics import balanced_accuracy_score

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
ACTIONS = ["run", "specificity", "normal-ref", "signature-diag", "bottleneck", "anchor", "compare",
           "signature-size", "decoder", "none"]

parser = argparse.ArgumentParser()
parser.add_argument(
    "action",
    type=str,
    choices=ACTIONS,
    nargs="?",
    default="none",
    help="Action demanded: 'run', 'specificity', 'normal-ref', 'signature-diag', 'bottleneck', 'anchor', 'compare', "
         "'signature-size', 'decoder', or 'none', for informations about each "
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
                                          drug_correct=args.drug_correct, std_floor_q=args.std_floor_q, **common)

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
}


#############################
#------------ Run the action demanded --------------------#
#############################
if __name__ == "__main__":
    if action == "none":
        print("No action demanded. Please refer to the README.md file in the root directory of the project.")
    else:
        ACTION_FUNCTIONS[action](argparse.Namespace(**ACTION_SETTINGS[action]))
