"""
PCA shrinked profile (signature_denoising.OverlapPatientToDrugModel) with the
healthy tissue as reference, evaluated with the analyses of main.py (normal-ref and bottleneck).
Two versions of the start weights of the PageRank:
    - signed   : +1 / -1 for an over / under-expressed gene ('abs_w' = z with its sign)
    - unsigned : 1 for every gene ('abs_w' = |z|)
The signature is always the 100 genes with the largest |z|; only the reference, the profile and the weights change.
    fig1 : original -> + healthy tissue -> + PCA shrinked -> + abs_w      (signed and unsigned)
    fig2 : the corrections one at a time on the last configuration of fig1 (signed only)
    fig3 : beta (genes / diseases in the pseudo-disease) and lambda (patient around the anchor) (signed only)

Usage (from ML_MCL_Project/Pipeline):
    python overlap_healthy.py fig1 | fig2 | fig3 | all [--drug-pool all|indicated] [--force]
Outputs: ../results/<figure>_<version>[_indicated] and ../figures/<same name>.
The tables are read from the CSV files if they exist (--force to recompute).
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import analysis as an  # noqa: E402
import plotting as pl  # noqa: E402
from clean_data import load_inputs  # noqa: E402
from load_data import DRUG, restrict_drugs  # noqa: E402
from model import DEFAULT_PPR_RELATIONS, ImprovedPatientToDrugModel, build_ppr_graph, indication_vector  # noqa: E402
from signature_denoising import OverlapPatientToDrugModel  # noqa: E402

SETTINGS = dict(data_dir="../Data", omics=["transcriptomics"], mapping_csv=None, fig_dir="../figures",
                k=100, top_n=10, degree_correct="stationary", rel="auto", target="breast", emb_mode="mix",
                zref="normal", tumor_only=True, align_normals=True, r=93, std_floor_q=0.1,
                drug_pool="indicated")   # "all" drugs or only those with a known indication

MDG = 3                                         # correction: diseases linked to < MDG genes never ranked first
BETAS, LAMS = [0.0, 0.25, 0.5, 0.75, 1.0], [0.0, 0.25, 0.5, 1.0, 2.0]
LAM_FOR_BETA, BETA_FOR_LAM = 0.5, 0.5
FIG3_CORRECTION = "sans correction"             # best of figure 2 (specificity and bottleneck)

# Start weights of the PageRank: (uniform weights, z weights) for each version
WEIGHTS = {"signed": ("sign", "z_signed"), "unsigned": ("uniform", "z")}
WORD = {"signed": "signé", "unsigned": "non signé"}


#############################
#------------ Configurations --------------------#
#############################
def config(pca: bool, healthy: bool, weight: str, **corrections):
    """
    One configuration of the pipeline.
    ---
    Input:
    - pca (type:bool): PCA shrinked profile (else plain z-scores)
    - healthy (type:bool): Healthy tissue as reference (else the tumour cohort)
    - weight (type:str): seed_weight of the PageRank ('uniform', 'z', 'sign' or 'z_signed')
    - corrections (type:dict): min_disease_genes and / or drug_correct
    ---
    Output:
    - cfg(type:tuple): (model class, use the healthy tissue, settings)
    """
    kw = dict(sig_mode="abs", seed_weight=weight, **corrections)
    if healthy:
        kw["std_floor_q"] = SETTINGS["std_floor_q"]
    return (OverlapPatientToDrugModel if pca else ImprovedPatientToDrugModel), healthy, kw


def fig1_configs(version: str) -> dict:
    """What the healthy tissue, the PCA shrinked profile and the z weights each add (no correction)."""
    flat, zw = WEIGHTS[version]
    w = WORD[version]
    # names kept as in the first runs, so that the cached CSV files are still used
    last = "abs_w" if version == "signed" else "abs_w |z|"
    return {f"original : réf. cohorte, {w}": config(False, False, flat),
            f"réf. tissu sain, {w}": config(False, True, flat),
            f"PCA shrinked + tissu sain, {w}": config(True, True, flat),
            f"PCA shrinked + tissu sain, {last}": config(True, True, zw)}


def fig2_configs(version: str) -> dict:
    """The corrections one at a time, on PCA shrinked + healthy tissue + z weights."""
    zw = WEIGHTS[version][1]
    return {"sans correction": config(True, True, zw),
            f"maladies ≥ {MDG} gènes": config(True, True, zw, min_disease_genes=MDG),
            "médicaments null_z": config(True, True, zw, drug_correct="null_z"),
            "les deux corrections": config(True, True, zw, min_disease_genes=MDG, drug_correct="null_z")}


#############################
#------------ Helpers --------------------#
#############################
def folders(name: str):
    """Results and figure folders of one figure ('_indicated' added when only the indicated drugs are ranked)."""
    name += "_indicated" if SETTINGS["drug_pool"] == "indicated" else ""
    out, fig = Path("../results") / name, Path(SETTINGS["fig_dir"]) / name
    out.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)
    return out, fig


def cached(files: list, compute, force: bool):
    """Read the CSV files if they all exist (and not force), else compute the tables and save them."""
    if all(f.exists() for f in files) and not force:
        print(f"read {[f.name for f in files]}")
        return [pd.read_csv(f) for f in files]
    tables = compute()
    for df, f in zip(tables, files):
        df.to_csv(f, index=False)
    return tables


def build_model(cfg, data):
    """Fitted model of one configuration."""
    cls, healthy, kw = cfg
    X, _, kg, col_nodes, X_ref, graph, rel = data
    extra = {"r": SETTINGS["r"]} if cls is OverlapPatientToDrugModel else {}
    return cls(kg, graph, col_nodes, k=SETTINGS["k"], top_n=SETTINGS["top_n"],
               degree_correct=SETTINGS["degree_correct"], emb_mode=SETTINGS["emb_mode"], rel=rel,
               X_ref=X_ref if healthy else None, **extra, **kw).fit(X)


def reference_drugs(data):
    """Drug nodes, positions of the breast cancer drugs and drug targets (for the specificity)."""
    _, _, kg, _, _, graph, _ = data
    drug_nodes = kg.nodes_of_type(DRUG)
    tgt = an.target_diseases(kg.names(graph.disease_nodes), SETTINGS["target"])
    return drug_nodes, tgt, an.reference_drugs(kg, graph.disease_nodes, tgt, drug_nodes)


#############################
#------------ Specificity + bottleneck (figures 1 and 2) --------------------#
#############################
def run_specificity(data, configs: dict, folder: str, force: bool):
    """
    Same analysis as main.py normal-ref: real signatures vs null controls, specificity AUROC.
    ---
    Output: <folder>/normal_ref_2_resume.png and normal_ref_3_specificite.png
    """
    X, labels, kg, col_nodes, _, graph, _ = data
    out, fig = folders(folder)
    drug_nodes, tgt, ref_drugs = reference_drugs(data)
    dis_names = kg.names(graph.disease_nodes)

    def compute():
        sets = an.reference_sets(kg, col_nodes, SETTINGS["target"], an.LITERATURE_GENES)
        dis_t, drg_t = an.disease_targets(dis_names), an.drug_targets(kg.names(drug_nodes))
        tables = [[], [], []]
        for name, cfg in configs.items():
            print(f"\n=== {name}", flush=True)
            res = an.normal_ref_metrics(build_model(cfg, data), X, labels, col_nodes, sets, tgt, ref_drugs,
                                        dis_t, drg_t)
            for t, df in zip(tables, res):
                t.append(df.assign(config=name))
        return [pd.concat(t, ignore_index=True) for t in tables]

    summary, per_patient, spec = cached([out / f"normal_ref_{n}.csv" for n in ("summary", "per_patient",
                                                                                  "specificity")], compute, force)
    verdicts = an.specificity_verdicts(spec)
    verdicts.to_csv(out / "normal_ref_verdicts.csv", index=False)
    pl.fig_normal_summary(summary, per_patient, spec, list(configs), len(drug_nodes), len(dis_names),
                          SETTINGS["target"], fig / "normal_ref_2_resume.png")
    pl.plot_specificity(spec, fig / "normal_ref_3_specificite.png")
    print("\nVERDICT de spécificité :")
    print(verdicts.to_string(index=False), flush=True)


def run_bottleneck(data, configs: dict, folder: str, force: bool):
    """
    Same analysis as main.py bottleneck: subtype found back at every stage of the pipeline.
    ---
    Output: <folder>/bottleneck.png
    """
    X, labels, kg, col_nodes, _, _, rel = data
    out, fig = folders(folder)
    drug_nodes, _, ref_drugs = reference_drugs(data)

    def compute():
        stages, decs = [], []
        for name, cfg in configs.items():
            print(f"\n=== {name}", flush=True)
            st, dec = an.bottleneck_metrics(build_model(cfg, data), X, labels, col_nodes, ref_drugs, rel)
            stages.append(st.assign(config=name))
            decs.append(dec.assign(config=name))
        return [pd.concat(stages, ignore_index=True), pd.concat(decs, ignore_index=True),
                an.decoder_real_nodes(kg, ref_drugs, rel, SETTINGS["target"])]

    stages, dec_pipe, dec_nodes = cached([out / f"bottleneck_{n}.csv" for n in ("stages", "decoder_pipeline",
                                                                                  "decoder_nodes")], compute, force)
    print("\nbalanced_accuracy:")
    print(stages.pivot_table(index=["config", "condition"], columns="stage", values="balanced_accuracy")
          .reindex(columns=[k for k, _ in an.STAGES]).round(3).to_string())
    pl.fig_bottleneck(stages, dec_pipe, dec_nodes, an.STAGES, len(set(labels)), len(drug_nodes),
                      fig / "bottleneck.png")


#############################
#------------ beta and lambda (figure 3) --------------------#
#############################
def remember_pagerank(model):
    """beta and lambda do not change the PageRank: compute the disease scores once per set of signatures."""
    orig, memo = model.disease_scores, {}

    def disease_scores(seeds, weights=None):
        h = hashlib.md5(np.concatenate([np.asarray(x, dtype=np.int64) for x in seeds]).tobytes())
        if weights is not None:
            h.update(np.concatenate([np.asarray(w, dtype=np.float64) for w in weights]).tobytes())
        if h.hexdigest() not in memo:
            memo[h.hexdigest()] = orig(seeds, weights)
        return memo[h.hexdigest()]
    model.disease_scores = disease_scores


def run_sweep(data, cfg, title: str, param: str, folder: str, force: bool):
    """
    param 'beta': pseudo-disease = beta * genes + (1 - beta) * diseases, anchor lam = LAM_FOR_BETA.
    param 'lam' : anchored pseudo-disease = anchor + lam * (patient's deviation), beta = BETA_FOR_LAM.
    Both with the 'breast cancer' anchor and without anchor, real signatures vs null controls.
    No 'best' value is chosen: these are sensitivity curves.
    """
    X, labels, kg, _, _, _, _ = data
    out, fig = folders(folder)
    drug_nodes, _, ref_drugs = reference_drugs(data)
    name = "beta" if param == "beta" else "lambda"

    def compute():
        model = build_model(cfg, data)
        remember_pagerank(model)
        drg_t = an.drug_targets(kg.names(drug_nodes))
        if param == "lam":
            model.mix_beta = BETA_FOR_LAM
            return list(an.anchor_comparison(model, X, labels, drg_t, ref_drugs, {"breast cancer": None}, LAMS))
        sums, specs = [], []
        for beta in BETAS:
            print(f"=== beta = {beta:g}", flush=True)
            model.mix_beta = beta
            su, sp = an.anchor_comparison(model, X, labels, drg_t, ref_drugs, {"breast cancer": None},
                                          [LAM_FOR_BETA])
            sums.append(su.assign(beta=beta))
            specs.append(sp.assign(beta=beta))
        return [pd.concat(sums, ignore_index=True), pd.concat(specs, ignore_index=True)]

    summary, spec = cached([out / f"{name}_summary.csv", out / f"{name}_specificity.csv"], compute, force)
    plot_sweep(summary, spec, param, title, fig / f"{name}.png")


def plot_sweep(summary, spec, param: str, title: str, path):
    """Rank of the breast drugs, similarity of the drug lists and drug AUROCs as a function of beta or lam."""
    values = BETAS if param == "beta" else LAMS
    if param == "lam":  # 'sans ancre' does not depend on lam: drawn as a flat line
        flat = lambda df: pd.concat([df[df.anchor != "sans ancre"]] +  # noqa: E731
                                    [df[df.anchor == "sans ancre"].assign(lam=v) for v in values], ignore_index=True)
        summary, spec = flat(summary), flat(spec)
    spec = spec[spec.objective.str.startswith("2")]
    conds = {"real": ("signature réelle", "C0"), "random": ("gènes au hasard", "0.65"),
             "degree_matched": ("gènes même degré", "0.35")}
    anchor_label = f"ancre « breast cancer », λ = {LAM_FOR_BETA:g}" if param == "beta" else "ancre « breast cancer »"
    anchors = {"breast cancer": ("-", anchor_label), "sans ancre": (":", "sans ancre")}
    targets = list(dict.fromkeys(spec["target"]))
    panels = [("median_rank", "rang médian des médicaments du sein\n(plus bas = mieux)"),
              ("list_similarity", "ressemblance des listes de médicaments\nentre patientes")]
    fig, axes = plt.subplots(1, len(panels) + len(targets), figsize=(4.6 * (len(panels) + len(targets)), 4.2))
    for ax, (col, ylab) in zip(axes, panels):
        for a, (ls, alab) in anchors.items():
            for c, (clab, color) in conds.items():
                d = summary[(summary.anchor == a) & (summary.condition == c)].sort_values(param)
                ax.plot(d[param], d[col], ls=ls, marker="o", ms=4, color=color,
                        label=f"{clab}, {alab}" if col == "median_rank" else None)
        ax.set_ylabel(ylab)
    for ax, t in zip(axes[len(panels):], targets):
        for a, (ls, _) in anchors.items():
            for c, (_, color) in conds.items():
                d = spec[(spec.anchor == a) & (spec.condition == c) & (spec.target == t)].sort_values(param)
                ax.plot(d[param], d["auroc"], ls=ls, marker="o", ms=4, color=color)
        ax.axhline(0.5, color="k", lw=0.8, ls="--")
        ax.set_ylabel(f"AUROC {t}")
    xlabel = ("β (poids des gènes ; 1 − β = maladies)" if param == "beta"
              else f"λ (poids de la patiente ; β = {BETA_FOR_LAM:g})")
    for ax in axes:
        ax.set_xlabel(xlabel)
        ax.set_xticks(values)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8,
               bbox_to_anchor=(0.5, -0.12))
    pool = "médicaments indiqués" if SETTINGS["drug_pool"] == "indicated" else "tous les médicaments"
    fig.suptitle(f"{title} — {pool}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  {path}")


#############################
#------------ Main --------------------#
#############################
def main():
    p = argparse.ArgumentParser()
    p.add_argument("figure", choices=["fig1", "fig2", "fig3", "all"])
    p.add_argument("--drug-pool", choices=["all", "indicated"], default=SETTINGS["drug_pool"],
                   help="rank the drugs among all of them or only those with a known indication")
    p.add_argument("--force", action="store_true", help="recompute even if the CSV files exist")
    a = p.parse_args()
    SETTINGS["drug_pool"] = a.drug_pool

    args = argparse.Namespace(**SETTINGS)
    X, labels, _, kg, col_nodes, ref = load_inputs(args, Path("../results"), with_ref=True)
    if ref["X_ref"] is None:
        raise SystemExit("No normal tissue: put normal_<omics>.pkl in the Data/ folder.")
    graph = build_ppr_graph(kg, DEFAULT_PPR_RELATIONS)
    rel = indication_vector(kg, args.rel)
    kg = restrict_drugs(kg, SETTINGS["drug_pool"])
    data = (X, np.asarray(labels), kg, col_nodes, ref["X_ref"], graph, rel)

    if a.figure in ("fig1", "all"):                      # signed and unsigned
        for v in WEIGHTS:
            folder = "fig1_signature" if v == "signed" else "fig1_unsigned"   # names of the first runs
            run_specificity(data, fig1_configs(v), folder, a.force)
            run_bottleneck(data, fig1_configs(v), folder, a.force)
    if a.figure in ("fig2", "all"):                      # signed only
        run_specificity(data, fig2_configs("signed"), "fig2_corrections_signed", a.force)
        run_bottleneck(data, fig2_configs("signed"), "fig2_corrections_signed", a.force)
    if a.figure in ("fig3", "all"):                      # signed only
        cfg = fig2_configs("signed")[FIG3_CORRECTION]
        sig = f"PCA shrinked + tissu sain, abs_w z, {FIG3_CORRECTION}"
        run_sweep(data, cfg, f"Pondération gènes / maladies — {sig}", "beta", "fig3_beta_signed", a.force)
        run_sweep(data, cfg, f"Ancre « breast cancer » : poids λ de la patiente — {sig}", "lam",
                  "fig3_lambda_signed", a.force)


if __name__ == "__main__":
    main()
