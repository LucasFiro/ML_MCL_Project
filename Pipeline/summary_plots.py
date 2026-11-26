"""Figures récapitulatives, à partir des CSV déjà produits (aucun recalcul).

Entrées (dans --results) :
    evaluation_vs_nulls.csv        main.py (version d'origine)       -> hit@k (sous-objectif 1)
    cv_results_with_baselines.csv  main.py --cv-baseline             -> CV sous-type + références
    decoder_diagnostic.csv         decoder_diagnostic.py             -> décodeur seul
    anchor_experiments.csv         anchor_experiments.py             -> variante ancrée

Usage :
    python summary_plots.py --results ../results --out ../figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COND = {"real": ("réel", "C0"), "random": ("gènes au hasard", "0.7"),
        "degree_matched": ("gènes même degré", "0.45")}
ANCHORS = {"breast": ("ancre breast cancer", "C0"), "subtype": ("ancre sous-type (vrai)", "C1"),
           "subtype_pred": ("ancre sous-type (prédit)", "C2")}
LAMS = [0, 0.25, 0.5, 1, 2]

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  {path}")


def _row(df, emb, anchor, lam=None):
    r = df[(df.emb_mode == emb) & (df.anchor == anchor)]
    return (r[r["lam"].isna()] if lam is None else r[r["lam"] == lam]).iloc[0]


# 1. Sous-objectif 1 : une maladie « breast » dans le top-k ?
def fig_part1_hit(ev, path):
    ks = ["hit@3", "hit@5", "hit@10"]
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    x = np.arange(len(ks))
    for j, c in enumerate(COND):
        ax.bar(x + (j - 1) * 0.25, ev.loc[c, ks] * 100, 0.25, color=COND[c][1], label=COND[c][0])
    ax.set_xticks(x, ["top 3", "top 5", "top 10"])
    ax.set_ylabel("% de patientes")
    ax.set_title("Maladie « breast » dans le top-k des maladies prédites")
    ax.legend(fontsize=9)
    _save(fig, path)


# 2. Prédiction du sous-type PAM50 à chaque étape
def fig_information(cv, path):
    order = [("raw_expression", "expression brute"), ("signature_binary", "signature (top-100)"),
             ("real", "signature + graphe"), ("degree_matched", "gènes même degré + graphe"),
             ("random", "gènes au hasard + graphe")]
    colors = ["C1", "C0", "C0", "0.45", "0.7"]
    stats = cv.groupby("condition")["balanced_accuracy"].agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(6, 3.6))
    y = np.arange(len(order))[::-1]
    ax.barh(y, [stats.loc[c, "mean"] for c, _ in order], xerr=[stats.loc[c, "std"] for c, _ in order],
            color=colors, capsize=3)
    for yi, (c, _) in zip(y, order):
        ax.text(stats.loc[c, "mean"] + stats.loc[c, "std"] + 0.01, yi, f"{stats.loc[c, 'mean']:.2f}", va="center")
    ax.axvline(0.2, color="k", ls="--", lw=0.8)
    ax.set_yticks(y, [lab for _, lab in order])
    ax.set_xlim(0, 0.9)
    ax.set_xlabel("balanced accuracy (CV 5 plis)")
    ax.set_title("Prédiction du sous-type PAM50")
    _save(fig, path)


# 3. Rang des médicaments du sein selon l'entrée du décodeur
def fig_decoder(diag, grid, path):
    real = grid[grid["condition"] == "real"]
    rnd = grid[grid["condition"] == "random"]
    deg = grid[grid["condition"] == "degree_matched"]
    short = {"nœud 'hereditary breast ovarian cancer syndrome'": "nœud hereditary breast/ovarian",
             "nœud 'breast cancer'": "nœud breast cancer",
             "nœud 'HER2 positive breast carcinoma'": "nœud HER2+ breast carcinoma"}
    rows = []
    for _, d in diag.iterrows():
        lab, v = d["input"], d["median_rank"]
        if lab.startswith("maladie au hasard"):
            rows.append(("maladie au hasard", v, "0.6"))
        elif lab.startswith("moyenne"):
            rows.append(("moyenne des nœuds breast", v, "C0"))
        else:
            name = short.get(lab, lab)
            if "degree" in d and pd.notna(d["degree"]):
                most = ", le + connecté" if d.get("most_connected_breast") in (True, "True") else ""
                name += f"\n({int(d['degree'])} gènes{most})"
            rows.append((name, v, "C0"))
    rows += [("pipeline : mix", _row(real, "mix", "none")["ref_median_rank"], "C1"),
             ("pipeline : maladies", _row(real, "diseases", "none")["ref_median_rank"], "C1"),
             ("pipeline : gènes", _row(real, "genes", "none")["ref_median_rank"], "C1"),
             ("pipeline : gènes, gènes au hasard", _row(rnd, "genes", "none")["ref_median_rank"], "#ffbb78"),
             ("pipeline : gènes, gènes même degré", _row(deg, "genes", "none")["ref_median_rank"], "#ffbb78"),
             ("ancré breast, λ=1", _row(real, "mix", "breast", 1.0)["ref_median_rank"], "C2"),
             ("ancré sous-type prédit, λ=1", _row(real, "mix", "subtype_pred", 1.0)["ref_median_rank"], "C2")]
    rows.sort(key=lambda r: r[1])
    n = int(diag["n_drugs"].iloc[0])
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows])
    for yi, r in zip(y, rows):
        ax.text(r[1] + 50, yi, f"{r[1]:.0f}", va="center", fontsize=9)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.axvline(n / 2, color="k", ls="--", lw=0.8)
    ax.set_xlim(0, n)
    ax.set_xlabel(f"rang médian des médicaments du sein (sur {n})")
    ax.set_title("Entrée du décodeur TxGNN")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ("C0", "C1", "#ffbb78", "C2", "0.6")]
    ax.legend(handles, ["vrais nœuds", "pipeline d'origine", "pipeline, contrôle nul", "pipeline ancré",
                        "maladie au hasard"],
              loc="upper right", fontsize=8)
    _save(fig, path)


# 4. Rang des médicaments ciblés chez les patientes visées vs les autres
def fig_target_ranks(grid, path):
    real = grid[grid["condition"] == "real"]
    cfg = [("origine (mix)", "none", None), ("ancré breast\nλ=1", "breast", 1.0),
           ("ancré sous-type\nprédit, λ=1", "subtype_pred", 1.0)]
    groups = [("antiHER2", "Anti-HER2", "Her2"), ("hormono", "Hormonothérapie", "LumA/LumB")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    x = np.arange(len(cfg))
    for ax, (g, title, who) in zip(axes, groups):
        r = [_row(real, "mix", a, l) for _, a, l in cfg]
        ax.bar(x - 0.18, [ri[f"{g}_rank_in"] for ri in r], 0.36, color="C0", label=who)
        ax.bar(x + 0.18, [ri[f"{g}_rank_out"] for ri in r], 0.36, color="0.7", label="autres")
        ax.set_xticks(x, [c[0] for c in cfg])
        ax.set_title(title)
        ax.legend(fontsize=9)
    axes[0].set_ylabel("rang médian (plus bas = mieux)")
    _save(fig, path)


# 5. Gain dû à la patiente (réel - meilleur contrôle nul) selon lambda
def fig_personalization_gain(grid, path):
    real = grid[grid["condition"] == "real"]
    nulls = grid[grid["condition"] != "real"]
    groups = [("hormono", "hormonothérapie"), ("antiHER2", "anti-HER2")]
    modes = [("genes", "gènes"), ("diseases", "maladies"), ("mix", "mix")]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True, sharey="row")
    for i, (g, gname) in enumerate(groups):
        col = f"{g}_shift"
        for j, (emb, ename) in enumerate(modes):
            ax = axes[i, j]
            ax.axhline(0, color="k", lw=0.8)
            for a, (alab, acol) in ANCHORS.items():
                gap = [_row(real, emb, a, l)[col] - nulls[(nulls.emb_mode == emb) & (nulls.anchor == a)
                                                          & (nulls.lam == l)][col].max() for l in LAMS]
                ax.plot(LAMS, gap, "o-", color=acol, ms=4, label=alab)
            base = _row(real, emb, "none")[col] - nulls[(nulls.emb_mode == emb) & (nulls.anchor == "none")][col].max()
            ax.axhline(base, color="0.4", ls=":", label="sans ancre")
            if i == 0:
                ax.set_title(f"pseudo-maladie : {ename}")
            if j == 0:
                ax.set_ylabel(f"{gname}\ngain réel − null (rangs)")
            if i == 1:
                ax.set_xlabel("λ")
    axes[0, 0].legend(fontsize=8)
    _save(fig, path)


# 6. Effet de lambda (ancre breast cancer, mix)
def fig_lambda_tradeoff(grid, path, emb="mix", anchor="breast"):
    d = grid[(grid.emb_mode == emb) & (grid.anchor == anchor)].sort_values("lam")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for c, (lab, col) in COND.items():
        s = d[d.condition == c]
        axes[0].plot(s["lam"], s["ref_median_rank"], "o-", color=col, ms=4, label=lab)
        axes[1].plot(s["lam"], s["jaccard_top20"], "o-", color=col, ms=4, label=lab)
    axes[0].set_ylabel("rang médian médicaments du sein")
    axes[1].set_ylabel("Jaccard moyen des top-20")
    axes[1].set_ylim(0, 1.05)
    for ax in axes:
        ax.set_xlabel("λ")
    axes[0].legend(fontsize=9)
    fig.suptitle(f"Ancre breast cancer, pseudo-maladie {emb}")
    _save(fig, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="../results")
    p.add_argument("--out", default="../figures")
    args = p.parse_args()
    res, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print("Figures :")
    grid = pd.read_csv(res / "anchor_experiments.csv")
    fig_part1_hit(pd.read_csv(res / "evaluation_vs_nulls.csv", index_col=0), out / "summary_1_part1_hit.png")
    fig_information(pd.read_csv(res / "cv_results_with_baselines.csv"), out / "summary_2_information.png")
    if (res / "decoder_diagnostic.csv").exists():
        fig_decoder(pd.read_csv(res / "decoder_diagnostic.csv"), grid, out / "summary_3_decoder.png")
    else:
        print("  (decoder_diagnostic.csv absent : lancer decoder_diagnostic.py)")
    fig_target_ranks(grid, out / "summary_4_target_ranks.png")
    fig_personalization_gain(grid, out / "summary_5_personalization_gain.png")
    fig_lambda_tradeoff(grid, out / "summary_6_lambda.png")


if __name__ == "__main__":
    main()
