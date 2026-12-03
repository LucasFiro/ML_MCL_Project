"""
All the figures. Every function receives tables already computed and writes a PNG.

Contents
    1. Figures of main.py run       (subtype similarity, permutation, CV, degree bias)
    2. Signature size               (main.py signature-size)
    3. Signature validation         (main.py signature-validation)
    4. Before / after comparison    (main.py compare)
    5. Patient specificity          (main.py specificity)
    6. Summary figures              (main.py summary, from the CSV files already produced)
"""
from __future__ import annotations

import functools

import matplotlib

matplotlib.use("Agg")  # no window: figures are written to files
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]
# Colours of the conditions (real / null controls), shared by all figures
COND = {"real": ("réel", "C0"), "random": ("gènes au hasard", "0.75"),
        "degree_matched": ("gènes même degré", "0.45")}


def _style(**rc):
    """
    Decorator that applies matplotlib settings to one function only.
    ---
    Input:
    - **rc (type:dict): matplotlib rcParams
    ---
    Output:
    - deco(type:callable): The decorator
    """
    def deco(f):
        """
        Wrap a plotting function in the matplotlib settings.
        ---
        Input:
        - f (type:callable): Plotting function
        ---
        Output:
        - wrapper(type:callable): Wrapped function
        """
        @functools.wraps(f)
        def wrapper(*args, **kwargs):
            """
            Call the plotting function inside the matplotlib settings.
            ---
            Input:
            - *args (type:tuple): Positional arguments of the function
            - **kwargs (type:dict): Keyword arguments of the function
            ---
            Output:
            - result(type:object): Whatever the function Output
            """
            with plt.rc_context(rc):
                return f(*args, **kwargs)
        return wrapper
    return deco


NO_SPINES = {"axes.spines.top": False, "axes.spines.right": False}


def _finish(fig, path):
    """
    Tighten the layout, save the figure if a path is given, and close it.
    ---
    Input:
    - fig (type:matplotlib.figure.Figure): Figure
    - path (type:pathlib.Path or None): Output PNG file
    ---
    Output:
    - None
    """
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    plt.close(fig)


def _save(fig, path, dpi=150):
    """
    Tighten the layout, save the figure, close it and print its path.
    ---
    Input:
    - fig (type:matplotlib.figure.Figure): Figure
    - path (type:pathlib.Path or str): Output PNG file
    - dpi (type:int): Resolution
    ---
    Output:
    - None
    """
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    print(f"  {path}")


#############################
#------------ 1. Figures of main.py run --------------------#
#############################
def plot_subtype_similarity(mat: pd.DataFrame, path=None, title="Jaccard moyen des top-n maladies"):
    """
    Subtype x subtype heatmap: the diagonal should be above the rest.
    ---
    Input:
    - mat (type:pandas.DataFrame): Mean Jaccard between subtypes
    - path (type:pathlib.Path or None): Output PNG file
    - title (type:str): Figure title
    ---
    Output:
    - None
    """
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(mat.values.astype(float), cmap="viridis")
    ax.set_xticks(range(len(mat)), mat.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(mat)), mat.index)
    for i in range(len(mat)):
        for j in range(len(mat)):
            ax.text(j, i, f"{mat.values[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)
    ax.set_title(title)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    _finish(fig, path)


def plot_permutation_null(obs: float, null: np.ndarray, p: float, path=None):
    """
    Observed specificity vs the distribution obtained by shuffling the signatures.
    ---
    Input:
    - obs (type:float): Observed specificity
    - null (type:numpy.ndarray): Specificities with shuffled signatures
    - p (type:float): Permutation p-value
    - path (type:pathlib.Path or None): Output PNG file
    ---
    Output:
    - None
    """
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.hist(null, bins=30, color=PALETTE[0], alpha=0.8, label="signatures mélangées")
    ax.axvline(obs, color=PALETTE[3], lw=2, label=f"observé (p = {p:.3f})")
    ax.set_xlabel("Spécificité (Jaccard intra - inter sous-type)")
    ax.set_ylabel("Fréquence")
    ax.legend()
    _finish(fig, path)


def plot_cv_results(cv: pd.DataFrame, path=None, metric="balanced_accuracy"):
    """
    Real vs null controls in cross-validation, one point per fold.
    ---
    Input:
    - cv (type:pandas.DataFrame): Output of cross_validate
    - path (type:pathlib.Path or None): Output PNG file
    - metric (type:str): Column to plot
    ---
    Output:
    - None
    """
    conds = list(cv["condition"].unique())
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, c in enumerate(conds):
        v = cv.loc[cv["condition"] == c, metric].to_numpy()
        ax.bar(i, v.mean(), color=PALETTE[i % len(PALETTE)], alpha=0.8)
        ax.scatter(np.full(len(v), i), v, color="k", s=14, zorder=3)
    ax.set_xticks(range(len(conds)), conds)
    ax.set_ylabel(metric)
    ax.set_title("Prédiction du sous-type PAM50 (validation croisée)")
    _finish(fig, path)


def plot_degree_bias(freq_df: pd.DataFrame, rho: float, path=None):
    """
    Top-n frequency of every disease as a function of its degree.
    ---
    Input:
    - freq_df (type:pandas.DataFrame): Output of disease_frequency
    - rho (type:float): Spearman correlation
    - path (type:pathlib.Path or None): Output PNG file
    ---
    Output:
    - None
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(freq_df["degree"], freq_df["freq_in_top"], s=10, alpha=0.6, color=PALETTE[1])
    ax.set_xscale("log")
    ax.set_xlabel("Degré de la maladie (nb de voisins)")
    ax.set_ylabel("Fraction de patientes avec la maladie dans le top-n")
    ax.set_title(f"Biais de degré (Spearman = {rho:.2f})")
    _finish(fig, path)


#############################
#------------ 2. Signature size --------------------#
#############################
def plot_signature_size(res: pd.DataFrame, n_classes: int, path):
    """
    Balanced accuracy of the PAM50 prediction as a function of the signature size.
    ---
    Input:
    - res (type:pandas.DataFrame): Output of signature_size_cv
    - n_classes (type:int): Number of subtypes (chance level)
    - path (type:pathlib.Path or str): Output PNG file
    ---
    Output:
    - None
    """
    stats = res.groupby(["condition", "k"])["balanced_accuracy"].agg(["mean", "std"]).reset_index()
    style = {"signature_binary": ("signature binaire (0/1)", "C0"),
             "signature_weighted": ("signature pondérée (z-score)", "C2"),
             "graph": ("signature binaire → graphe", "C3")}
    fig, ax = plt.subplots(figsize=(8.5, 4))
    for cond, (lab, col) in style.items():
        s = stats[stats.condition == cond]
        if len(s):
            ax.errorbar(s["k"], s["mean"], yerr=s["std"], fmt="o-", color=col, ms=4, capsize=3, label=lab)
    raw = stats[stats.condition == "raw_expression"].iloc[0]
    ax.axhline(raw["mean"], color="C1", ls="-", lw=1.2, label=f"expression brute, tous les gènes ({raw['mean']:.2f})")
    ax.axhline(1 / n_classes, color="k", ls="--", lw=0.8, label="hasard")
    ax.set_xscale("log")
    ax.set_xlabel("taille de la signature k (nb de gènes, échelle log)")
    ax.set_ylabel("balanced accuracy (CV)")
    ax.set_ylim(0, 1)
    ax.set_title("Prédiction du sous-type PAM50 selon la taille de la signature")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


#############################
#------------ 3. Signature validation --------------------#
#############################
def plot_signature_validation(frac: pd.DataFrame, rank_df: pd.DataFrame, rho: dict, path):
    """
    Share of the signatures in the breast cancer gene lists, and link with the disease rank.
    ---
    Input:
    - frac (type:pandas.DataFrame): Shares per condition and list
    - rank_df (type:pandas.DataFrame): Real shares with the best rank of the target disease
    - rho (type:dict): List -> Spearman correlation
    - path (type:pathlib.Path or str): Output PNG file
    ---
    Output:
    - None
    """
    sets = [c for c in frac.columns if c != "condition"]
    conds = ["real", "random", "degree_matched"]
    colors = {"real": "C0", "random": "0.7", "degree_matched": "0.45"}
    labels = {"real": "réel", "random": "gènes au hasard", "degree_matched": "gènes même degré"}
    fig, axes = plt.subplots(1, len(sets) + 1, figsize=(4.2 * (len(sets) + 1), 3.8))
    for ax, s in zip(axes, sets):
        data = [100 * frac.loc[frac.condition == c, s].to_numpy() for c in conds]
        bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.6)
        for patch, c in zip(bp["boxes"], conds):
            patch.set_facecolor(colors[c])
        ax.set_xticks(range(1, len(conds) + 1), [labels[c] for c in conds], rotation=15, fontsize=8)
        ax.set_ylabel("% de la signature")
        ax.set_title(f"gènes « sein » ({s})", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    ax = axes[-1]
    s = sets[0]
    ax.scatter(100 * rank_df[s], rank_df["best_rank"], s=6, alpha=0.4, color="C0")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.invert_yaxis()
    ax.set_xlabel(f"% de la signature dans la liste '{s}'")
    ax.set_ylabel("rang de la 1re maladie « sein » (log)")
    ax.set_title(f"plus de gènes « sein » → maladie mieux classée ?\nSpearman ρ = {rho[s]:.2f}", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


#############################
#------------ 4. Before / after comparison --------------------#
#############################
def _bars(ax, res, steps, col, scale=1.0):
    """
    Grouped bars (real, random, degree-matched) for every step.
    ---
    Input:
    - ax (type:matplotlib.axes.Axes): Axes
    - res (type:pandas.DataFrame): Output of the comparison
    - steps (type:list): Step names
    - col (type:str): Metric to plot
    - scale (type:float): Multiplier of the values
    ---
    Output:
    - None
    """
    x = np.arange(len(steps))
    for j, (c, (lab, color)) in enumerate(COND.items()):
        v = [res[(res.step == s) & (res.condition == c)][col].iloc[0] * scale for s in steps]
        ax.bar(x + (j - 1) * 0.27, v, 0.27, color=color, label=lab)
    ax.set_xticks(x, steps, rotation=30, ha="right")


def _legend(fig, ax):
    """
    Common legend under the figure (hides no bar).
    ---
    Input:
    - fig (type:matplotlib.figure.Figure): Figure
    - ax (type:matplotlib.axes.Axes): Axes whose legend is reused
    ---
    Output:
    - None
    """
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(lab), fontsize=8, frameon=False)


def _gap_line(ax, res, steps, col, label=None, color="C3"):
    """
    Real minus best null control for every step (metric where higher = better).
    ---
    Input:
    - ax (type:matplotlib.axes.Axes): Axes
    - res (type:pandas.DataFrame): Output of the comparison
    - steps (type:list): Step names
    - col (type:str): Metric to plot
    - label (type:str or None): Legend label
    - color (type:str): Line colour
    ---
    Output:
    - None
    """
    gaps = [res[res.step == s].set_index("condition")[col].pipe(lambda d: d["real"] - d.drop("real").max())
            for s in steps]
    ax.plot(np.arange(len(steps)), gaps, "o-", color=color, ms=4, label=label)
    ax.axhline(0, color="k", lw=0.8)


@_style(**NO_SPINES, **{"font.size": 9})
def fig_diseases(res, steps, target, path):
    """
    Before / after figure of sub-goal 1 (patient profile -> diseases).
    ---
    Input:
    - res (type:pandas.DataFrame): Output of the comparison
    - steps (type:list): Step names
    - target (type:str): Pattern of the target diseases
    - path (type:pathlib.Path or str): Output PNG file
    ---
    Output:
    - None
    """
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


@_style(**NO_SPINES, **{"font.size": 9})
def fig_drugs(res, steps, groups, n_drugs, path):
    """
    Before / after figure of sub-goal 2 (patient profile -> drugs).
    ---
    Input:
    - res (type:pandas.DataFrame): Output of the comparison
    - steps (type:list): Step names
    - groups (type:dict): Drug groups
    - n_drugs (type:int): Number of ranked drugs
    - path (type:pathlib.Path or str): Output PNG file
    ---
    Output:
    - None
    """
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


@_style(**NO_SPINES, **{"font.size": 9})
def fig_cv(cv, steps, n_classes, path):
    """
    Before / after figure of the cross-validated PAM50 prediction.
    ---
    Input:
    - cv (type:pandas.DataFrame): Cross-validation results with a 'step' column
    - steps (type:list): Step names
    - n_classes (type:int): Number of subtypes (chance level)
    - path (type:pathlib.Path or str): Output PNG file
    ---
    Output:
    - None
    """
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


#############################
#------------ 5. Patient specificity --------------------#
#############################
def plot_specificity(res: pd.DataFrame, path):
    """
    AUROC of every target with CI, null controls and significance stars.
    ---
    Input:
    - res (type:pandas.DataFrame): Output of specificity_metrics with a 'config' column
    - path (type:pathlib.Path or str): Output PNG file
    ---
    Output:
    - None
    """
    configs = list(dict.fromkeys(res["config"]))
    au = res[res["auroc"].notna()]
    hit = res[res["hit10"].notna()] if "hit10" in res else res.iloc[:0]
    panels = [("1. maladie", "Sous-objectif 1 : maladie du sous-type"),
              ("2. médicament", "Sous-objectif 2 : médicaments du sous-type")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), gridspec_kw={"width_ratios": [3, 2, 1.4]})
    cfg_colors = {c: col for c, col in zip(configs, ["C0", "C2", "C4", "C1"])}
    w = 0.8 / len(configs)
    for ax, (obj, title) in zip(axes[:2], panels):
        d = au[au.objective == obj]
        targets = list(dict.fromkeys(d["target"]))
        for j, cfg in enumerate(configs):
            x = np.arange(len(targets)) + (j - (len(configs) - 1) / 2) * w
            dc = d[d.config == cfg].set_index(["target", "condition"])
            r = [dc.loc[(t, "real")] for t in targets]
            ax.bar(x, [ri["auroc"] - 0.5 for ri in r], w * 0.9, bottom=0.5, color=cfg_colors[cfg],
                   yerr=[[ri["auroc"] - ri["ci_low"] for ri in r], [ri["ci_high"] - ri["auroc"] for ri in r]],
                   capsize=3, label=f"réel ({cfg})")
            for c, mk in (("random", "o"), ("degree_matched", "s")):
                ax.scatter(x, [dc.loc[(t, c), "auroc"] for t in targets], color=COND[c][1], marker=mk, s=28,
                           zorder=3, label=COND[c][0] if j == 0 else None)
            for xi, ri in zip(x, r):
                if ri["perm_p"] < 0.05:
                    ax.text(xi, ri["ci_high"] + 0.01, "*", ha="center", fontsize=13)
        ax.axhline(0.5, color="k", lw=0.8, ls="--")
        ax.set_xticks(range(len(targets)), targets, rotation=15, ha="right")
        ax.set_ylim(0, 1.12)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_ylabel("AUROC (0.5 = pas spécifique)")
        ax.set_title(title, fontsize=10)
    axes[0].legend(fontsize=7, loc="lower left")
    ax = axes[2]
    if len(hit):
        x = np.arange(len(configs))
        for j, (c, (lab, col)) in enumerate(COND.items()):
            v = [hit[(hit.config == cfg) & (hit.condition == c)].iloc[0] for cfg in configs]
            ax.bar(x + (j - 1) * 0.27, [100 * vi["hit10"] for vi in v], 0.27, color=col, label=lab,
                   yerr=[[100 * (vi["hit10"] - vi["ci_low"]) for vi in v],
                         [100 * (vi["ci_high"] - vi["hit10"]) for vi in v]], capsize=2)
        ax.set_xticks(x, configs)
        ax.set_ylabel("% de patientes")
        ax.set_title("Maladie « breast » dans le top 10", fontsize=10)
        ax.legend(fontsize=7)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("La prédiction est-elle propre à la patiente ?  (* : p de permutation < 0.05 ; barres : IC 95 %)",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Figure : {path.resolve()}")


#############################
#------------ 6. Summary figures (from the CSV files already produced) --------------------#
#############################
SUMMARY_COND = {"real": ("réel", "C0"), "random": ("gènes au hasard", "0.7"),
                "degree_matched": ("gènes même degré", "0.45")}
ANCHORS = {"breast": ("ancre breast cancer", "C0"), "subtype": ("ancre sous-type (vrai)", "C1"),
           "subtype_pred": ("ancre sous-type (prédit)", "C2")}
LAMS = [0, 0.25, 0.5, 1, 2]


def _row(df, emb, anchor, lam=None):
    """
    Single row of the anchor grid for a given pseudo-disease mode, anchor and lam.
    ---
    Input:
    - df (type:pandas.DataFrame): Anchor grid results
    - emb (type:str): Pseudo-disease mode
    - anchor (type:str): Anchor name
    - lam (type:float or None): Weight of the deviation (None = no anchor)
    ---
    Output:
    - row(type:pandas.Series): The matching row
    """
    r = df[(df.emb_mode == emb) & (df.anchor == anchor)]
    return (r[r["lam"].isna()] if lam is None else r[r["lam"] == lam]).iloc[0]


# 1. Sub-goal 1: a 'breast' disease in the top-k?
@_style(**NO_SPINES, **{"font.size": 10})
def fig_part1_hit(ev, path):
    """
    Sub-goal 1: share of patients with a 'breast' disease in the top-k.
    ---
    Input:
    - ev (type:pandas.DataFrame): evaluation_vs_nulls.csv
    - path (type:pathlib.Path or str): Output PNG file
    ---
    Output:
    - None
    """
    ks = ["hit@3", "hit@5", "hit@10"]
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    x = np.arange(len(ks))
    for j, c in enumerate(SUMMARY_COND):
        ax.bar(x + (j - 1) * 0.25, ev.loc[c, ks] * 100, 0.25, color=SUMMARY_COND[c][1], label=SUMMARY_COND[c][0])
    ax.set_xticks(x, ["top 3", "top 5", "top 10"])
    ax.set_ylabel("% de patientes")
    ax.set_title("Maladie « breast » dans le top-k des maladies prédites")
    ax.legend(fontsize=9)
    _save(fig, path)


# 2. PAM50 prediction at every step
@_style(**NO_SPINES, **{"font.size": 10})
def fig_information(cv, path):
    """
    PAM50 prediction at every step of the pipeline.
    ---
    Input:
    - cv (type:pandas.DataFrame): cv_results_with_baselines.csv
    - path (type:pathlib.Path or str): Output PNG file
    ---
    Output:
    - None
    """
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


# 3. Rank of the breast cancer drugs depending on the decoder input
@_style(**NO_SPINES, **{"font.size": 10})
def fig_decoder(diag, grid, path):
    """
    Rank of the breast cancer drugs depending on what the decoder receives.
    ---
    Input:
    - diag (type:pandas.DataFrame): decoder_diagnostic.csv
    - grid (type:pandas.DataFrame): anchor_experiments.csv
    - path (type:pathlib.Path or str): Output PNG file
    ---
    Output:
    - None
    """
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


# 4. Rank of the targeted drugs in the targeted patients vs the others
@_style(**NO_SPINES, **{"font.size": 10})
def fig_target_ranks(grid, path):
    """
    Rank of the targeted drugs in the targeted patients vs the others.
    ---
    Input:
    - grid (type:pandas.DataFrame): anchor_experiments.csv
    - path (type:pathlib.Path or str): Output PNG file
    ---
    Output:
    - None
    """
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


# 5. Gain due to the patient (real - best null control) vs lambda
@_style(**NO_SPINES, **{"font.size": 10})
def fig_personalization_gain(grid, path):
    """
    Gain due to the patient (real minus best null control) as a function of lam.
    ---
    Input:
    - grid (type:pandas.DataFrame): anchor_experiments.csv
    - path (type:pathlib.Path or str): Output PNG file
    ---
    Output:
    - None
    """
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


# 6. Effect of lambda (breast cancer anchor, mix)
@_style(**NO_SPINES, **{"font.size": 10})
def fig_lambda_tradeoff(grid, path, emb="mix", anchor="breast"):
    """
    Effect of lam on the reference drug rank and on the overlap of the top-20 lists.
    ---
    Input:
    - grid (type:pandas.DataFrame): anchor_experiments.csv
    - path (type:pathlib.Path or str): Output PNG file
    - emb (type:str): Pseudo-disease mode
    - anchor (type:str): Anchor name
    ---
    Output:
    - None
    """
    d = grid[(grid.emb_mode == emb) & (grid.anchor == anchor)].sort_values("lam")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for c, (lab, col) in SUMMARY_COND.items():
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
