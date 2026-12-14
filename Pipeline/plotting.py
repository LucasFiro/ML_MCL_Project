"""
All the figures. Every function receives tables already computed and writes a PNG.

Contents
    1. Figures of main.py run       (CV, degree bias)
    2. Signature size               (main.py signature-size)
    3. Before / after comparison    (main.py compare)
    4. Patient specificity          (main.py specificity)
    5. Healthy tissue as reference  (main.py normal-ref, signature-diag)
    6. Where is the info lost?      (main.py bottleneck)
    7. Anchored variant             (main.py anchor)
    8. Disease vote vs pseudo-disease (main.py vote)
    9. Which PageRank?              (main.py pagerank)
   10. Three-step summary          (main.py steps)
   11. Held-out evaluation         (main.py final)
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
# Fixed order of the configuration colours (validated categorical order: blue, orange, aqua, yellow, magenta)
CONFIG_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]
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
#------------ 3. Before / after comparison --------------------#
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
def fig_drugs(res, steps, n_drugs, path):
    """
    Before / after figure of sub-goal 2 (patient profile -> drugs).
    ---
    Input:
    - res (type:pandas.DataFrame): Output of the comparison
    - steps (type:list): Step names
    - n_drugs (type:int): Number of ranked drugs
    - path (type:pathlib.Path or str): Output PNG file
    ---
    Output:
    - None
    """
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    _bars(axes[0], res, steps, "median_rank")
    axes[0].axhline(n_drugs / 2, color="k", ls="--", lw=0.8, label="hasard (n/2)")
    axes[0].set_ylabel(f"rang médian (sur {n_drugs} ; plus bas = mieux)")
    axes[0].set_title("Médicaments de référence, toutes patientes")
    _legend(fig, axes[0])
    _bars(axes[1], res, steps, "jaccard_top20_spec")
    axes[1].set_ylabel("Jaccard intra − inter sous-type")
    axes[1].set_title("Top-20 médicaments propres au sous-type")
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
#------------ 4. Patient specificity --------------------#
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
    cfg_colors = {c: col for c, col in zip(configs, CONFIG_COLORS)}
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
    h0, l0 = axes[0].get_legend_handles_labels()
    ax = axes[2]
    if len(hit):
        x = np.arange(len(configs))
        for j, (c, (lab, col)) in enumerate(COND.items()):
            v = [hit[(hit.config == cfg) & (hit.condition == c)].iloc[0] for cfg in configs]
            ax.bar(x + (j - 1) * 0.27, [100 * vi["hit10"] for vi in v], 0.27, color=col, label=lab,
                   yerr=[[100 * (vi["hit10"] - vi["ci_low"]) for vi in v],
                         [100 * (vi["ci_high"] - vi["hit10"]) for vi in v]], capsize=2)
        ax.set_xticks(x, configs, rotation=25 if len(configs) > 2 else 0, ha="right" if len(configs) > 2 else "center")
        ax.set_ylabel("% de patientes")
        ax.set_title("Maladie « breast » dans le top 10\n(bleu = réel ; gris = hasard / même degré)",
                     fontsize=9)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("La prédiction est-elle propre à la patiente ?  (* : p de permutation < 0.05 ; barres : IC 95 %)",
                 fontweight="bold")
    fig.legend(h0, l0, loc="lower center", ncol=min(len(l0), 4), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06 + 0.035 * ((len(l0) - 1) // 4), 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Figure : {path.resolve()}")


#############################
#------------ 5. Healthy tissue as reference (main.py normal-ref, signature-diag) --------------------#
#############################
REAL_BLUE = "#257de0"
NR_COND = {"real": ("réel", REAL_BLUE), "random": ("gènes au hasard", "#c8c8c8"),
           "degree_matched": ("gènes même degré", "#8c8c8c")}
INK, INK2 = "#191919", "#666666"
DIVERGING = matplotlib.colors.LinearSegmentedColormap.from_list(
    "bleu_rouge", ["#0e3d7e", "#338ced", "#efefef", "#ec4647", "#8f1d1e"])
SEQUENTIAL = matplotlib.colors.LinearSegmentedColormap.from_list(
    "bleu", ["#f4f8fd", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])
NR_RC = {**NO_SPINES, "font.size": 9, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": INK,
         "xtick.color": INK2, "ytick.color": INK2, "axes.titleweight": "bold", "axes.titlesize": 10,
         "axes.titlelocation": "left"}


def _wrap(name: str) -> str:
    """
    Put a long configuration name on two lines (at the first space after the middle).
    ---
    Input:
    - name (type:str): Configuration name
    ---
    Output:
    - wrapped(type:str): Name with a line break
    """
    if len(name) < 12 or " " not in name:
        return name
    cut = name.find(" ", len(name) // 2 - 2)
    cut = cut if cut > 0 else name.rfind(" ")
    return name[:cut] + "\n" + name[cut + 1:]


def _cond_bars(ax, summary, configs, col, scale=1.0, label_real="{:.0f}"):
    """
    Grouped bars real / random / degree-matched for every configuration; value written on the real bar.
    ---
    Input:
    - ax (type:matplotlib.axes.Axes): Axes
    - summary (type:pandas.DataFrame): One row per (config, condition)
    - configs (type:list): Configuration names (x order)
    - col (type:str): Metric to plot
    - scale (type:float): Multiplier of the values
    - label_real (type:str): Format of the value written above the real bar
    ---
    Output:
    - None
    """
    x = np.arange(len(configs))
    w = 0.27
    for j, (c, (lab, color)) in enumerate(NR_COND.items()):
        v = [summary[(summary.config == cfg) & (summary.condition == c)][col].iloc[0] * scale for cfg in configs]
        ax.bar(x + (j - 1) * w, v, w, color=color, label=lab, edgecolor="white", linewidth=1)
        if c == "real":
            for xi, vi in zip(x + (j - 1) * w, v):
                ax.text(xi, vi, label_real.format(vi), ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(x, [_wrap(c) for c in configs], fontsize=8)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)


@_style(**NR_RC)
def fig_normal_qc(X, X_ref, labels, path, n_genes=2000):
    """
    Checks before using the normal tissue: same scale as the tumours, and where it sits among them.
    ---
    Input:
    - X (type:numpy.ndarray): Tumours (patients x genes)
    - X_ref (type:numpy.ndarray): Normal tissue (samples x genes), already aligned
    - labels (type:numpy.ndarray): Subtype of every patient
    - path (type:pathlib.Path or str): Output PNG file
    - n_genes (type:int): Most variable genes used by the PCA
    ---
    Output:
    - None
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = axes[0]
    mt, mn = np.median(X, axis=0), np.median(X_ref, axis=0)
    hb = ax.hexbin(mn, mt, gridsize=60, bins="log", cmap=SEQUENTIAL, mincnt=1, linewidths=0)
    lo, hi = min(mn.min(), mt.min()), max(mn.max(), mt.max())
    ax.plot([lo, hi], [lo, hi], color=INK, lw=0.8, ls="--")
    ax.text(0.03, 0.97, f"{len(mt)} gènes\nécart médian = {np.median(mt - mn):+.2f}\n"
            f"Spearman = {pd.Series(mt).corr(pd.Series(mn), method='spearman'):.3f}",
            transform=ax.transAxes, va="top", fontsize=8, color=INK)
    ax.set_xlabel("médiane du gène, tissu normal")
    ax.set_ylabel("médiane du gène, tumeurs")
    ax.set_title("A. Même échelle ? (1 point = 1 gène)")
    cb = fig.colorbar(hb, ax=ax, shrink=0.8, label="nb de gènes")
    cb.formatter = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    cb.update_ticks()

    ax = axes[1]
    A = np.vstack([X, X_ref]).astype(np.float64)
    top = np.argsort(-A.var(axis=0))[:n_genes]
    A = A[:, top] - A[:, top].mean(axis=0)
    U, sv, _ = np.linalg.svd(A, full_matrices=False)
    pc = U[:, :2] * sv[:2]
    var = sv ** 2 / (sv ** 2).sum()
    nt = len(X)
    ax.scatter(pc[:nt, 0], pc[:nt, 1], s=7, color="#c8c8c8", lw=0, label=f"tumeurs (n = {nt})")
    ax.scatter(pc[nt:, 0], pc[nt:, 1], s=14, color=REAL_BLUE, lw=0.4, edgecolor="white",
               label=f"tissu normal (n = {len(X_ref)})")
    for st in sorted(set(labels)):  # centre of every subtype, labelled directly
        c = pc[:nt][labels == st].mean(axis=0)
        ax.scatter(*c, s=40, color=INK, marker="D", zorder=4)
        ax.annotate(st, c, xytext=(5, 4), textcoords="offset points", fontsize=8.5, color=INK, fontweight="bold")
    ax.set_xlabel(f"PC1 ({100 * var[0]:.0f} %)")
    ax.set_ylabel(f"PC2 ({100 * var[1]:.0f} %)")
    ax.set_title(f"B. ACP tumeurs + normal ({n_genes} gènes les plus variables)")
    ax.legend(fontsize=8, frameon=False, loc="best")
    _save(fig, path)


@_style(**NR_RC)
def fig_markers(table: pd.DataFrame, path, refs=("cohorte", "normal"),
                titles=("réf. = cohorte (original)", "réf. = tissu normal")):
    """
    Marker genes x subtypes: median z-score and % of the signatures that contain the gene,
    with the cohort reference and with the normal tissue reference.
    ---
    Input:
    - table (type:pandas.DataFrame): Output of analysis.marker_table
    - path (type:pathlib.Path or str): Output PNG file
    - refs (type:tuple): Reference names (columns of the figure)
    - titles (type:tuple): Column titles
    ---
    Output:
    - None
    """
    genes = list(dict.fromkeys(table["gene"]))
    groups = table.drop_duplicates("gene").set_index("gene")["group"]
    subtypes = list(dict.fromkeys(table["subtype"]))
    vmax = float(np.clip(np.nanpercentile(np.abs(table["median_z"]), 95), 1, 8))
    fig, axes = plt.subplots(2, len(refs), figsize=(4.3 * len(refs) + 1.6, 9.2))
    for j, ref in enumerate(refs):
        d = table[table.ref == ref]
        for i, (col, cmap, norm, fmt, unit) in enumerate([
                ("median_z", DIVERGING, matplotlib.colors.Normalize(-vmax, vmax), "{:+.1f}", "z-score médian"),
                ("pct_in_signature", SEQUENTIAL, matplotlib.colors.Normalize(0, 100), "{:.0f}",
                 "% de patientes avec le gène dans leur signature")]):
            ax = axes[i, j]
            M = d.pivot(index="gene", columns="subtype", values=col).loc[genes, subtypes].to_numpy()
            im = ax.imshow(M, cmap=cmap, norm=norm, aspect="auto")
            for a in range(M.shape[0]):
                for b in range(M.shape[1]):
                    rgba = cmap(norm(M[a, b]))
                    dark = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2] < 0.55
                    ax.text(b, a, fmt.format(M[a, b]), ha="center", va="center", fontsize=7.5,
                            color="white" if dark else INK)
            ax.set_xticks(range(len(subtypes)), subtypes)
            ax.set_yticks(range(len(genes)), [f"{g}  ({groups[g]})" for g in genes] if j == 0 else [])
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            for a in range(1, len(genes)):  # thin separators between gene groups
                if groups[genes[a]] != groups[genes[a - 1]]:
                    ax.axhline(a - 0.5, color="white", lw=2.5)
            ax.set_title(f"{titles[j]}\n{unit}", fontsize=9.5)
            if j == len(refs) - 1:
                fig.colorbar(im, ax=axes[i, :].tolist(), shrink=0.75, pad=0.02)
    fig.suptitle("Ce que la signature « voit » des gènes marqueurs du cancer du sein", fontweight="bold",
                 x=0.02, ha="left")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  {path}")


@_style(**NR_RC)
def fig_normal_summary(summary: pd.DataFrame, per_patient: pd.DataFrame, spec: pd.DataFrame, configs: list,
                       n_drugs: int, n_diseases: int, target: str, path):
    """
    One figure, every sub-goal: real signatures vs the two gene controls, for every configuration.
    ---
    Input:
    - summary (type:pandas.DataFrame): Rows of analysis.normal_ref_metrics with a 'config' column
    - per_patient (type:pandas.DataFrame): Per-patient ranks with a 'config' column
    - spec (type:pandas.DataFrame): Specificity results with a 'config' column
    - configs (type:list): Configuration names (x order)
    - n_drugs (type:int): Number of ranked drugs (chance = n / 2)
    - n_diseases (type:int): Number of diseases
    - target (type:str): Pattern of the target diseases
    - path (type:pathlib.Path or str): Output PNG file
    ---
    Output:
    - None
    """
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.4))
    sets = [c[4:] for c in summary.columns if c.startswith("pct_")]
    titles = {"literature": "gènes connus du sein\n    (PAM50 + drivers)",
              "graph": f"gènes reliés à une maladie\n    « {target} » dans le graphe"}
    for ax, s in zip(axes[0, :2], (sets + [None])[:2]):
        if s is None:
            ax.axis("off")
            continue
        _cond_bars(ax, summary, configs, f"pct_{s}", label_real="{:.1f}")
        ax.set_ylabel("% des gènes de la signature")
        ax.set_title(f"{'AB'[sets.index(s)]}. Signature : part de {titles.get(s, s)}")
    ax = axes[0, 2]
    _cond_bars(ax, summary, configs, "hit@10", 100)
    ax.set_ylabel("% de patientes")
    ax.set_ylim(0, 105)
    ax.set_title(f"C. Sous-objectif 1 : une maladie\n    « {target} » dans le top 10")

    ax = axes[1, 0]
    real = per_patient[per_patient.condition == "real"]
    data = [real.loc[real.config == c, "best_breast_rank"].dropna().to_numpy() for c in configs]
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                    medianprops={"color": INK, "lw": 1.5}, whiskerprops={"color": INK2},
                    capprops={"color": INK2})
    for patch in bp["boxes"]:
        patch.set_facecolor(REAL_BLUE)
        patch.set_edgecolor("white")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.invert_yaxis()
    ax.axhline(10, color=INK, lw=0.8, ls="--")
    ax.text(0.55, 10, "top 10", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xticks(range(1, len(configs) + 1), [_wrap(c) for c in configs], fontsize=8)
    ax.set_ylabel(f"rang (sur {n_diseases}, échelle log)")
    ax.set_title(f"D. Rang de la 1re maladie « {target} » par patiente\n    (signatures réelles ; haut = mieux)")
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)

    ax = axes[1, 1]
    _cond_bars(ax, summary, configs, "median_rank")
    ax.axhline(n_drugs / 2, color=INK, ls="--", lw=0.8)
    ax.text(len(configs) - 0.5, n_drugs / 2, "hasard", va="bottom", ha="right", fontsize=7.5, color=INK2)
    ax.set_ylabel(f"rang médian (sur {n_drugs} ; plus bas = mieux)")
    ax.set_title(f"E. Sous-objectif 2 : rang des médicaments « {target} »")

    ax = axes[1, 2]
    au = spec[spec["auroc"].notna()].groupby(["config", "condition"])["auroc"].mean().reset_index()
    au = au.rename(columns={"auroc": "mean_auroc"})
    _cond_bars(ax, au, configs, "mean_auroc", label_real="{:.2f}")
    ax.axhline(0.5, color=INK, ls="--", lw=0.8)
    ax.set_ylim(0.3, 1.08)
    ax.set_ylabel("AUROC moyen (0.5 = pas spécifique)")
    ax.set_title("F. Spécificité : bonne maladie / bon médicament\n    chez le bon sous-type (moyenne des cibles)")
    h, lab = axes[0, 2].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("Tissu sain comme référence : la signature réelle fait-elle mieux que des gènes au hasard ?",
                 fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  {path}")


@_style(**NR_RC)
def fig_signature_grid(grid: pd.DataFrame, path):
    """
    Effect of the selection settings on the signature: one row per k, one panel per metric,
    x = std floor, one line per expression filter.
    ---
    Input:
    - grid (type:pandas.DataFrame): Output of analysis.signature_grid
    - path (type:pathlib.Path or str): Output PNG file
    ---
    Output:
    - None
    """
    sets = [c[7:] for c in grid.columns if c.startswith("enrich_")]
    metrics = [("marker_recall", "Gènes marqueurs retrouvés\n(% des patientes du bon sous-type)")]
    metrics += [(f"enrich_{s}", f"Enrichissement en gènes {'connus du sein' if s == 'literature' else 'breast du graphe'}\n(× le hasard)")
                for s in sets]
    metrics += [("subtype_spec", "Signatures propres au sous-type\n(Jaccard intra − inter)")]
    metrics = [(c, t) for c, t in metrics if grid[c].notna().any()]
    ks = sorted(grid["k"].unique())
    mes = sorted(grid["min_expr"].unique())
    fig, axes = plt.subplots(len(ks), len(metrics), figsize=(4.2 * len(metrics), 3.3 * len(ks)), squeeze=False)
    for i, k in enumerate(ks):
        for j, (col, title) in enumerate(metrics):
            ax = axes[i, j]
            for c, me in zip(CONFIG_COLORS, mes):
                d = grid[(grid.k == k) & (grid.min_expr == me)].sort_values("std_floor_q")
                ax.plot(d["std_floor_q"], d[col], "o-", color=c, lw=2, ms=6,
                        label=f"filtre expression ≥ quantile {me:g}" if me > 0 else "sans filtre d'expression")
            if col.startswith("enrich_"):
                ax.axhline(1, color=INK, lw=0.8, ls="--")
            ax.set_xticks(sorted(grid["std_floor_q"].unique()))
            ax.grid(color="#e6e6e6", lw=0.6)
            ax.set_axisbelow(True)
            if i == 0:
                ax.set_title(title, fontsize=9.5)
            if i == len(ks) - 1:
                ax.set_xlabel("plancher de l'écart-type normal (std_floor_q)")
            if j == 0:
                ax.set_ylabel(f"k = {k} gènes", fontweight="bold")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(lab), fontsize=8.5, frameon=False)
    fig.suptitle("Sélection de la signature (réf. tissu normal, gènes ↑) : quels réglages font remonter la biologie ?",
                 fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  {path}")


#############################
#------------ 6. Where is the information lost? (main.py bottleneck) --------------------#
#############################
@_style(**NR_RC)
def fig_bottleneck(stages: pd.DataFrame, dec_pipe: pd.DataFrame, dec_nodes: pd.DataFrame, stage_labels: list,
                   n_classes: int, n_drugs: int, path, gap_tol: float = 0.03):
    """
    Information left at every stage of the pipeline (real signatures vs null controls), one row
    per configuration, and the decoder alone on real disease nodes vs on the pseudo-diseases.
    ---
    Input:
    - stages (type:pandas.DataFrame): config, condition, stage, balanced_accuracy, similarity
    - dec_pipe (type:pandas.DataFrame): config, condition, median_rank (decoder on the pseudo-diseases)
    - dec_nodes (type:pandas.DataFrame): input, kind, median_rank (decoder on real nodes)
    - stage_labels (type:list): (stage key, label) in pipeline order
    - n_classes (type:int): Number of subtypes (chance level)
    - n_drugs (type:int): Number of drugs (chance rank = n / 2)
    - path (type:pathlib.Path or str): Output PNG file
    - gap_tol (type:float): The information is 'lost' at the first stage after the signature where
      real - best control < gap_tol (balanced accuracy)
    ---
    Output:
    - None
    """
    configs = list(dict.fromkeys(stages["config"]))
    keys = [k for k, _ in stage_labels]
    x_of = {k: i for i, k in enumerate(keys)}
    fig = plt.figure(figsize=(17, 4.3 * len(configs) + 0.6))
    gs = fig.add_gridspec(len(configs), 3, width_ratios=[1, 1, 1.15])
    for r, cfg in enumerate(configs):
        d = stages[stages.config == cfg]
        lost = None
        for k in keys[2:]:  # first stage after the signature where real ~ controls
            v = d[d.stage == k].set_index("condition")["balanced_accuracy"]
            if "real" in v and len(v) > 1 and v["real"] - v.drop("real").max() < gap_tol:
                lost = k
                break
        for j, (col, ylab, ylim) in enumerate([
                ("balanced_accuracy", "sous-type PAM50 retrouvé\n(balanced accuracy, CV 5 plis)", (0, 1.12)),
                ("similarity", "ressemblance entre patientes\n(Spearman moyen ; 1 = même sortie)", (0, 1.12))]):
            ax = fig.add_subplot(gs[r, j])
            if lost is not None:
                ax.axvspan(x_of[lost] - 0.5, len(keys) - 0.5, color="#fbe3e3", lw=0, zorder=0)
                if j == 0:
                    ax.text(x_of[lost] - 0.4, 1.08, "la patiente n'apporte plus rien\n(réel = gènes au hasard)",
                            va="top", fontsize=8, color="#b42318", fontweight="bold")
            for c, (lab, color) in NR_COND.items():
                dc = d[d.condition == c].set_index("stage").reindex(keys)
                ax.plot(range(len(keys)), dc[col], "o-", color=color, lw=2.2 if c == "real" else 1.6,
                        ms=7 if c == "real" else 6, label=lab, zorder=3 if c == "real" else 2)
                if c == "real":
                    for xi, vi in enumerate(dc[col]):
                        if pd.notna(vi):
                            ax.annotate(f"{vi:.2f}", (xi, vi), xytext=(0, 7), textcoords="offset points",
                                        ha="center", fontsize=7.5, color=INK)
            if col == "balanced_accuracy":
                ax.axhline(1 / n_classes, color=INK, ls="--", lw=0.8)
                ax.text(len(keys) - 0.55, 1 / n_classes + 0.01, "hasard", ha="right", fontsize=7.5, color=INK2)
            ax.set_ylim(*ylim)
            ax.set_xlim(-0.5, len(keys) - 0.5)
            ax.set_xticks(range(len(keys)), [lab for _, lab in stage_labels] if r == len(configs) - 1 else [],
                          fontsize=8)
            ax.set_ylabel(ylab)
            ax.grid(axis="y", color="#e6e6e6", lw=0.6)
            ax.set_axisbelow(True)
            letter = "AB"[j] if r == 0 else "DE"[j]
            ax.set_title(f"{letter}. {cfg}\n    " + ("que sait-on encore de la patiente ?" if j == 0
                                                       else "les patientes ont-elles des sorties différentes ?"))
            ax.set_yticks(np.arange(0, 1.01, 0.2))
            if r == 0 and j == 0:
                ax.legend(fontsize=8, frameon=False, loc="lower left")

    ax = fig.add_subplot(gs[:, 2])
    rows = [(r["input"], r["median_rank"], REAL_BLUE if r["kind"] == "vrai nœud" else "#c8c8c8")
            for _, r in dec_nodes.iterrows()]
    for _, r in dec_pipe.iterrows():
        lab = f"pipeline {r['config']}\n{NR_COND[r['condition']][0]}"
        rows.append((lab, r["median_rank"], "#f47230" if r["condition"] == "real" else "#8c8c8c"))
    rows.sort(key=lambda t: t[1])
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [t[1] for t in rows], color=[t[2] for t in rows], edgecolor="white", height=0.75)
    for yi, t in zip(y, rows):
        ax.text(t[1] + n_drugs * 0.01, yi, f"{t[1]:.0f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [t[0] for t in rows], fontsize=8)
    ax.axvline(n_drugs / 2, color=INK, ls="--", lw=0.8)
    ax.text(n_drugs / 2, len(rows) - 0.3, " hasard (n/2)", fontsize=7.5, color=INK2, va="bottom")
    ax.set_xlim(0, n_drugs * 1.08)
    ax.set_xlabel(f"rang médian des médicaments du sein (sur {n_drugs} ; plus bas = mieux)")
    ax.set_title("C. Le décodeur TxGNN seul :\n    vrais nœuds maladie vs pseudo-maladies")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (REAL_BLUE, "#f47230", "#8c8c8c", "#c8c8c8")]
    ax.legend(handles, ["vrai nœud maladie", "pseudo-maladie (signature réelle)",
                        "pseudo-maladie (gènes au hasard)", "maladie au hasard"],
              fontsize=7.5, frameon=False, loc="lower right")
    fig.suptitle("Où le pipeline perd-il l'information de la patiente ?", fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  {path}")


#############################
#------------ 7. Anchored variant (main.py anchor) --------------------#
#############################
@_style(**NR_RC)
def fig_anchor(summary: pd.DataFrame, spec: pd.DataFrame, n_drugs: int, path):
    """
    Anchored variant vs pipeline without anchor: one row per anchor, x = lam (weight of the
    patient's deviation), real signatures vs null controls. Dotted line = pipeline without anchor.
    ---
    Input:
    - summary (type:pandas.DataFrame): Output of analysis.anchor_comparison (summary)
    - spec (type:pandas.DataFrame): Output of analysis.anchor_comparison (specificity)
    - n_drugs (type:int): Number of drugs (chance rank = n / 2)
    - path (type:pathlib.Path or str): Output PNG file
    ---
    Output:
    - None
    """
    anchors = [a for a in dict.fromkeys(summary["anchor"]) if a != "sans ancre"]
    au = spec[spec["auroc"].notna()]
    targets = list(dict.fromkeys(au["target"]))
    panels = [("median_rank", "rang médian des médicaments du sein\n(plus bas = mieux)")]
    panels += [(t, f"AUROC {t}\n(0.5 = pas spécifique)") for t in targets]
    panels += [("list_similarity", "ressemblance des top-20 entre patientes\n(1 = même liste pour toutes)")]
    fig, axes = plt.subplots(len(anchors), len(panels), figsize=(4.1 * len(panels), 3.5 * len(anchors) + 0.5),
                             squeeze=False)
    for i, a in enumerate(anchors):
        for j, (col, ylab) in enumerate(panels):
            ax = axes[i, j]
            is_auc = col in targets
            for c, (lab, color) in NR_COND.items():
                if is_auc:
                    d = au[(au.anchor == a) & (au.target == col) & (au.condition == c)].sort_values("lam")
                    y, base = d["auroc"], au[(au.anchor == "sans ancre") & (au.target == col) & (au.condition == c)]
                else:
                    d = summary[(summary.anchor == a) & (summary.condition == c)].sort_values("lam")
                    y, base = d[col], summary[(summary.anchor == "sans ancre") & (summary.condition == c)]
                ax.plot(d["lam"], y, "o-", color=color, lw=2.2 if c == "real" else 1.5, ms=6 if c == "real" else 5,
                        label=lab, zorder=3 if c == "real" else 2)
                if c == "real":
                    b = base["auroc" if is_auc else col].iloc[0]
                    ax.axhline(b, color=color, ls=":", lw=1.3, label="sans ancre (réel)")
                    if is_auc:
                        ax.fill_between(d["lam"], d["ci_low"], d["ci_high"], color=color, alpha=0.15, lw=0)
                        for x, yy, pv in zip(d["lam"], d["auroc"], d["perm_p"]):
                            if pv < 0.05:
                                ax.text(x, yy + 0.02, "*", ha="center", fontsize=12, color=INK)
            if col == "median_rank":
                ax.axhline(n_drugs / 2, color=INK, ls="--", lw=0.8)
                ax.text(ax.get_xlim()[1], n_drugs / 2, "hasard ", ha="right", va="bottom", fontsize=7.5, color=INK2)
            if is_auc:
                ax.axhline(0.5, color=INK, ls="--", lw=0.8)
                ax.set_ylim(0.25, 1.0)
            if col == "list_similarity":
                ax.set_ylim(0, 1.05)
            ax.grid(color="#e6e6e6", lw=0.6)
            ax.set_axisbelow(True)
            ax.set_title(f"ancre « {a} »" if j == 0 else "", fontsize=10)
            ax.set_ylabel(ylab, fontsize=8.5)
            if i == len(anchors) - 1:
                ax.set_xlabel("λ (poids de la déviation de la patiente)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(lab), fontsize=8.5, frameon=False)
    fig.suptitle("Variante ancrée : partir d'un vrai nœud maladie aide-t-il, et la patiente apporte-t-elle "
                 "plus que des gènes au hasard ?  (* : p < 0.05 ; bande : IC 95 %)",
                 fontweight="bold", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  {path}")


#############################
#------------ 8. Disease vote vs pseudo-disease (main.py vote) --------------------#
#############################
@_style(**NR_RC)
def fig_vote(summary: pd.DataFrame, spec: pd.DataFrame, n_drugs: int, n_classes: int, ceiling: float, path,
             title: str, ceiling_node: str = "breast cancer"):
    """
    One panel per metric, x = method, bars = real / random genes / same-degree genes.
    ---
    Input:
    - summary (type:pandas.DataFrame): Output of analysis.vote_comparison (summary)
    - spec (type:pandas.DataFrame): Output of analysis.vote_comparison (spec)
    - n_drugs (type:int): Number of ranked drugs (chance = n / 2)
    - n_classes (type:int): Number of subtypes (chance = 1 / n)
    - ceiling (type:float): Median rank with the real disease node (NaN = no line)
    - path (type:pathlib.Path): Output PNG file
    - title (type:str): Title of the figure
    - ceiling_node (type:str): Name of that node
    ---
    Output:
    - None
    """
    methods = list(dict.fromkeys(summary["method"]))
    au = spec[spec["auroc"].notna()]
    targets = list(dict.fromkeys(au["target"]))
    x, w = np.arange(len(methods)), 0.27
    fig, axes = plt.subplots(1, 3 + len(targets), figsize=(4.3 * (3 + len(targets)), 4.6))

    def bars(ax, get, base=0.0, fmt="{:.0f}", ci=None):
        """ci(methods) -> (low, high, p) of the real bars: error bar, value above it, * if p < 0.05."""
        for j, (c, (lab, color)) in enumerate(NR_COND.items()):
            v = np.array([get(m, c) for m in methods], dtype=float)
            xs = x + (j - 1) * w
            lo, hi, pv = ci(methods) if (ci and c == "real") else (v, v, np.ones_like(v))
            ax.bar(xs, v - base, w, bottom=base, color=color, label=lab, edgecolor="white", linewidth=1,
                   yerr=np.vstack([v - lo, hi - v]) if (ci and c == "real") else None, capsize=3)
            if c == "real":
                for xi, vi, top, p in zip(xs, v, hi, pv):
                    ax.text(xi, max(top, base), fmt.format(vi) + ("*" if p < 0.05 else ""), ha="center",
                            va="bottom", fontsize=7.5, color=INK)
        ax.set_xticks(x, [_wrap(m) for m in methods], fontsize=8)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)

    def s_get(col):
        return lambda m, c: summary[(summary.method == m) & (summary.condition == c)][col].iloc[0]

    ax = axes[0]
    bars(ax, s_get("median_rank"))
    ax.axhline(n_drugs / 2, color=INK, ls="--", lw=0.8)
    ax.text(len(methods) - 0.5, n_drugs / 2, "hasard", ha="right", va="bottom", fontsize=7.5, color=INK2)
    if np.isfinite(ceiling):
        ax.axhline(ceiling, color="#f47230", ls=":", lw=1.4)
        ax.text(-0.45, ceiling, f"vrai nœud « {ceiling_node} »", va="top", fontsize=7.5, color="#f47230")
    ax.set_ylabel(f"rang médian (sur {n_drugs} ; plus bas = mieux)")
    ax.set_title("A. Rang des médicaments du sein")

    for k, (ax, t) in enumerate(zip(axes[1:1 + len(targets)], targets)):
        d = au[au.target == t]
        get = lambda m, c, d=d: d[(d.config == m) & (d.condition == c)]["auroc"].iloc[0]  # noqa: E731
        ci = lambda ms, d=d: [np.array([d[(d.config == m) & (d.condition == "real")][col].iloc[0] for m in ms])  # noqa: E731
                              for col in ("ci_low", "ci_high", "perm_p")]
        bars(ax, get, base=0.5, fmt="{:.2f}", ci=ci)
        ax.axhline(0.5, color=INK, ls="--", lw=0.8)
        ax.set_ylim(min(0.25, d["auroc"].min() - 0.05), 1.08)
        ax.set_ylabel("AUROC (0.5 = pas spécifique)")
        ax.set_title(f"{'BC'[k]}. Spécificité : {t}")

    ax = axes[1 + len(targets)]
    bars(ax, s_get("bacc_drugs"), fmt="{:.2f}")
    ax.axhline(1 / n_classes, color=INK, ls="--", lw=0.8)
    ax.text(len(methods) - 0.5, 1 / n_classes, "hasard", ha="right", va="bottom", fontsize=7.5, color=INK2)
    ax.set_ylim(0, 1)
    ax.set_ylabel("balanced accuracy (CV 5 plis)")
    ax.set_title("D. Sous-type PAM50 retrouvé\n    depuis les scores médicaments")

    ax = axes[2 + len(targets)]
    bars(ax, s_get("list_similarity"), fmt="{:.2f}")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Jaccard moyen entre patientes\n(1 = même liste pour toutes)")
    ax.set_title("E. Ressemblance des top-20\n    (plus bas = plus personnalisé)")

    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle(f"{title}   (* : p de permutation < 0.05 ; barres : IC 95 %)", fontweight="bold", x=0.01,
                 ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  {path}")


#############################
#------------ 9. Which PageRank? (main.py pagerank) --------------------#
#############################
@_style(**NR_RC)
def fig_pagerank_grid(res: pd.DataFrame, spec: pd.DataFrame, choice: pd.DataFrame, current: str, n_drugs: int,
                      n_diseases: int, path):
    """
    Every PageRank setting (one row, best first), real signatures vs null controls: one panel per metric.
    ---
    Input:
    - res (type:pandas.DataFrame): Output of analysis.pagerank_grid (res)
    - spec (type:pandas.DataFrame): Output of analysis.pagerank_grid (spec)
    - choice (type:pandas.DataFrame): Output of analysis.pagerank_choice (order of the rows)
    - current (type:str): Name of the setting used so far
    - n_drugs (type:int): Number of ranked drugs (chance = n / 2)
    - n_diseases (type:int): Number of diseases
    - path (type:pathlib.Path or str): Output PNG file
    ---
    Output:
    - None
    """
    configs = list(choice["config"])
    labels = [f"{c}  [{s:+.2f}]" + ("  ★" if i == 0 else "") + ("  (actuel)" if c == current else "")
              for i, (c, s) in enumerate(zip(choice["config"], choice["score"]))]
    au = spec[spec["auroc"].notna()].groupby(["config", "condition"])["auroc"].mean().rename("auroc_mean")
    res = res.join(au, on=["config", "condition"])
    panels = [("hit@10", 100, "% de patientes", "A. Maladie « breast »\n    dans le top 10", False),
              ("auroc_mean", 1, "AUROC moyen (0.5 = pas spécifique)", "B. Spécificité : maladie du\n    sous-type (moyenne des cibles)", False),
              ("breast_rank_median", 1, f"rang médian (sur {n_diseases}, log)", "C. Rang de la 1re maladie\n    « breast » (gauche = mieux)", True),
              ("top10_genes_median", 1, "nb médian de gènes (log)", "D. Taille des maladies\n    du top 10", True)]
    if "vote_median_rank" in res:
        panels.append(("vote_median_rank", 1, f"rang médian (sur {n_drugs})",
                       "E. Médicaments du sein, vote\n    (info, pas utilisé pour choisir)", False))
    y = np.arange(len(configs))[::-1]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels) + 3.2, 0.42 * len(configs) + 2.2),
                             sharey=True)
    marks = {"real": ("o", 55), "random": ("o", 32), "degree_matched": ("s", 28)}
    for ax, (col, scale, xlab, title, log) in zip(axes, panels):
        for c, (lab, color) in NR_COND.items():
            d = res[res.condition == c].set_index("config").reindex(configs)
            ax.scatter(d[col] * scale, y, marker=marks[c][0], s=marks[c][1], color=color, label=lab,
                       zorder=3 if c == "real" else 2, edgecolor="white", linewidth=0.5)
        ax.axhspan(y[0] - 0.5, y[0] + 0.5, color="#e8f1fc", lw=0, zorder=0)
        if current in configs:
            yc = y[configs.index(current)]
            ax.axhspan(yc - 0.5, yc + 0.5, color="#fdeee6", lw=0, zorder=0)
        if col == "auroc_mean":
            ax.axvline(0.5, color=INK, ls="--", lw=0.8)
        if col == "vote_median_rank":
            ax.axvline(n_drugs / 2, color=INK, ls="--", lw=0.8)
        if log:
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(xlab)
        ax.set_title(title)
        ax.grid(axis="x", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y, labels, fontsize=8)
    axes[0].set_ylim(-0.6, len(configs) - 0.4)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("Quel PageRank ? [score] = (hit@10 réel − meilleur contrôle) + (AUROC réel − meilleur contrôle) ; "
                 "bleu = meilleur, orange = actuel", fontweight="bold", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  {path}")


@_style(**NR_RC)
def fig_top_diseases(table: pd.DataFrame, path, titles: dict | None = None):
    """
    Diseases most often in the top 10 of the real patients, one panel per setting
    (blue = 'breast' disease), with their number of genes in the graph.
    ---
    Input:
    - table (type:pandas.DataFrame): Output of analysis.top_disease_table
    - path (type:pathlib.Path or str): Output PNG file
    - titles (type:dict or None): Setting -> panel title
    ---
    Output:
    - None
    """
    configs = list(dict.fromkeys(table["config"]))
    n = table.groupby("config").size().max()
    fig, axes = plt.subplots(1, len(configs), figsize=(6.4 * len(configs), 0.32 * n + 1.6), squeeze=False)
    for ax, cfg in zip(axes[0], configs):
        d = table[table.config == cfg].reset_index(drop=True)
        y = np.arange(len(d))[::-1]
        ax.barh(y, d["pct_patients"], color=[REAL_BLUE if b else "#c8c8c8" for b in d["is_breast"]],
                edgecolor="white", height=0.75)
        for yi, (p, g) in zip(y, zip(d["pct_patients"], d["n_genes"])):
            ax.text(p + 0.8, yi, f"{g} gène{'s' if g > 1 else ''}", va="center", fontsize=7.5, color=INK2)
        ax.set_yticks(y, [nm if len(nm) <= 42 else nm[:40] + "…" for nm in d["disease"]], fontsize=8)
        ax.set_xlim(0, min(100, d["pct_patients"].max() * 1.25 + 5))
        ax.set_xlabel("% de patientes avec la maladie dans leur top 10")
        ax.set_title((titles or {}).get(cfg, cfg))
        ax.grid(axis="x", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle("Quelles maladies sortent du PageRank ? (bleu = maladie « breast »)", fontweight="bold",
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  {path}")


@_style(**NR_RC)
def fig_vote_n(summary: pd.DataFrame, spec: pd.DataFrame, n_drugs: int, n_classes: int, ceiling: float, path,
               title: str, ceiling_node: str = "breast cancer"):
    """
    Rank vote as a function of the number of voting diseases, for a few PageRank settings ('pagerank'
    column): real signatures (colour of the setting, 95 % CI band for the AUROCs, * : p < 0.05) vs the
    two null controls (grey), pseudo-disease of the same setting as a dotted line.
    ---
    Input:
    - summary (type:pandas.DataFrame): analysis.vote_comparison (summary) with a 'pagerank' column
    - spec (type:pandas.DataFrame): analysis.vote_comparison (spec) with a 'pagerank' column
    - n_drugs (type:int): Number of ranked drugs (chance = n / 2)
    - n_classes (type:int): Number of subtypes (chance = 1 / n)
    - ceiling (type:float): Median rank with the real disease node (NaN = no line)
    - path (type:pathlib.Path or str): Output PNG file
    - title (type:str): Title of the figure
    - ceiling_node (type:str): Name of that node
    ---
    Output:
    - None
    """
    settings = list(dict.fromkeys(summary["pagerank"]))
    colors = {p: c for p, c in zip(settings, CONFIG_COLORS)}
    styles = {p: ls for p, ls in zip(settings, ["-", "--", ":", "-."])}
    au = spec[spec["auroc"].notna()]
    targets = list(dict.fromkeys(au["target"]))
    panels = [("median_rank", f"rang médian (sur {n_drugs} ; plus bas = mieux)", "A. Rang des médicaments du sein")]
    panels += [(t, "AUROC (0.5 = pas spécifique)", f"{'BC'[k]}. Spécificité : {t}") for k, t in enumerate(targets)]
    panels += [("bacc_drugs", "balanced accuracy (CV 5 plis)", "D. Sous-type PAM50 retrouvé\n    depuis les médicaments"),
               ("list_similarity", "Jaccard moyen entre patientes", "E. Ressemblance des top-20\n    (plus bas = plus personnalisé)")]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 4.6))
    ns = sorted(summary.loc[summary.kind == "rrf", "n_vote"].unique())
    for ax, (col, ylab, ttl) in zip(axes, panels):
        is_auc = col in targets
        for p in settings:
            if is_auc:
                d = au[(au.pagerank == p) & (au.target == col)]
                val = "auroc"
            else:
                d, val = summary[summary.pagerank == p], col
            v = d[d.kind == "rrf"]
            for c, (lab, gray) in NR_COND.items():
                dc = v[v.condition == c].sort_values("n_vote")
                if c == "real":
                    ax.plot(dc["n_vote"], dc[val], "o-", color=colors[p], lw=2.2, ms=6, zorder=3)
                    if is_auc:
                        ax.fill_between(dc["n_vote"], dc["ci_low"], dc["ci_high"], color=colors[p], alpha=0.12, lw=0)
                        for x, y, pv in zip(dc["n_vote"], dc["auroc"], dc["perm_p"]):
                            if pv < 0.05:
                                ax.text(x, y + 0.015, "*", ha="center", fontsize=12, color=colors[p])
                else:
                    ax.plot(dc["n_vote"], dc[val], marker="o" if c == "random" else "s", ls=styles[p], color=gray,
                            lw=1.2, ms=4, zorder=2)
            pseudo = d[(d.kind == "pseudo") & (d.condition == "real")][val]
            if len(pseudo):
                ax.axhline(pseudo.iloc[0], color=colors[p], ls=":", lw=1.5)
        if col == "median_rank":
            ax.axhline(n_drugs / 2, color=INK, ls="--", lw=0.8)
            if np.isfinite(ceiling):
                ax.axhline(ceiling, color=INK2, ls="-.", lw=0.9)
                ax.text(ns[0], ceiling, f" vrai nœud « {ceiling_node} »", va="bottom", fontsize=7.5, color=INK2)
        if is_auc:
            ax.axhline(0.5, color=INK, ls="--", lw=0.8)
            ax.set_ylim(min(0.25, au[au.target == col]["ci_low"].min() - 0.03), 1.0)
        if col == "bacc_drugs":
            ax.axhline(1 / n_classes, color=INK, ls="--", lw=0.8)
            ax.set_ylim(0, 1)
        if col == "list_similarity":
            ax.set_ylim(0, None)
        ax.set_xscale("log")
        ax.set_xticks(ns, [f"{n:g}" for n in ns])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("nb de maladies qui votent")
        ax.set_ylabel(ylab)
        ax.set_title(ttl)
        ax.grid(color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=colors[p], lw=2.2, marker="o", label=f"vote, PageRank {p}") for p in settings]
    handles += [Line2D([], [], color=colors[p], ls=":", lw=1.5, label=f"pseudo-maladie, PageRank {p}") for p in settings]
    handles += [Line2D([], [], color=NR_COND[c][1], marker="o" if c == "random" else "s", lw=1.2,
                       label=f"{NR_COND[c][0]} (trait = réglage)") for c in ("random", "degree_matched")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.suptitle(f"{title}   (* : p de permutation < 0.05 ; bande : IC 95 %)", fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  {path}")


#############################
#------------ 10. Three-step summary (main.py steps) --------------------#
#############################
STEP_COLORS = ["#8c9aa6", "#257de0", "#00a07a"]


def _delta(cur, prev, lower_better, absolute=False):
    """
    Short label of the change from one step to the next ('' for the first step).
    ---
    Input:
    - cur (type:float): Value of this step
    - prev (type:float or None): Value of the previous step (None = first step)
    - lower_better (type:bool): True if a smaller value is better
    - absolute (type:bool): Show a difference instead of a ratio (AUROC)
    ---
    Output:
    - label(type:str): e.g. 'x 2.0', ': 10', '+0.09' or 'identique'
    """
    if prev is None or not np.isfinite(cur) or not np.isfinite(prev) or prev == 0:
        return ""
    if absolute:
        d = cur - prev
        return "identique" if abs(d) < 0.005 else f"{d:+.2f}"
    r = prev / cur if lower_better else cur / prev
    shown = r if r > 1 else 1 / r
    if round(shown, 1) <= 1.0:  # un "x 1.0" affiche n'est pas une amelioration lisible
        return "identique"
    return f"\u00d7 {shown:.1f}" if r > 1 else f"\u00f7 {shown:.1f}"


@_style(**NR_RC)
def fig_steps(summary: pd.DataFrame, spec: pd.DataFrame, steps: list, n_drugs: int, n_diseases: int,
              vote_n: int, path, ceiling: float = np.nan, ceiling_node: str = "breast cancer",
              conclusion: str | None = None):
    """
    Ablation in three steps (original, + PageRank corrected, + disease vote): one panel per metric,
    grouped bars real / random genes / same-degree genes, with the change from the previous step
    written above every real bar.
    ---
    Input:
    - summary (type:pandas.DataFrame): Output of analysis.improvement_steps (summary)
    - spec (type:pandas.DataFrame): Output of analysis.improvement_steps (spec)
    - steps (type:list): Step names, in order
    - n_drugs (type:int): Number of ranked drugs (chance = n / 2)
    - n_diseases (type:int): Number of diseases
    - vote_n (type:int): Number of voting diseases at the last step (subtitle only)
    - path (type:pathlib.Path or str): Output PNG file
    - ceiling (type:float): Median drug rank with the real disease node (NaN = no line)
    - ceiling_node (type:str): Name of that node
    - conclusion (type:str or None): First line of the title (None = the default conclusion)
    ---
    Output:
    - None
    """
    au = spec[spec["auroc"].notna()]
    drug_t = [t for t in dict.fromkeys(au[au.objective == "2. m\u00e9dicament"]["target"])][:2]
    panels = [("hit@10", 100, False, False, "% de patientes",
               "A. Maladie \u00ab breast \u00bb\n    dans le top 10", None),
              ("breast_rank_median", 1, True, False, f"rang m\u00e9dian (sur {n_diseases})",
               "B. Rang de la 1re maladie\n    \u00ab breast \u00bb", None),
              ("median_rank", 1, True, False, f"rang m\u00e9dian (sur {n_drugs})",
               "C. Rang des m\u00e9dicaments\n    du sein", n_drugs / 2)]
    panels += [(t, 1, False, True, "AUROC (0.5 = pas sp\u00e9cifique)",
                f"{'DE'[i]}. Sp\u00e9cificit\u00e9 :\n    {t}", 0.5) for i, t in enumerate(drug_t)]

    x, w = np.arange(len(steps)), 0.26
    fig, axes = plt.subplots(1, len(panels), figsize=(4.25 * len(panels), 5.3))
    for ax, (col, scale, lower, is_auc, ylab, ttl, ref) in zip(axes, panels):
        if is_auc:
            d = au[au.target == col]
            def get(step, cond, d=d):
                r = d[(d.config == step) & (d.condition == cond)]
                return (float(r["auroc"].iloc[0]), float(r["ci_low"].iloc[0]), float(r["ci_high"].iloc[0]),
                        float(r["perm_p"].iloc[0]) if "perm_p" in r and r["perm_p"].notna().any() else 1.0) \
                    if len(r) else (np.nan,) * 4
        else:
            def get(step, cond, col=col, scale=scale):
                r = summary[(summary.step == step) & (summary.condition == cond)]
                v = float(r[col].iloc[0]) * scale if len(r) else np.nan
                return v, v, v, 1.0

        reals = [get(s, "real") for s in steps]
        base = 0.5 if is_auc else 0.0
        hi_all = []
        for j, (c, (lab, color)) in enumerate(NR_COND.items()):
            v = np.array([get(s, c)[0] for s in steps], dtype=float)
            xs = x + (j - 1) * w
            if c == "real":
                lo = np.array([r[1] for r in reals]);  hi = np.array([r[2] for r in reals])
                ax.bar(xs, v - base, w, bottom=base, color=STEP_COLORS[:len(steps)], edgecolor="white",
                       linewidth=1, label=lab,
                       yerr=np.vstack([v - lo, hi - v]) if is_auc else None, capsize=3)
                hi_all = hi if is_auc else v
            else:
                ax.bar(xs, v - base, w, bottom=base, color=color, edgecolor="white", linewidth=1, label=lab)
                hi_all = np.maximum(hi_all, v) if len(hi_all) else v

        span = (max(np.nanmax(hi_all), base) - min(np.nanmin([r[0] for r in reals]), base)) or 1.0
        prev = None
        for xi, s, r in zip(x - w, steps, reals):
            v, _, hv, p = r
            txt = f"{v:.2f}" if is_auc else (f"{v:.0f}" if abs(v) >= 10 else f"{v:.1f}")
            if is_auc and p < 0.05:
                txt += "*"
            ax.text(xi, max(hv, base) + span * 0.03, txt, ha="center", va="bottom", fontsize=8.5,
                    color=INK, fontweight="bold")
            lab = _delta(v, prev, lower, is_auc)
            if lab:
                ax.text(xi, max(hv, base) + span * 0.115, lab, ha="center", va="bottom", fontsize=8,
                        color="#1a7f5a" if lab.startswith(("\u00d7", "+")) else
                        ("#8c9aa6" if lab == "identique" else "#b42318"), fontweight="bold")
            prev = v

        if ref is not None and not is_auc:
            ax.axhline(ref, color=INK, ls="--", lw=0.8)
            ax.text(len(steps) - 0.45, ref, "hasard", ha="right", va="bottom", fontsize=7.5, color=INK2)
        if is_auc:
            ax.axhline(0.5, color=INK, ls="--", lw=0.8)
            ax.set_ylim(min(0.25, np.nanmin([r[1] for r in reals]) - 0.04), 1.02)
        else:
            ax.set_ylim(0, max(np.nanmax(hi_all), ref or 0) * 1.28)
        if col == "median_rank" and np.isfinite(ceiling):
            ax.axhline(ceiling, color="#f47230", ls=":", lw=1.5)
            ax.text(-0.42, ceiling, f"vrai n\u0153ud \u00ab {ceiling_node} \u00bb", va="bottom",
                    fontsize=7.5, color="#f47230")
        ax.set_xticks(x, [_wrap(s) for s in steps], fontsize=8.5)
        ax.set_xlim(-0.55, len(steps) - 0.45)
        ax.set_ylabel(ylab)
        ax.set_title(ttl + ("\n    (plus bas = mieux)" if lower else ""))
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)

    h, lab = axes[0].get_legend_handles_labels()
    from matplotlib.patches import Patch
    h = [Patch(facecolor=STEP_COLORS[1], edgecolor="white")] + h[1:]
    lab = ["signature r\u00e9elle (couleur = \u00e9tape)"] + lab[1:]
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=9, frameon=False)
    head = conclusion or ("Ce qu'apporte chaque correction : le PageRank r\u00e9pare les maladies, "
                          "le vote am\u00e9liore le rang des m\u00e9dicaments")
    fig.suptitle(f"{head}\n(vote sur {vote_n} maladies ; * : p de permutation < 0.05 ; "
                 "barres : IC 95 %)", fontweight="bold", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 0.92))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  {path}")


#############################
#------------ 11. Held-out evaluation (main.py final) --------------------#
#############################
EN_CONFIG = {"original": "baseline", "+ PageRank corrigé": "+ corrected PageRank",
             "+ vote des maladies": "+ disease vote",
             "cohorte (original)": "cohort reference", "normal |z|": "healthy tissue reference",
             "normal ↑": "healthy tissue, up genes",
             "cohorte + corrections": "cohort ref. + corrections",
             "normal ↑ + corrections": "healthy tissue, up genes + corrections"}
EN_TARGET = {"Her2 → anti-HER2": "HER2 → anti-HER2", "Luminal → hormono": "Luminal → endocrine"}
EN_COND = {"real": "real signature", "random": "random genes",
           "degree_matched": "degree-matched genes"}
PAPER_RC = {**NR_RC, "font.size": 7.5, "axes.titlesize": 7.8, "axes.labelsize": 7.5,
            "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titleweight": "normal",
            "axes.linewidth": 0.6, "legend.fontsize": 7}


def _paper_panel(ax, configs, get, is_auc, fmt, ref, ylab, ttl, letter, ylim=None):
    """
    One panel of a journal-format figure: grouped bars real / random / degree-matched, one group
    per configuration, value label on the real bar, chance line, panel letter.
    ---
    Input:
    - ax (type:matplotlib.axes.Axes): Panel
    - configs (type:list): Configuration names (keys of EN_CONFIG, x order)
    - get (type:callable): get(config, condition) -> (value, ci_low, ci_high, p)
    - is_auc (type:bool): AUROC panel (bars start at 0.5, error bars drawn)
    - fmt (type:str): Format of the value label, e.g. '{:.2f}'
    - ref (type:float or None): Chance level (None = no line)
    - ylab (type:str): y label
    - ttl (type:str): Panel title
    - letter (type:str): Panel letter
    - ylim (type:tuple or None): Explicit y limits (None = automatic)
    ---
    Output:
    - None
    """
    x, w = np.arange(len(configs)), 0.26
    reals = [get(c, "real") for c in configs]
    base = 0.5 if is_auc else 0.0
    hi_all = []
    for j, c in enumerate(NR_COND):
        v = np.array([get(cfg, c)[0] for cfg in configs], dtype=float)
        xs = x + (j - 1) * w
        if c == "real":
            lo = np.array([r[1] for r in reals])
            hi = np.array([r[2] for r in reals])
            ax.bar(xs, v - base, w, bottom=base, color=STEP_COLORS[:len(configs)],
                   edgecolor="white", linewidth=0.6, label=EN_COND[c],
                   yerr=np.vstack([v - lo, hi - v]) if is_auc else None, capsize=2,
                   error_kw={"lw": 0.6})
            hi_all = hi if is_auc else v
        else:
            ax.bar(xs, v - base, w, bottom=base, color=NR_COND[c][1], edgecolor="white",
                   linewidth=0.6, label=EN_COND[c])
            hi_all = np.maximum(hi_all, v) if len(hi_all) else v

    span = (max(np.nanmax(hi_all), base) - min(np.nanmin([r[0] for r in reals]), base)) or 1.0
    for xi, r in zip(x - w, reals):
        v, _, hv, p = r
        txt = fmt.format(v) if np.isfinite(v) else "n/a"
        ax.text(xi, max(hv, base) + span * 0.04, txt + ("*" if (is_auc and p < 0.05) else ""),
                ha="center", va="bottom", fontsize=6.5, color=INK)

    if ref is not None:
        ax.axhline(ref, color=INK, ls="--", lw=0.6)
        if not is_auc:
            ax.text(len(configs) - 0.45, ref, "chance", ha="right", va="bottom", fontsize=6,
                    color=INK2)
    if is_auc:
        ax.set_ylim(min(0.25, np.nanmin([r[1] for r in reals]) - 0.04), 1.02)
    elif ylim is not None:
        ax.set_ylim(*ylim)
    else:
        ax.set_ylim(0, max(np.nanmax(hi_all), ref or 0) * 1.25)
    ax.set_xticks(x, [_wrap(EN_CONFIG.get(c, c)) for c in configs], fontsize=6.5)
    ax.set_xlim(-0.55, len(configs) - 0.45)
    ax.set_ylabel(ylab, labelpad=2)
    ax.set_title(ttl, loc="left", pad=3)
    ax.text(-0.26, 1.12, letter, transform=ax.transAxes, fontsize=9, fontweight="bold",
            va="top", ha="left", color=INK)
    ax.grid(axis="y", color="#e6e6e6", lw=0.5)
    ax.set_axisbelow(True)


def _paper_legend(fig, extra=None):
    """
    Shared bottom legend of the journal-format figures.
    ---
    Input:
    - fig (type:matplotlib.figure.Figure): Figure
    - extra (type:tuple or None): (handle, label) appended to the legend
    ---
    Output:
    - None
    """
    from matplotlib.patches import Patch
    h = [Patch(facecolor=STEP_COLORS[1], edgecolor="white"),
         Patch(facecolor=NR_COND["random"][1], edgecolor="white"),
         Patch(facecolor=NR_COND["degree_matched"][1], edgecolor="white")]
    lab = ["real signature (colour = configuration)", EN_COND["random"], EN_COND["degree_matched"]]
    if extra is not None:
        h.append(extra[0])
        lab.append(extra[1])
    fig.legend(h, lab, loc="lower center", ncol=len(h), frameon=False,
               bbox_to_anchor=(0.5, -0.005), columnspacing=1.6, handlelength=1.6)


def _save_paper(fig, path):
    """
    Save a journal-format figure as PNG (400 dpi) and PDF (vector).
    ---
    Input:
    - fig (type:matplotlib.figure.Figure): Figure
    - path (type:pathlib.Path or str): PNG path ('.pdf' saved next to it)
    ---
    Output:
    - None
    """
    from pathlib import Path
    path = Path(path)
    fig.savefig(path, dpi=400)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    print(f"  {path}")
    print(f"  {path.with_suffix('.pdf')}")


def _auc_getter(au: pd.DataFrame, target: str):
    """
    Reader of the AUROC table for one target: (auroc, ci_low, ci_high, permutation p).
    ---
    Input:
    - au (type:pandas.DataFrame): Specificity rows with a finite 'auroc'
    - target (type:str): Target name
    ---
    Output:
    - get(type:callable): get(config, condition) -> tuple of 4 floats
    """
    d = au[au.target == target]

    def get(cfg, cond):
        r = d[(d.config == cfg) & (d.condition == cond)]
        return (float(r["auroc"].iloc[0]), float(r["ci_low"].iloc[0]), float(r["ci_high"].iloc[0]),
                float(r["perm_p"].iloc[0]) if r["perm_p"].notna().any() else 1.0) \
            if len(r) else (np.nan,) * 4
    return get


def _value_getter(summary: pd.DataFrame, col: str, scale: float = 1.0):
    """
    Reader of one column of a summary table, in the shape expected by _paper_panel.
    ---
    Input:
    - summary (type:pandas.DataFrame): Table with 'config' and 'condition' columns
    - col (type:str): Column to read
    - scale (type:float): Multiplier (100 to turn a fraction into a percentage)
    ---
    Output:
    - get(type:callable): get(config, condition) -> (value, value, value, 1.0)
    """
    def get(cfg, cond):
        r = summary[(summary.config == cfg) & (summary.condition == cond)]
        v = float(r[col].iloc[0]) * scale if len(r) else np.nan
        return v, v, v, 1.0
    return get


@_style(**PAPER_RC)
def fig_final(summary: pd.DataFrame, spec: pd.DataFrame, configs: list, n_drugs: int, n_diseases: int,
              n_classes: int, n_splits: int, path, ceiling: float = np.nan,
              ceiling_node: str = "breast cancer"):
    """
    Final held-out evaluation, journal format (English, two-column width): six panels, grouped bars
    real / random genes / degree-matched genes, one group per configuration. Saved as PNG and PDF.
    ---
    Input:
    - summary (type:pandas.DataFrame): Output of analysis.holdout_metrics (summary)
    - spec (type:pandas.DataFrame): Output of analysis.holdout_metrics (spec)
    - configs (type:list): Configuration names, in order (French keys of EN_CONFIG)
    - n_drugs (type:int): Number of ranked drugs (chance rank = n / 2)
    - n_diseases (type:int): Number of diseases (unused, kept for the call in main.py)
    - n_classes (type:int): Number of subtypes (chance accuracy = 1 / n)
    - n_splits (type:int): Number of folds (unused, the caption carries it)
    - path (type:pathlib.Path or str): Output PNG file ('.pdf' saved next to it)
    - ceiling (type:float): Median drug rank with the real disease node (NaN = no line)
    - ceiling_node (type:str): Name of that node
    ---
    Output:
    - None
    """
    au = spec[spec["auroc"].notna()]
    drug_t = [t for t in dict.fromkeys(au[au.objective == "2. médicament"]["target"])][:2]
    panels = [("pam50_diseases", 1, False, "balanced accuracy", 1 / n_classes,
               "PAM50 subtype from diseases", "{:.2f}"),
              ("pam50_drugs", 1, False, "balanced accuracy", 1 / n_classes,
               "PAM50 subtype from drugs", "{:.2f}"),
              ("hit@10", 100, False, "patients (%)", None, "Breast disease in top 10", "{:.1f}"),
              ("median_rank", 1, False, f"median rank (of {n_drugs})", n_drugs / 2,
               "Breast cancer drug rank", "{:.0f}")]
    panels += [(t, 1, True, "AUROC", 0.5, f"Specificity: {EN_TARGET.get(t, t)}", "{:.2f}")
               for t in drug_t]

    fig, axes = plt.subplots(2, 3, figsize=(7.09, 4.3))
    axes = axes.ravel()
    for k, (ax, (col, scale, is_auc, ylab, ref, ttl, fmt)) in enumerate(zip(axes, panels)):
        get = _auc_getter(au, col) if is_auc else _value_getter(summary, col, scale)
        _paper_panel(ax, configs, get, is_auc, fmt, ref, ylab, ttl, "ABCDEF"[k],
                     ylim=(0, 1) if col.startswith("pam50") else None)
        if col == "median_rank" and np.isfinite(ceiling):
            ax.axhline(ceiling, color="#f47230", ls=":", lw=1.0)
    for ax in axes[len(panels):]:
        ax.axis("off")

    from matplotlib.lines import Line2D
    extra = (Line2D([], [], color="#f47230", ls=":", lw=1.2),
             f"true '{ceiling_node}' node (D)") if np.isfinite(ceiling) else None
    _paper_legend(fig, extra)
    fig.tight_layout(rect=(0, 0.055, 1, 1), h_pad=1.8, w_pad=1.4)
    _save_paper(fig, path)


#############################
#------------ 12. Healthy tissue reference (main.py healthy) --------------------#
#############################
@_style(**PAPER_RC)
def fig_healthy(summary: pd.DataFrame, spec: pd.DataFrame, configs: list, n_drugs: int,
                n_diseases: int, path, gene_set: str = "literature"):
    """
    Cohort reference vs healthy tissue reference on the uncorrected model, journal format
    (English, two-column width): six panels, grouped bars real / random genes / degree-matched
    genes. Saved as PNG and PDF.
    ---
    Input:
    - summary (type:pandas.DataFrame): Rows of analysis.normal_ref_metrics with a 'config' column
    - spec (type:pandas.DataFrame): Specificity rows with a 'config' column
    - configs (type:list): Configuration names, in order (French keys of EN_CONFIG)
    - n_drugs (type:int): Number of ranked drugs (chance rank = n / 2)
    - n_diseases (type:int): Number of diseases (chance rank = n / 2)
    - path (type:pathlib.Path or str): Output PNG file ('.pdf' saved next to it)
    - gene_set (type:str): Gene list of panel A ('literature' or 'graph')
    ---
    Output:
    - None
    """
    au = spec[spec["auroc"].notna()]
    drug_t = [t for t in dict.fromkeys(au[au.objective == "2. médicament"]["target"])][:2]
    pct = f"pct_{gene_set}"
    if pct not in summary.columns:
        pct = next((c for c in summary.columns if c.startswith("pct_")), None)
    titles = {"pct_literature": "Known breast cancer genes",
              "pct_graph": "Graph breast genes"}
    panels = []
    if pct is not None:
        panels.append((pct, 1, False, "signature genes (%)", None,
                       titles.get(pct, "Target genes"), "{:.1f}"))
    panels += [("hit@10", 100, False, "patients (%)", None, "Breast disease in top 10", "{:.1f}"),
               ("breast_rank_median", 1, False, f"median rank (of {n_diseases})", n_diseases / 2,
                "Breast disease rank", "{:.0f}"),
               ("median_rank", 1, False, f"median rank (of {n_drugs})", n_drugs / 2,
                "Breast cancer drug rank", "{:.0f}")]
    panels += [(t, 1, True, "AUROC", 0.5, f"Specificity: {EN_TARGET.get(t, t)}", "{:.2f}")
               for t in drug_t]
    panels = panels[:6]

    fig, axes = plt.subplots(2, 3, figsize=(7.09, 4.3))
    axes = axes.ravel()
    for k, (ax, (col, scale, is_auc, ylab, ref, ttl, fmt)) in enumerate(zip(axes, panels)):
        get = _auc_getter(au, col) if is_auc else _value_getter(summary, col, scale)
        _paper_panel(ax, configs, get, is_auc, fmt, ref, ylab, ttl, "ABCDEF"[k])
    for ax in axes[len(panels):]:
        ax.axis("off")

    _paper_legend(fig)
    fig.tight_layout(rect=(0, 0.055, 1, 1), h_pad=1.8, w_pad=1.4)
    _save_paper(fig, path)


#############################
#------------ 13. Information flow along the pipeline (main.py flow) --------------------#
#############################
@_style(**PAPER_RC)
def fig_flow(stages: pd.DataFrame, configs: list, stage_keys: list, stage_labels: list,
             n_classes: int, path, skipped: str = "pseudo"):
    """
    What survives of the patient along the pipeline, journal format (English, two-column width):
    one column per configuration, PAM50 balanced accuracy on the top row and between-patient
    similarity on the bottom row. A stage absent from a configuration leaves a gap, shaded and
    labelled. Saved as PNG and PDF.
    ---
    Input:
    - stages (type:pandas.DataFrame): Output of analysis.flow_metrics
    - configs (type:list): Configuration names, in order (French keys of EN_CONFIG)
    - stage_keys (type:list): Stage keys, in pipeline order
    - stage_labels (type:list): Label of every stage (same order)
    - n_classes (type:int): Number of subtypes (chance accuracy = 1 / n)
    - path (type:pathlib.Path or str): Output PNG file ('.pdf' saved next to it)
    - skipped (type:str): Stage key that some configurations do not use
    ---
    Output:
    - None
    """
    rowspec = [("balanced_accuracy", "PAM50 balanced accuracy", 1 / n_classes),
               ("similarity", "between-patient similarity", None)]
    x = np.arange(len(stage_keys))
    fig, axes = plt.subplots(2, len(configs), figsize=(7.09, 4.3), sharex=True)
    axes = np.atleast_2d(axes)
    for r, (col, ylab, ref) in enumerate(rowspec):
        for j, cfg in enumerate(configs):
            ax = axes[r, j]
            d = stages[stages.config == cfg]
            used = set(d["stage"])
            if skipped not in used:               # the vote has no pseudo-disease stage
                k = stage_keys.index(skipped)
                ax.axvspan(k - 0.42, k + 0.42, color="#f2f2f2", lw=0, zorder=0)
                ax.text(k, 1.09, "not used", ha="center", va="top", fontsize=5.5, color=INK2)
            for cond in list(NR_COND)[::-1]:      # controls first, real on top
                s = d[d.condition == cond].set_index("stage")[col]
                y = np.array([s.get(k, np.nan) for k in stage_keys], dtype=float)
                real = cond == "real"
                ax.plot(x[~np.isnan(y)], y[~np.isnan(y)], "-o",
                        color=STEP_COLORS[j % len(STEP_COLORS)] if real else NR_COND[cond][1],
                        lw=1.1 if real else 0.8, ms=2.6 if real else 2.0, zorder=3 if real else 2,
                        label=EN_COND[cond])
                if real:
                    for xi, v in zip(x, y):
                        if np.isfinite(v):
                            ax.text(xi, v + 0.045, f"{v:.2f}", ha="center", va="bottom",
                                    fontsize=5.8, color=INK)
            if ref is not None:
                ax.axhline(ref, color=INK, ls="--", lw=0.6)
                ax.text(len(x) - 0.5, ref, "chance", ha="right", va="bottom", fontsize=6,
                        color=INK2)
            ax.set_ylim(0, 1.12)
            ax.set_xlim(-0.5, len(x) - 0.5)
            ax.grid(axis="y", color="#e6e6e6", lw=0.5)
            ax.set_axisbelow(True)
            if r == 0:
                ax.set_title(_wrap(EN_CONFIG.get(cfg, cfg)), loc="left", pad=3)
            if j == 0:
                ax.set_ylabel(ylab, labelpad=2)
            else:
                ax.tick_params(labelleft=False)
            ax.text(-0.17, 1.14, "ABCDEF"[r * len(configs) + j], transform=ax.transAxes,
                    fontsize=9, fontweight="bold", va="top", ha="left", color=INK)
    for ax in axes[-1]:
        ax.set_xticks(x, stage_labels, fontsize=5.8, rotation=35, ha="right",
                      rotation_mode="anchor")

    _paper_legend(fig)
    fig.tight_layout(rect=(0, 0.055, 1, 1), h_pad=1.2, w_pad=1.0)
    _save_paper(fig, path)
