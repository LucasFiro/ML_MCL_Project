"""
All the figures. Every function receives tables already computed and writes a PNG.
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
COND = {"real": ("real", "C0"), "random": ("random genes", "0.75"),
        "degree_matched": ("degree-matched genes", "0.45")}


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




##########################################################
#------------ 1. Patient specificity --------------------#
##########################################################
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
    panels = [("1. disease", "Sub-goal 1: subtype disease"),
              ("2. drug", "Sub-goal 2: subtype drugs")]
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
                   capsize=3, label=f"real ({cfg})")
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
        ax.set_ylabel("AUROC (0.5 = not specific)")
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
        ax.set_ylabel("% of patients")
        ax.set_title("'breast' disease in the top 10\n(blue = real; grey = chance / degree-matched)",
                     fontsize=9)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Is the prediction specific to the patient?  (*: permutation p < 0.05; bars: 95% CI)",
                 fontweight="bold")
    fig.legend(h0, l0, loc="lower center", ncol=min(len(l0), 4), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06 + 0.035 * ((len(l0) - 1) // 4), 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Figure : {path.resolve()}")


##################################################################################
#------------ 2. Ablations of the profile (main.py versions) --------------------#
##################################################################################
REAL_BLUE = "#257de0"
NR_COND = {"real": ("real", REAL_BLUE), "random": ("random genes", "#c8c8c8"),
           "degree_matched": ("degree-matched genes", "#8c8c8c")}
INK, INK2 = "#191919", "#666666"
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
    titles = {"literature": "known breast genes\n    (PAM50 + drivers)",
              "graph": f"genes linked to a disease\n    '{target}' in the graph"}
    for ax, s in zip(axes[0, :2], (sets + [None])[:2]):
        if s is None:
            ax.axis("off")
            continue
        _cond_bars(ax, summary, configs, f"pct_{s}", label_real="{:.1f}")
        ax.set_ylabel("% of the signature genes")
        ax.set_title(f"{'AB'[sets.index(s)]}. Signature: share of {titles.get(s, s)}")
    ax = axes[0, 2]
    _cond_bars(ax, summary, configs, "hit@10", 100)
    ax.set_ylabel("% of patients")
    ax.set_ylim(0, 105)
    ax.set_title(f"C. Sub-goal 1: a disease\n    '{target}' in the top 10")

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
    ax.set_ylabel(f"rank (of {n_diseases}, log scale)")
    ax.set_title(f"D. Rank of the first disease '{target}' per patient\n    (real signatures; higher = better)")
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)

    ax = axes[1, 1]
    _cond_bars(ax, summary, configs, "median_rank")
    ax.axhline(n_drugs / 2, color=INK, ls="--", lw=0.8)
    ax.text(len(configs) - 0.5, n_drugs / 2, "chance", va="bottom", ha="right", fontsize=7.5, color=INK2)
    ax.set_ylabel(f"median rank (of {n_drugs} ; plus bas = mieux)")
    ax.set_title(f"E. Sub-goal 2: rank of the drugs '{target}'")

    ax = axes[1, 2]
    au = spec[spec["auroc"].notna()].groupby(["config", "condition"])["auroc"].mean().reset_index()
    au = au.rename(columns={"auroc": "mean_auroc"})
    _cond_bars(ax, au, configs, "mean_auroc", label_real="{:.2f}")
    ax.axhline(0.5, color=INK, ls="--", lw=0.8)
    ax.set_ylim(0.3, 1.08)
    ax.set_ylabel("mean AUROC (0.5 = not specific)")
    ax.set_title("F. Specificity: right disease / right drug\n    in the right subtype (mean over targets)")
    h, lab = axes[0, 2].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("Healthy tissue as reference: does the real signature beat random genes?",
                 fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  {path}")


#########################################################################
#------------ 3. Which PageRank? (main.py pagerank) --------------------#
#########################################################################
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
    labels = [f"{c}  [{s:+.2f}]" + ("  ★" if i == 0 else "") + ("  (current)" if c == current else "")
              for i, (c, s) in enumerate(zip(choice["config"], choice["score"]))]
    au = spec[spec["auroc"].notna()].groupby(["config", "condition"])["auroc"].mean().rename("auroc_mean")
    res = res.join(au, on=["config", "condition"])
    panels = [("hit@10", 100, "% of patients", "A. 'breast' disease\n    in the top 10", False),
              ("auroc_mean", 1, "mean AUROC (0.5 = not specific)", "B. Specificity: disease of the\n    subtype (mean over targets)", False),
              ("breast_rank_median", 1, f"median rank (of {n_diseases}, log)", "C. Rank of the first disease\n    'breast' (left = better)", True),
              ("top10_genes_median", 1, "median number of genes (log)", "D. Size of the top 10\n    diseases", True)]
    if "vote_median_rank" in res:
        panels.append(("vote_median_rank", 1, f"median rank (of {n_drugs})",
                       "E. Breast drugs, vote\n    (information only, not used to choose)", False))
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
    fig.suptitle("Which PageRank? [score] = (real hit@10 - best control) + (real AUROC - best control); "
                 "blue = best, orange = current", fontweight="bold", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  {path}")


###########################################################################
#------------ 4. Shared colours of the report figures --------------------#
###########################################################################
# The baseline must NOT read as a null control: the controls are the greys of NR_COND,
# so the first configuration gets a hue of its own (purple), not a grey.
STEP_COLORS = ["#7b5ea7", "#257de0", "#00a07a"]




##########################################################################
#------------ 5. Held-out evaluation (main.py final) --------------------#
##########################################################################
EN_CONFIG = {"original": "baseline", "+ corrected PageRank": "+ corrected PageRank",
             "+ disease vote": "+ disease vote",
             "cohort (original)": "cohort reference", "normal |z|": "healthy tissue reference",
             "normal ↑": "healthy tissue, up genes",
             "cohort + corrections": "cohort ref. + corrections",
             "normal ↑ + corrections": "healthy tissue, up genes + corrections"}
EN_TARGET = {"Her2 → anti-HER2": "HER2 → anti-HER2", "Luminal → endocrine": "Luminal → endocrine"}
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


def _paper_legend(fig, extra=None, ncol=None, short=False):
    """
    Shared bottom legend of the journal-format figures. Matplotlib never wraps a legend, so on a
    one-column figure the entries must be stacked instead: ncol = 1 then, and shorter labels.
    ---
    Input:
    - fig (type:matplotlib.figure.Figure): Figure
    - extra (type:tuple or None): (handle, label) appended to the legend
    - ncol (type:int or None): Columns of the legend (None = one per entry, side by side)
    - short (type:bool): Shorten the first label, the full one being too wide for one column
    ---
    Output:
    - None
    """
    from matplotlib.patches import Patch
    h = [Patch(facecolor=STEP_COLORS[1], edgecolor="white"),
         Patch(facecolor=NR_COND["random"][1], edgecolor="white"),
         Patch(facecolor=NR_COND["degree_matched"][1], edgecolor="white")]
    # The parenthesis has to stay even when short: the swatch can only carry ONE of the three
    # configuration colours, so without it a reader reads "blue = real" and the others as controls
    lab = ["real (colour = configuration)" if short else "real signature (colour = configuration)",
           EN_COND["random"], EN_COND["degree_matched"]]
    if extra is not None:
        h.append(extra[0])
        lab.append(extra[1])
    fig.legend(h, lab, loc="lower center", ncol=ncol or len(h), frameon=False,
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
    au, panels = _final_panels(spec, n_drugs, n_classes)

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


def _final_panels(spec: pd.DataFrame, n_drugs: int, n_classes: int):
    """
    The six panels of the final evaluation, in the order A to F. Shared by the full figure and by
    its compact version, so that a panel keeps the same letter in both.
    ---
    Input:
    - spec (type:pandas.DataFrame): Output of analysis.holdout_metrics (spec)
    - n_drugs (type:int): Number of ranked drugs (chance rank = n / 2)
    - n_classes (type:int): Number of subtypes (chance accuracy = 1 / n)
    ---
    Output:
    - (type:tuple): The rows of spec that carry an AUROC, and the list of panel descriptions
    """
    au = spec[spec["auroc"].notna()]
    drug_t = [t for t in dict.fromkeys(au[au.objective == "2. drug"]["target"])][:2]
    panels = [("pam50_diseases", 1, False, "balanced accuracy", 1 / n_classes,
               "PAM50 subtype from diseases", "{:.2f}"),
              ("pam50_drugs", 1, False, "balanced accuracy", 1 / n_classes,
               "PAM50 subtype from drugs", "{:.2f}"),
              ("hit@10", 100, False, "patients (%)", None, "Breast disease in top 10", "{:.1f}"),
              ("median_rank", 1, False, f"median rank (of {n_drugs})", n_drugs / 2,
               "Breast cancer drug rank", "{:.0f}")]
    panels += [(t, 1, True, "AUROC", 0.5, f"Specificity: {EN_TARGET.get(t, t)}", "{:.2f}")
               for t in drug_t]
    return au, panels


@_style(**PAPER_RC)
def fig_final_compact(summary: pd.DataFrame, spec: pd.DataFrame, configs: list, n_drugs: int,
                      n_classes: int, path, keep=("C", "D", "E"), ceiling: float = np.nan,
                      ceiling_node: str = "breast cancer"):
    """
    The panels of fig_final that separate the three configurations, on a single row, for the body
    of the report; the full six-panel figure then goes to the appendix. A panel keeps the letter it
    has in fig_final, so the reader can match the two figures.
    ---
    Input:
    - summary (type:pandas.DataFrame): Output of analysis.holdout_metrics (summary)
    - spec (type:pandas.DataFrame): Output of analysis.holdout_metrics (spec)
    - configs (type:list): Configuration names, in order (French keys of EN_CONFIG)
    - n_drugs (type:int): Number of ranked drugs (chance rank = n / 2)
    - n_classes (type:int): Number of subtypes (chance accuracy = 1 / n)
    - path (type:pathlib.Path or str): Output PNG file ('.pdf' saved next to it)
    - keep (type:tuple): Letters of the panels to draw, as they are lettered in fig_final
    - ceiling (type:float): Median drug rank with the real disease node (NaN = no line)
    - ceiling_node (type:str): Name of that node
    ---
    Output:
    - None
    """
    au, panels = _final_panels(spec, n_drugs, n_classes)
    kept = [(l, p) for l, p in zip("ABCDEF", panels) if l in keep]

    # One column (3.4 in) for a single panel, the full two-column width (7.09 in) from three on.
    # A narrow figure stacks its legend, so it needs to be taller to keep the same plotting area.
    width = min(7.09, 2.1 * len(kept) + 1.3)
    narrow = width < 5
    fig, axes = plt.subplots(1, len(kept), figsize=(width, 3.0 if narrow else 2.5))
    # The letter is only there to tell the panels of one figure apart: a figure that holds a
    # single panel does not need it, and a lone 'E' reads as a missing A to D.
    solo = len(kept) == 1
    for ax, (letter, (col, scale, is_auc, ylab, ref, ttl, fmt)) in zip(np.atleast_1d(axes), kept):
        get = _auc_getter(au, col) if is_auc else _value_getter(summary, col, scale)
        _paper_panel(ax, configs, get, is_auc, fmt, ref, ylab, ttl, "" if solo else letter,
                     ylim=(0, 1) if col.startswith("pam50") else None)
        if col == "median_rank" and np.isfinite(ceiling):
            ax.axhline(ceiling, color="#f47230", ls=":", lw=1.0)

    from matplotlib.lines import Line2D
    # The ceiling line only exists on panel D: no entry for it when that panel is not drawn
    extra = (Line2D([], [], color="#f47230", ls=":", lw=1.2),
             f"true '{ceiling_node}' node (D)") if np.isfinite(ceiling) and "D" in keep else None
    _paper_legend(fig, extra, ncol=1 if narrow else None, short=narrow)
    fig.tight_layout(rect=(0, 0.19 if narrow else 0.095, 1, 1), w_pad=1.4)
    _save_paper(fig, path)


#######################################################################################
#------------ 6. Parameter sweeps of the appendix (main.py sweep) --------------------#
#######################################################################################
@_style(**PAPER_RC)
def fig_sweep(summary: pd.DataFrame, spec: pd.DataFrame, param: str, path, n_drugs: int,
              decision_target: str | None = None, ceiling: float = np.nan, log_x: bool = False):
    """
    Appendix study of ONE setting, journal format: the value of the setting on the x axis, three
    panels sharing it. A. median rank of the breast drugs (lower is better), B. specificity AUROC
    (the metric that DECIDES the retained value, marked in the title), C. between-patient
    similarity (1 = every patient gets the same list). One line per condition: real signature and
    the two null controls. Saved as PNG and PDF.
    ---
    Input:
    - summary (type:pandas.DataFrame): Output of analysis.sweep_metrics (summary), every value
    - spec (type:pandas.DataFrame): Output of analysis.sweep_metrics (spec), every value
    - param (type:str): Name of the swept setting (x label)
    - path (type:pathlib.Path or str): Output PNG file ('.pdf' saved next to it)
    - n_drugs (type:int): Number of ranked drugs (chance rank = n / 2)
    - decision_target (type:str or None): Specificity target drawn in panel B; None = the first one
    - ceiling (type:float): Median rank with the real disease node (NaN = no line)
    - log_x (type:bool): Log scale on the x axis (wide sweeps such as k or rrf_k)
    ---
    Output:
    - None
    """
    au = spec[spec["auroc"].notna() & (spec["objective"] == "2. drug")]
    if decision_target is None and len(au):
        decision_target = list(dict.fromkeys(au["target"]))[0]
    # A setting whose values are names (the aggregation of the vote) has no order: bars, not curves
    numeric = pd.api.types.is_numeric_dtype(summary["value"])
    order = list(dict.fromkeys(summary["value"]))
    panels = [("median_rank", "median rank (of %d)" % n_drugs, f"A. Breast drugs — rank",
               n_drugs / 2, "chance"),
              ("auroc", "AUROC", f"B. {decision_target} — DECIDES", 0.5, "chance"),
              ("list_similarity", "mean Jaccard", "C. Between-patient similarity", None, None)]
    fig, axes = plt.subplots(1, 3, figsize=(7.09, 2.5))
    for ax, (col, ylab, title, ref, reflab) in zip(axes, panels):
        src = au[au["target"] == decision_target] if col == "auroc" else summary
        conds = list(NR_COND)[::-1]                       # controls first, real drawn on top
        for i, cond in enumerate(conds):
            d = src[src.condition == cond]
            if not len(d):
                continue
            lab, colour = NR_COND[cond]
            z = 3 if cond == "real" else 2
            if numeric:
                d = d.sort_values("value")
                ax.plot(d["value"], d[col], "-o", ms=3.0, lw=1.3 if cond == "real" else 0.9,
                        color=colour, label=lab, zorder=z)
            else:                                         # one group of bars per value
                d = d.set_index("value").reindex(order)
                x = np.arange(len(order)) + (i - (len(conds) - 1) / 2) * 0.27
                ax.bar(x, d[col].to_numpy(), 0.25, color=colour, label=lab, zorder=z)
        if ref is not None:
            ax.axhline(ref, ls="--", lw=0.8, color=INK2, zorder=1)
            ax.annotate(reflab, (1.0, ref), xycoords=("axes fraction", "data"),
                        ha="right", va="bottom", fontsize=5.8, color=INK2)
        if col == "median_rank" and np.isfinite(ceiling):
            ax.axhline(ceiling, ls=":", lw=0.9, color="#e2711d", zorder=1)
            ax.annotate("ceiling", (0.0, ceiling), xycoords=("axes fraction", "data"),
                        ha="left", va="bottom", fontsize=5.8, color="#e2711d")
        if log_x and numeric:
            ax.set_xscale("log")
        if not numeric:
            ax.set_xticks(np.arange(len(order)))
            ax.set_xticklabels(order, fontsize=6)
        ax.set_title(title, loc="left")
        ax.set_xlabel(param)
        ax.set_ylabel(ylab)
    axes[0].legend(frameon=False, fontsize=6, loc="best")
    fig.tight_layout()
    _save_paper(fig, path)


#########################################################################################
#------------ 7. Information flow along the pipeline (main.py flow) --------------------#
#########################################################################################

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
            if skipped is not None and skipped not in used:   # the vote has no pseudo-disease stage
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


@_style(**PAPER_RC)
def fig_flow_compact(stages: pd.DataFrame, configs: list, stage_keys: list, stage_labels: list,
                     n_classes: int, path, skipped: str = "pseudo"):
    """
    Compact version of fig_flow: the three configurations overlaid in two panels, so that the
    stage where they diverge is read at a glance. Null controls are drawn as one grey band.
    Saved as PNG and PDF.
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
    panels = [("similarity", "mean Spearman", None, "Between-patient similarity (1 = identical)"),
              ("balanced_accuracy", "balanced accuracy", 1 / n_classes, "PAM50 subtype recovered")]
    x = np.arange(len(stage_keys))
    fig, axes = plt.subplots(1, 2, figsize=(7.09, 2.75))
    for ax, (col, ylab, ref, ttl), letter in zip(axes, panels, "AB"):
        ends = []
        for j, cfg in enumerate(configs):
            colour = STEP_COLORS[j % len(STEP_COLORS)]
            sub = stages[stages.config == cfg]
            c = sub[sub.condition == "degree_matched"].set_index("stage")[col]
            yc = np.array([c.get(k, np.nan) for k in stage_keys], dtype=float)
            okc = ~np.isnan(yc)
            ax.plot(x[okc], yc[okc], ls=":", color=colour, lw=0.8, alpha=0.6, zorder=2)
            d = sub[sub.condition == "real"].set_index("stage")[col]
            y = np.array([d.get(k, np.nan) for k in stage_keys], dtype=float)
            ok = ~np.isnan(y)
            ax.plot(x[ok], y[ok], "-o", color=colour, lw=1.3, ms=3.0, zorder=3 + j,
                    label=EN_CONFIG.get(cfg, cfg))
            last = np.flatnonzero(ok)[-1]
            ends.append((y[last], x[last], colour))
        order = np.argsort([e[0] for e in ends])     # spread the end labels vertically
        for rank, k in enumerate(order):
            v, xe, colour = ends[k]
            ax.annotate(f"{v:.2f}", (xe, v), textcoords="offset points",
                        xytext=(4, (rank - (len(ends) - 1) / 2) * 7.5 - 2), fontsize=6.2,
                        color=colour)
        if skipped in stage_keys and any(skipped not in set(stages[stages.config == c]["stage"])
                                         for c in configs):
            k = stage_keys.index(skipped)
            ax.axvspan(k - 0.3, k + 0.3, color="#f4f4f4", lw=0, zorder=0)
        if ref is not None:
            ax.axhline(ref, color=INK, ls="--", lw=0.6)
            ax.text(len(x) - 0.55, ref, "chance", ha="right", va="bottom", fontsize=6, color=INK2)
        ax.set_ylim(0, 1.08)
        ax.set_xlim(-0.35, len(x) - 0.35)
        ax.set_xticks(x, stage_labels, fontsize=5.8, rotation=35, ha="right", rotation_mode="anchor")
        ax.set_ylabel(ylab, labelpad=2)
        ax.set_title(ttl, loc="left", pad=3)
        ax.text(-0.19, 1.14, letter, transform=ax.transAxes, fontsize=9, fontweight="bold",
                va="top", ha="left", color=INK)
        ax.grid(axis="y", color="#ededed", lw=0.5)
        ax.set_axisbelow(True)

    from matplotlib.lines import Line2D
    h, lab = axes[0].get_legend_handles_labels()
    h.append(Line2D([], [], ls=":", color=INK2, lw=0.9))
    lab.append("degree-matched controls")
    fig.legend(h, lab, loc="lower center", ncol=len(h), frameon=False,
               bbox_to_anchor=(0.5, -0.01), columnspacing=1.6, handlelength=1.6)
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=1.4)
    _save_paper(fig, path)


##########################################################################
#------------ 8. Eigenvalue spectrum (main.py eigen) --------------------#
##########################################################################
@_style(**NR_RC)
def fig_eigen_spectrum(res: dict, path):
    """
    Spectrum of the gene covariance: the whole spectrum on a log scale next to the shuffled-gene
    null, and a zoom on the bulk against the Marchenko-Pastur density.
    ---
    Input:
    - res (type:dict): Output of analysis.eigen_spectrum
    - path (type:pathlib.Path or str): Output PNG file
    ---
    Output:
    - None
    """
    from analysis import mp_density
    lam, null_all = res["lam"], res["null_all"]
    thr, edge, gamma, n_perm = res["thr"], res["edge"], res["gamma"], res["n_perm"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))

    lo, hi = min(lam.min(), null_all.min()), lam.max()
    bins = np.logspace(np.log10(lo), np.log10(hi), 60)
    axes[0].hist(lam, bins=bins, color="#257de0", label="data")
    axes[0].hist(null_all, bins=bins, weights=np.full(len(null_all), 1 / n_perm),
                 color="0.5", alpha=0.6, label="shuffled genes")
    axes[0].set_xscale("log")
    axes[0].axvline(thr, color=INK, ls="--", lw=1, label=f"permutation threshold ({thr:.0f})")
    axes[0].set_xlabel("eigenvalue of S (log scale)")
    axes[0].set_ylabel("count")
    axes[0].set_title(f"Whole spectrum: k = {res['k_perm']} above the null")
    axes[0].legend(fontsize=8)

    xmax = edge * 1.5
    zoom, zoom_null = lam[lam < xmax], null_all[null_all < xmax]
    b = np.linspace(0, xmax, 60)
    axes[1].hist(zoom, bins=b, density=True, color="#257de0", alpha=0.8, label="data")
    axes[1].hist(zoom_null, bins=b, density=True, color="0.5", alpha=0.5, label="shuffled genes")
    grid = np.linspace(1e-3, xmax, 500)
    axes[1].plot(grid, mp_density(grid, gamma) * len(lam) / len(zoom), color="#f47230", lw=1.5,
                 label="Marchenko-Pastur (sigma2 = 1)")
    axes[1].axvline(thr, color=INK, ls="--", lw=1)
    axes[1].set_xlabel("eigenvalue of S")
    axes[1].set_ylabel("density")
    axes[1].set_title(f"Zoom on the bulk (gamma = p/n = {gamma:.1f})")
    axes[1].legend(fontsize=8)
    _finish(fig, path)
