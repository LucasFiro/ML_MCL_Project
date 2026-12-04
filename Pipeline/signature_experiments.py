"""
Experiments of the signature study (Exploration/signature_study.ipynb), cross-validated on the PAM50 subtypes.

Every compute_* function takes a Study (data + settings) and a save(rows) callback (see
signature_denoising.cached): results are written after every fold, so a long run can be reloaded.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from analysis import disease_features, make_null_seeds
from model import personalized_pagerank
from signature_denoising import (atypical_directions, denoise, fit_score, influence_score, overlap_denoise,
                                 overlap_weights, pca_basis, random_signature, signature, signed_features,
                                 top_k_signed, zscore_from)

# the joblib workers are new processes: they must find the Pipeline modules to unpickle the tasks
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in os.environ.get("PYTHONPATH", "").split(os.pathsep):
    os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (_HERE, os.environ.get("PYTHONPATH", "")) if p)


@dataclass
class Study:
    """Data and settings shared by every experiment."""
    X: np.ndarray                   # expression (patients x genes)
    labels: np.ndarray              # PAM50 subtypes
    col_nodes: np.ndarray           # global graph index of every gene column
    graph: object                   # model.PPRGraph
    folds: list                     # list of (train, test) index arrays
    seed: int = 0
    n_jobs: int = 4
    r_max: int = 93                 # directions of the overlap profile (all those out of the bulk)
    pca_ranks: tuple = (3, 10, 93)
    k_pr: int = 100                 # genes sent to PageRank
    min_expr_q: float = 0.25        # abs_minexpr: genes below this quantile of mean expression excluded
    gdeg: np.ndarray = field(init=False)

    def __post_init__(self):
        self.labels = np.asarray(self.labels)
        self.gdeg = self.graph.degree[self.graph.local_of[self.col_nodes]]   # degree of every gene column

    @property
    def n(self):
        return self.X.shape[0]

    @property
    def p(self):
        return self.X.shape[1]

    def ppr(self, seeds, weights=None, degree_power=1.0):
        """model.personalized_pagerank with the default settings of the pipeline (degree_power 0 = raw)."""
        return personalized_pagerank(self.graph, seeds, seed_weights=weights,
                                     degree_correct=degree_power > 0, degree_power=degree_power)

    def seeds(self, idx):
        """Column indices (patients x k) -> one array of global gene indices per patient."""
        return [self.col_nodes[i] for i in idx]


def fold_setup(st: Study, tr: np.ndarray):
    """z-scores with the training statistics, PCA on the training patients, abs_minexpr mask."""
    Z, mean = zscore_from(st.X[tr], st.X)
    V, eig = pca_basis(Z[tr], max(st.r_max, max(st.pca_ranks)))
    keep = mean >= np.quantile(mean, st.min_expr_q)
    return Z, V, eig, keep


def overlap_profile(st: Study, Z: np.ndarray, V: np.ndarray, eig: np.ndarray, n_train: int, r: int | None = None):
    """Profile 4 (PCA weighted by the overlap) with the first r directions (default: all r_max)."""
    w = overlap_weights(eig[:st.r_max], st.p / n_train)
    return overlap_denoise(Z, V, w, st.r_max if r is None else r), w


def _task_signature(info, Z_src, k, variant, keep, y, tr, te):
    ba, C = fit_score(signature(Z_src, k, variant, keep), y, tr, te)
    return {**info, "variant": variant, "k": k, "balanced_accuracy": ba, "C": C}


def _task_features(info, F, y, tr, te):
    ba, C = fit_score(F, y, tr, te)
    return {**info, "balanced_accuracy": ba, "C": C}


def _run_folds(st: Study, save, make_jobs):
    """make_jobs(fold, tr, te) -> list of delayed tasks; runs them fold by fold and saves after every fold."""
    rows = []
    for fold, (tr, te) in enumerate(st.folds):
        t0 = time.time()
        jobs = make_jobs(fold, tr, te)
        t1 = time.time()
        for o in Parallel(n_jobs=st.n_jobs)(jobs):
            rows.append({**o, "fold": fold})
        save(rows)
        print(f"fold {fold + 1}/{len(st.folds)}: features {(t1 - t0) / 60:.1f} min, "
              f"classifiers {(time.time() - t1) / 60:.1f} min")
    return rows


#############################
#------------ Profiles 1, 2, 3, 4 (sections 1, 2, appendix) --------------------#
#############################
def compute_pca(st: Study, save, ks, variants):
    """Profiles 1 (z-scores) and 2 (PCA, equal weights) for every variant and k, + raw expression, PCA scores, random."""
    def jobs(fold, tr, te):
        Z, V, _, keep = fold_setup(st, tr)
        y = st.labels
        J = [delayed(_task_features)({"family": "raw_expression", "variant": "", "pca_rank": np.nan, "k": st.p},
                                     st.X, y, tr, te)]
        J += [delayed(_task_features)({"family": "pca_scores", "variant": "", "pca_rank": r, "k": r},
                                      Z @ V[:r].T, y, tr, te) for r in st.pca_ranks]
        J += [delayed(_task_features)({"family": "random", "variant": "", "pca_rank": np.nan, "k": k},
                                      random_signature(st.n, st.p, k, np.random.default_rng(k)), y, tr, te) for k in ks]
        for r in [None] + list(st.pca_ranks):
            src = Z if r is None else denoise(Z, V, r)
            J += [delayed(_task_signature)({"family": "signature", "pca_rank": np.nan if r is None else r},
                                           src, k, v, keep, y, tr, te) for v in variants for k in ks]
        return J
    return _run_folds(st, save, jobs)


def compute_directions(st: Study, save, r_m: dict, variants, ks=(50, 100, 200)):
    """Profile 3 (own atypical directions): r_m = {r: [m, ...]}."""
    def jobs(fold, tr, te):
        Z, V, _, keep = fold_setup(st, tr)
        sigma = (Z[tr] @ V[:max(r_m)].T).std(0)
        J = []
        for r, ms in r_m.items():
            for m in ms:
                src = atypical_directions(Z, V, sigma, r, m)
                J += [delayed(_task_signature)({"pca_rank": r, "m": m}, src, k, v, keep, st.labels, tr, te)
                      for v in variants for k in ks]
        return J
    return _run_folds(st, save, jobs)


def compute_overlap(st: Study, save, combos):
    """Profile 4 (overlap weights, r_max directions) for every (variant, k) of combos."""
    def jobs(fold, tr, te):
        Z, V, eig, keep = fold_setup(st, tr)
        src, w = overlap_profile(st, Z, V, eig, len(tr))
        src = src.astype(np.float32)
        return [delayed(_task_signature)({"n_dir_kept": int((w > 0).sum())}, src, k, v, keep, st.labels, tr, te)
                for v, k in combos]
    return _run_folds(st, save, jobs)


#############################
#------------ PageRank (sections 3, 4) --------------------#
#############################
def compute_pagerank(st: Study, save):
    """Current signature and new signature (3 ways to handle the sign) through PageRank, + null controls."""
    def jobs(fold, tr, te):
        Z, V, eig, _ = fold_setup(st, tr)
        Zt, _ = overlap_profile(st, Z, V, eig, len(tr))
        idx_old, _ = top_k_signed(Z, st.k_pr)                      # current: top-100 |z|, uniform weights
        idx, val = top_k_signed(Zt, st.k_pr)                       # new: top-100 |z~|, values z~
        seeds = st.seeds(idx)
        up = [(st.col_nodes[i[v > 0]], v[v > 0]) for i, v in zip(idx, val)]
        dn = [(st.col_nodes[i[v < 0]], -v[v < 0]) for i, v in zip(idx, val)]
        feats = {
            "current + graph": disease_features(st.ppr(st.seeds(idx_old))),
            "new + graph (0) |z~| weights": disease_features(st.ppr(seeds, list(np.abs(val)))),
            "new + graph (1) signed": signed_features(st.ppr(seeds, list(val)), tr),
            "new + graph (2) up / down": np.hstack([
                disease_features(st.ppr([g for g, _ in up], [x for _, x in up])),
                disease_features(st.ppr([g for g, _ in dn], [x for _, x in dn]))]),
        }
        for kind in ("random", "degree_matched"):
            null = make_null_seeds(kind, seeds, st.col_nodes, st.gdeg, seed=st.seed + fold)
            feats[f"{kind} genes + graph"] = disease_features(st.ppr(null))
        return [delayed(_task_features)({"condition": c}, F, st.labels, tr, te) for c, F in feats.items()]
    return _run_folds(st, save, jobs)


def compute_r(st: Study, save, rs):
    """Selected model (overlap profile, abs_w, k_pr genes) with the first r directions, before / after signed PageRank."""
    def jobs(fold, tr, te):
        Z, V, eig, _ = fold_setup(st, tr)
        feats = {}
        for r in rs:
            Zt, _ = overlap_profile(st, Z, V, eig, len(tr), r)
            idx, val = top_k_signed(Zt, st.k_pr)
            feats[(r, "signature")] = signature(Zt.astype(np.float32), st.k_pr, "abs_w")
            feats[(r, "signature + signed graph")] = signed_features(st.ppr(st.seeds(idx), list(val)), tr)
        return [delayed(_task_features)({"pca_rank": r, "step": s}, F, st.labels, tr, te) for (r, s), F in feats.items()]
    return _run_folds(st, save, jobs)


#############################
#------------ Whole cohort (sections 5, 6): no classifier --------------------#
#############################
def cohort_signatures(st: Study, rs=(93, 10)) -> dict:
    """Signatures of the whole cohort: name -> (column indices, weights or None = uniform)."""
    Z, _ = zscore_from(st.X, st.X)
    V, eig = pca_basis(Z, st.r_max)
    sigs = {"current (top-100 |z|, uniform)": (top_k_signed(Z, st.k_pr)[0], None)}
    for r in rs:
        Zt, _ = overlap_profile(st, Z, V, eig, st.n, r)
        idx, val = top_k_signed(Zt, st.k_pr)
        sigs[f"new (0) |z~| weights, r = {r}"] = (idx, np.abs(val))
        sigs[f"new (1) signed, r = {r}"] = (idx, val)
    return sigs


def subgoal1_raw_scores(st: Study) -> dict:
    """Raw PageRank scores (no degree correction) of every condition of section 5, whole cohort."""
    sigs = cohort_signatures(st)
    out = {}
    idx, _ = sigs["current (top-100 |z|, uniform)"]
    out["current + graph"] = st.ppr(st.seeds(idx), degree_power=0)
    idx, w = sigs["new (0) |z~| weights, r = 93"]
    out["new (0) |z~| weights, r = 93"] = st.ppr(st.seeds(idx), list(w), degree_power=0)
    idx, val = sigs["new (1) signed, r = 93"]
    out["new up only, r = 93"] = st.ppr([st.col_nodes[i[v > 0]] for i, v in zip(idx, val)],
                                        [v[v > 0] for v in val], degree_power=0)
    for r in (93, 10):
        i_r, v_r = sigs[f"new (1) signed, r = {r}"]
        out[f"new (1) signed, r = {r}"] = st.ppr(st.seeds(i_r), list(v_r), degree_power=0)
    shared = st.col_nodes[np.argsort(-st.X.mean(0))[:st.k_pr]]
    out["shared genes (top-100 mean expression)"] = st.ppr([shared] * st.n, degree_power=0)
    seeds93 = st.seeds(idx)
    for kind in ("random", "degree_matched"):
        out[f"{kind} genes"] = st.ppr(make_null_seeds(kind, seeds93, st.col_nodes, st.gdeg, seed=st.seed),
                                      degree_power=0)
    return out


def null_influence_auc(st: Study, h_gene, in_graph, y, ref_seeds, n_null=500) -> dict:
    """AUC of the score of one disease (see signature_denoising.disease_influence) for n_null null signatures."""
    pos_of = {g: i for i, g in enumerate(st.col_nodes)}
    out = {}
    for kind in ("random", "degree_matched"):
        vals = []
        for d in range(n_null):
            seeds = make_null_seeds(kind, ref_seeds, st.col_nodes, st.gdeg, seed=st.seed + 1 + d)
            idx = np.array([[pos_of[g] for g in sd] for sd in seeds])
            vals.append(roc_auc_score(y, influence_score(h_gene, in_graph, idx)))
        out[kind] = np.array(vals)
    return out
