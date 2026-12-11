"""
Building blocks of the signature study (Exploration/signature_study.ipynb).

A signature is built in two steps:
  A. a profile of the patient (one value per gene): z-scores, PCA denoising, atypical directions or
     PCA weighted by the theoretical overlap of every direction (random matrix theory, spiked model);
  B. the k most extreme genes of this profile (variants abs, abs_w, up, down, abs_minexpr).
Then: classifier helpers, signed PageRank features, degree correction and ranks of target diseases.
PageRank itself is model.personalized_pagerank (signed weights and degree_power supported).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from analysis import signature_classifier
from tools import column_ranks, top_k_indices, zscore

VARIANTS = ["abs", "abs_w", "up", "down", "abs_minexpr"]


#############################
#------------ A. Profiles --------------------#
#############################
def zscore_from(X_train: np.ndarray, X_all: np.ndarray):
    """
    Z-score every patient with the mean / std of the training patients.
    ---
    Input:
    - X_train (type:numpy.ndarray): Expression of the training patients (patients x genes)
    - X_all (type:numpy.ndarray): Expression of the patients to standardise
    ---
    Output:
    - Z(type:numpy.ndarray): Z-scores of X_all (float32)
    - mean(type:numpy.ndarray): Mean expression of every gene on the training patients
    """
    _, mean, std = zscore(X_train)
    Z, _, _ = zscore(X_all, mean, std)
    return Z.astype(np.float32), mean


def pca_basis(Z_train: np.ndarray, r_max: int):
    """
    Top eigenvectors of S = Z^T Z / n and all its eigenvalues, via the SVD of Z (no genes x genes matrix).
    ---
    Input:
    - Z_train (type:numpy.ndarray): Z-scores of the training patients
    - r_max (type:int): Number of eigenvectors to keep
    ---
    Output:
    - V(type:numpy.ndarray): Matrix (r_max x genes), one eigenvector per row
    - eig(type:numpy.ndarray): All eigenvalues, decreasing
    """
    _, s, Vt = np.linalg.svd(Z_train, full_matrices=False)
    return Vt[:r_max], s ** 2 / len(Z_train)


def denoise(Z: np.ndarray, V: np.ndarray, r: int) -> np.ndarray:
    """
    Profile 2: projection on the r strongest directions, equal weights (Z V_r V_r^T).
    ---
    Input:
    - Z (type:numpy.ndarray): Z-scores (patients x genes)
    - V (type:numpy.ndarray): Eigenvectors (rows)
    - r (type:int): Number of directions kept
    ---
    Output:
    - Z_tilde(type:numpy.ndarray): Denoised profiles (patients x genes)
    """
    Vr = V[:r]
    return (Z @ Vr.T) @ Vr


def atypical_directions(Z: np.ndarray, V: np.ndarray, sigma: np.ndarray, r: int, m: int) -> np.ndarray:
    """
    Profile 3: coordinates z-scored over the patients (u_ij = c_ij / sigma_j), every patient keeps her
    m largest |u_ij| and is rebuilt with them.
    ---
    Input:
    - Z (type:numpy.ndarray): Z-scores (patients x genes)
    - V (type:numpy.ndarray): Eigenvectors (rows)
    - sigma (type:numpy.ndarray): Standard deviation of every coordinate on the training patients
    - r (type:int): Number of directions available
    - m (type:int): Number of directions kept per patient
    ---
    Output:
    - Z_tilde(type:numpy.ndarray): Rebuilt profiles (patients x genes, float32)
    """
    U = (Z @ V[:r].T) / sigma[:r]
    if m < r:
        drop = np.argpartition(-np.abs(U), m, axis=1)[:, m:]
        np.put_along_axis(U, drop, 0.0, axis=1)
    return (U @ V[:r]).astype(np.float32)


def overlap_weights(eig: np.ndarray, gamma: float) -> np.ndarray:
    """
    Profile 4: theoretical squared overlap |<v_hat, v>|^2 of every direction (spiked model, noise
    variance 1; Paul 2007, Benaych-Georges & Nadakuditi 2011). 0 below the bulk edge (1 + sqrt(gamma))^2.
    ---
    Input:
    - eig (type:numpy.ndarray): Eigenvalues of S
    - gamma (type:float): p / n
    ---
    Output:
    - w(type:numpy.ndarray): Weight in [0, 1] of every direction
    """
    edge = (1 + np.sqrt(gamma)) ** 2
    w = np.zeros_like(eig, dtype=float)
    out = eig > edge
    b = eig[out] - 1 - gamma
    ell = 0.5 * (b + np.sqrt(b ** 2 - 4 * gamma))           # spike strength from lambda = (1 + l)(1 + gamma / l)
    w[out] = (1 - gamma / ell ** 2) / (1 + gamma / ell)
    return np.clip(w, 0, 1)


def overlap_denoise(Z: np.ndarray, V: np.ndarray, w: np.ndarray, r: int) -> np.ndarray:
    """
    Profile 4: z_tilde_i = sum_{j <= r} w_j c_ij v_j (directions weighted by their overlap).
    ---
    Input:
    - Z (type:numpy.ndarray): Z-scores (patients x genes)
    - V (type:numpy.ndarray): Eigenvectors (rows)
    - w (type:numpy.ndarray): Overlap weights
    - r (type:int): Number of directions used
    ---
    Output:
    - Z_tilde(type:numpy.ndarray): Denoised profiles (patients x genes)
    """
    return ((Z @ V[:r].T) * w[:r]) @ V[:r]


#############################
#------------ B. Signatures --------------------#
#############################
def signature(Z: np.ndarray, k: int, variant: str, keep: np.ndarray | None = None) -> np.ndarray:
    """
    Patients x genes matrix with k non-zeros per row. abs and abs_w = analysis.signature_features.
    ---
    Input:
    - Z (type:numpy.ndarray): Profiles (patients x genes)
    - k (type:int): Signature size
    - variant (type:str): 'abs', 'abs_w' (value = profile), 'up', 'down' or 'abs_minexpr'
    - keep (type:numpy.ndarray or None): Allowed genes for 'abs_minexpr'
    ---
    Output:
    - F(type:numpy.ndarray): 1 (or the profile value for abs_w) for the kept genes, 0 otherwise
    """
    assert variant in VARIANTS, f"variant must be in {VARIANTS}"
    score = {"up": Z, "down": -Z}.get(variant, np.abs(Z))
    if variant == "abs_minexpr":
        score = np.where(keep[None, :], score, -np.inf)
    F = np.zeros_like(Z, dtype=np.float32)
    np.put_along_axis(F, top_k_indices(score, k), 1.0, axis=1)
    return F * Z if variant == "abs_w" else F


def top_k_signed(Z: np.ndarray, k: int):
    """
    The k genes with the largest |profile| of every patient, and their signed values.
    ---
    Input:
    - Z (type:numpy.ndarray): Profiles (patients x genes)
    - k (type:int): Signature size
    ---
    Output:
    - idx(type:numpy.ndarray): Column indices (patients x k)
    - val(type:numpy.ndarray): Profile values of these genes (patients x k)
    """
    idx = top_k_indices(np.abs(Z), k)
    return idx, np.take_along_axis(Z, idx, axis=1)


def random_signature(n: int, p: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """
    Null control: k random genes per patient.
    ---
    Input:
    - n (type:int): Number of patients
    - p (type:int): Number of genes
    - k (type:int): Signature size
    - rng (type:numpy.random.Generator): Random generator
    ---
    Output:
    - F(type:numpy.ndarray): Binary matrix (n x p)
    """
    F = np.zeros((n, p), dtype=np.float32)
    for i in range(n):
        F[i, rng.choice(p, k, replace=False)] = 1.0
    return F


def describe(F: np.ndarray, ref: np.ndarray, is_pam50: np.ndarray) -> dict:
    """
    Overlap with a reference signature, share of PAM50 genes and number of genes used in the cohort.
    ---
    Input:
    - F (type:numpy.ndarray): Signature (patients x genes)
    - ref (type:numpy.ndarray): Reference signature (current pipeline)
    - is_pam50 (type:numpy.ndarray): Mask of the PAM50 genes
    ---
    Output:
    - stats(type:dict): Mean Jaccard with ref, % PAM50 genes, number of genes used
    """
    A, B = F != 0, ref != 0
    return {"overlap with current (Jaccard)": ((A & B).sum(1) / (A | B).sum(1)).mean(),
            "% PAM50 genes": 100 * (A[:, is_pam50].sum(1) / A.sum(1)).mean(),
            "genes used": int(A.any(0).sum())}


#############################
#------------ Classification --------------------#
#############################
def fit_score(F: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray):
    """
    Train analysis.signature_classifier on tr, balanced accuracy on te.
    Genes that are 0 for every training patient are dropped (speed only).
    ---
    Input:
    - F (type:numpy.ndarray): Features (patients x features)
    - y (type:numpy.ndarray): Subtypes
    - tr, te (type:numpy.ndarray): Training / test patients
    ---
    Output:
    - ba(type:float): Balanced accuracy on te
    - C(type:float): Regularisation chosen by the inner CV
    """
    used = (F[tr] != 0).any(0)
    clf = signature_classifier().fit(F[tr][:, used], y[tr])
    return balanced_accuracy_score(y[te], clf.predict(F[te][:, used])), float(clf[-1].C_[0])


def signed_features(D: np.ndarray, tr: np.ndarray) -> np.ndarray:
    """
    Signed disease scores -> features: arcsinh keeps the sign and compresses like a log
    (unsigned scores: analysis.disease_features). Scale learned on the training patients.
    ---
    Input:
    - D (type:numpy.ndarray): Disease scores (patients x diseases), may be negative
    - tr (type:numpy.ndarray): Training patients
    ---
    Output:
    - F(type:numpy.ndarray): Features
    """
    scale = np.median(np.abs(D[tr][D[tr] != 0])) + 1e-12
    return np.arcsinh(D / scale)


def mean_accuracy(df: pd.DataFrame, **sel):
    """
    Mean and std of the balanced accuracy over the rows matching every column=value (NaN allowed).
    ---
    Input:
    - df (type:pandas.DataFrame): CV results
    - sel: column=value filters
    ---
    Output:
    - mean(type:float), std(type:float)
    """
    d = df
    for col, val in sel.items():
        d = d[d[col].isna()] if (isinstance(val, float) and np.isnan(val)) else d[d[col] == val]
    return d["balanced_accuracy"].mean(), d["balanced_accuracy"].std()


#############################
#------------ Disease ranks --------------------#
#############################
def degree_corrected(D: np.ndarray, stationary: np.ndarray, degree: np.ndarray, beta: float,
                     min_genes: int = 0) -> np.ndarray:
    """
    Raw PageRank scores divided by stationary**beta; diseases with fewer than min_genes genes ranked last
    (as min_disease_genes of model.ImprovedPatientToDrugModel).
    ---
    Input:
    - D (type:numpy.ndarray): Raw disease scores (patients x diseases)
    - stationary (type:numpy.ndarray): Stationary mass of every disease
    - degree (type:numpy.ndarray): Number of genes of every disease in the graph
    - beta (type:float): 0 = raw, 0.5 = / sqrt(degree), 1 = / degree
    - min_genes (type:int): Minimum number of genes
    ---
    Output:
    - S(type:numpy.ndarray): Corrected scores
    """
    S = D / np.maximum(stationary, 1e-12)[None, :] ** beta
    if min_genes > 0:
        S = np.where((degree >= min_genes)[None, :], S, -np.inf)
    return S


def best_rank(S: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """
    Best rank (1 = top) of the target diseases for every patient; NaN if there is no target.
    ---
    Input:
    - S (type:numpy.ndarray): Disease scores (patients x diseases)
    - targets (type:numpy.ndarray): Positions of the target diseases
    ---
    Output:
    - rank(type:numpy.ndarray): Best rank per patient
    """
    if len(targets) == 0:
        return np.full(len(S), np.nan)
    return column_ranks(S, targets).min(axis=1).astype(float)


def disease_influence(graph, disease_pos: int, col_nodes: np.ndarray, alpha: float = 0.15, n_iter: int = 40):
    """
    Influence of every gene on ONE disease. By linearity, score_d(s) = e_d^T alpha (I - (1-alpha) A)^-1 s = h^T s,
    with h = one PageRank on A^T started from the disease: the score of any signature is then sum_g w_g h_g.
    ---
    Input:
    - graph (type:PPRGraph): Diffusion graph
    - disease_pos (type:int): Position of the disease in graph.disease_local
    - col_nodes (type:numpy.ndarray): Global index of every gene column
    - alpha (type:float), n_iter (type:int): As personalized_pagerank
    ---
    Output:
    - h_gene(type:numpy.ndarray): Influence of every gene column (0 if absent from the graph)
    - in_graph(type:numpy.ndarray): Mask of the gene columns present in the graph
    """
    e = np.zeros(graph.A.shape[0])
    e[graph.disease_local[disease_pos]] = 1.0
    h = e.copy()
    for _ in range(n_iter):
        h = (1 - alpha) * (graph.A.T @ h) + alpha * e
    loc = graph.local_of[col_nodes]
    in_graph = loc >= 0
    return np.where(in_graph, h[np.maximum(loc, 0)], 0.0), in_graph


def influence_score(h_gene: np.ndarray, in_graph: np.ndarray, idx: np.ndarray, val: np.ndarray | None = None):
    """
    Raw PageRank score of one disease for every patient (= personalized_pagerank without degree correction).
    ---
    Input:
    - h_gene, in_graph (type:numpy.ndarray): Output of disease_influence
    - idx (type:numpy.ndarray): Signature genes (patients x k column indices)
    - val (type:numpy.ndarray or None): Their weights, may be negative (None = uniform)
    ---
    Output:
    - score(type:numpy.ndarray): Score per patient
    """
    w = np.ones(idx.shape) if val is None else val
    return (w * h_gene[idx]).sum(1) / np.maximum((np.abs(w) * in_graph[idx]).sum(1), 1e-12)


#############################
#------------ Cache --------------------#
#############################
def cached(csv: Path, compute, force: bool = False) -> pd.DataFrame:
    """
    Read the CSV if it exists, otherwise run compute(save), where save(rows) writes the CSV after every fold.
    ---
    Input:
    - csv (type:pathlib.Path): Cache file
    - compute (type:callable): compute(save) -> list of dict rows
    - force (type:bool): Recompute even if the file exists
    ---
    Output:
    - df(type:pandas.DataFrame): Results
    """
    csv = Path(csv)
    if csv.exists() and not force:
        df = pd.read_csv(csv)
        print(f"read {csv.name} ({len(df)} rows)")
        return df
    save = lambda rows: pd.DataFrame(rows).to_csv(csv, index=False)
    df = pd.DataFrame(compute(save))
    save(df.to_dict("records"))
    return df


#############################
#------------ Overlap profile inside the pipeline (healthy tissue reference) --------------------#
#############################
from model import ImprovedPatientToDrugModel, SignatureExtractor  # noqa: E402


class OverlapSignatureExtractor(SignatureExtractor):
    """
    Signature built on the overlap-weighted PCA profile, expressed against a reference.
    Only the PERSONAL part (z-scores within the cohort) is denoised; the disease part
    (tumour mean vs reference mean) is kept as is:
        profile = (std_T / std_ref) * z_tilde_cohort + (mean_T - mean_ref) / std_ref
    With the cohort as reference (mean_ref = mean_T, std_ref = std_T) this is z_tilde_cohort.
    ---
    Input:
    - k (type:int): Signature size
    - mode (type:str): 'abs' (top |profile|), 'up' or 'down'
    - r (type:int): Number of PCA directions (93 = all those out of the bulk)
    - signed (type:bool): weights() returns the signed profile values (abs_w) instead of |values|
    - std_floor_q (type:float): Floor of the reference std (see SignatureExtractor)
    ---
    Output:
    - None
    """

    def __init__(self, k: int = 100, mode: str = "abs", r: int = 93, signed: bool = False,
                 std_floor_q: float = 0.0):
        super().__init__(k, mode, 0.0, std_floor_q)
        self.r, self.signed = r, signed

    def fit_cohort(self, X: np.ndarray):
        """
        Statistics of the tumours, PCA basis and overlap weights (personal part).
        ---
        Input:
        - X (type:numpy.ndarray): Expression of the tumours (patients x genes)
        ---
        Output:
        - self(type:OverlapSignatureExtractor): The fitted extractor
        """
        Zc, self.mean_t_, self.std_t_ = zscore(X)
        self.V_, eig = pca_basis(Zc, self.r)
        self.w_ = overlap_weights(eig[:self.r], X.shape[1] / X.shape[0])
        return self

    def profile(self, X: np.ndarray) -> np.ndarray:
        """
        Denoised profile of every patient, expressed against the reference (see the class docstring).
        ---
        Input:
        - X (type:numpy.ndarray): Expression matrix (patients x genes)
        ---
        Output:
        - P(type:numpy.ndarray): Matrix (patients x genes)
        """
        Zc, _, _ = zscore(X, self.mean_t_, self.std_t_)
        Zt = overlap_denoise(Zc, self.V_, self.w_, self.r)
        return (self.std_t_ / self.std_) * Zt + (self.mean_t_ - self.mean_) / self.std_

    def transform(self, X: np.ndarray) -> np.ndarray:
        P = self.profile(X)
        score = {"abs": np.abs(P), "up": P, "down": -P}[self.mode]
        return top_k_indices(np.where(self.keep_, score, -np.inf), self.k)

    def signed_values(self, X: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Profile value (with its sign) of every selected gene."""
        return np.take_along_axis(self.profile(X), idx, axis=1)

    def weights(self, X: np.ndarray, idx: np.ndarray) -> np.ndarray:
        v = np.take_along_axis(self.profile(X), idx, axis=1)
        return v if self.signed else np.abs(v)


class OverlapPatientToDrugModel(ImprovedPatientToDrugModel):
    """
    ImprovedPatientToDrugModel whose signature comes from OverlapSignatureExtractor.
    signed=True: abs_w signature, PageRank started with the signed profile values.
    ---
    Input:
    - r (type:int), signed (type:bool): See OverlapSignatureExtractor
    - other arguments: as ImprovedPatientToDrugModel (X_ref, std_floor_q, min_disease_genes, ...)
    ---
    Output:
    - None
    """

    def __init__(self, *args, r: int = 93, signed: bool = False, **kwargs):
        kwargs.setdefault("seed_weight", "z" if signed else "uniform")
        super().__init__(*args, **kwargs)
        self.extractor = OverlapSignatureExtractor(self.extractor.k, self.extractor.mode, r, signed,
                                                   self.extractor.std_floor_q)

    def fit(self, X: np.ndarray, X_ref: np.ndarray | None = None):
        self.extractor.fit_cohort(X)
        return super().fit(X, X_ref)
