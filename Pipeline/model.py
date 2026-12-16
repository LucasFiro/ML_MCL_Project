"""
Patient -> diseases -> drugs model, built around the TxGNN graph.

Pipeline:
  1. SignatureExtractor      : top-k most atypical genes of every patient
  2. personalized_pagerank   : diffusion of these genes to the disease nodes     (method 1)
  3. pseudo_disease_embedding: 512-d embedding of a "pseudo-disease"            (method 2)
  4. score_drugs             : drug score = DistMult-like decoder
     (indication_vector finds the 'indication' relation vector in the TxGNN weights)

PatientToDrugModel chains these steps (original version). ImprovedPatientToDrugModel adds
optional settings; with its default values it behaves exactly like the original.

Anchored variant (optional, anchor != 'none'): instead of using the pseudo-disease directly,
start from a REAL disease node (e.g. 'breast cancer') and move it with the patient's deviation:
    h_patient = unit(h_anchor) + lam * (pseudo - cohort_mean) / mean_deviation_norm

Disease vote (optional, ImprovedPatientToDrugModel(drug_method='vote')): NO pseudo-disease.
Every top disease of the PageRank is decoded SEPARATELY, ranks the drugs, and the rankings are
combined (reciprocal rank fusion). See section 4 ter for why the vote must be on ranks.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import roc_auc_score

from load_data import DISEASE, DRUG, KnowledgeGraph
from tools import rank_matrix, top_k_indices, unit, zscore

# ⚠️ Check with: kg.edges["relation"].unique()
# Diffusion only through gene-gene and gene-disease edges: drug-disease edges
# (indication...) must stay OUT of the diffusion, otherwise we cheat.
DEFAULT_PPR_RELATIONS = ("protein_protein", "disease_protein")


#####################################################
#------------ 1. Gene signature --------------------#
#####################################################
class SignatureExtractor:
    """
    Gene signature of every patient: the k genes that differ the most from the reference.
    ---
    Input:
    - k (type:int): Signature size
    - mode (type:str): 'abs' (|z|), 'up' (over-expressed) or 'down' (under-expressed)
    - min_expr (type:float): Quantile of mean expression under which genes are excluded (0 = none)
    ---
    Output:
    - None
    """

    def __init__(self, k: int = 100, mode: str = "abs", min_expr: float = 0.0, std_floor_q: float = 0.0):
        """
        Store the settings. Lowly expressed genes have skewed distributions that give them
    extreme z-scores in a few patients: min_expr can exclude them.
        ---
        Input:
        - k (type:int): Signature size
        - mode (type:str): 'abs', 'up' or 'down'
        - min_expr (type:float): Expression quantile in [0, 1) under which genes are excluded
        - std_floor_q (type:float): The reference std of every gene is raised to at least this
          quantile of all the stds (0 = no floor). Useful with a small, homogeneous reference
          (normal tissue): a gene almost constant in healthy tissue would get huge z-scores.
        ---
        Output:
        - None
        """
        assert mode in ("abs", "up", "down")
        assert 0.0 <= min_expr < 1.0
        assert 0.0 <= std_floor_q < 1.0
        self.k, self.mode, self.min_expr, self.std_floor_q = k, mode, min_expr, std_floor_q

    def fit(self, X: np.ndarray):
        """
        Learn the reference mean / std of every gene and the genes allowed in the signature.
        ---
        Input:
        - X (type:numpy.ndarray): Reference matrix (samples x genes)
        ---
        Output:
        - self(type:SignatureExtractor): The fitted extractor
        """
        _, self.mean_, self.std_ = zscore(X)
        if getattr(self, "std_floor_q", 0.0) > 0:
            self.std_ = np.maximum(self.std_, np.quantile(self.std_, self.std_floor_q))
        self.keep_ = self.mean_ >= np.quantile(self.mean_, self.min_expr) if self.min_expr > 0 \
            else np.ones(X.shape[1], dtype=bool)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Column indices of the k most atypical genes of every patient.
        ---
        Input:
        - X (type:numpy.ndarray): Expression matrix (patients x genes)
        ---
        Output:
        - idx(type:numpy.ndarray): Matrix (patients x k) of column indices
        """
        Z, _, _ = zscore(X, self.mean_, self.std_)
        score = {"abs": np.abs(Z), "up": Z, "down": -Z}[self.mode]
        score = np.where(self.keep_, score, -np.inf)  # filtered genes: never selected
        return top_k_indices(score, self.k)  # (n_patients, k) column indices

    def weights(self, X: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """
        |z| of every selected gene: its weight in the signature.
        ---
        Input:
        - X (type:numpy.ndarray): Expression matrix (patients x genes)
        - idx (type:numpy.ndarray): Selected column indices (output of transform)
        ---
        Output:
        - w(type:numpy.ndarray): Matrix of |z|, same shape as idx
        """
        return np.abs(self.signed_values(X, idx))

    def signed_values(self, X: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """
        z (with its sign) of every selected gene.
        ---
        Input:
        - X (type:numpy.ndarray): Expression matrix (patients x genes)
        - idx (type:numpy.ndarray): Selected column indices (output of transform)
        ---
        Output:
        - z(type:numpy.ndarray): Matrix of z, same shape as idx
        """
        Z, _, _ = zscore(X, self.mean_, self.std_)
        return np.take_along_axis(Z, idx, axis=1)


#############################################################
#------------ 2. Diffusion in the graph --------------------#
#############################################################
@dataclass
class PPRGraph:
    """
    Graph used by the personalized PageRank (gene-gene and gene-disease edges only).
    ---
    Input:
    - A (type:scipy.sparse.csr_matrix): Column-stochastic transition matrix
    - local_of (type:numpy.ndarray): Global index -> local index (-1 if absent)
    - disease_local (type:numpy.ndarray): Local indices of the disease nodes
    - disease_nodes (type:numpy.ndarray): Matching global indices
    - degree (type:numpy.ndarray): Degree of every local node
    ---
    Output:
    - None
    """
    A: sparse.csr_matrix       # transition matrix (column-stochastic)
    local_of: np.ndarray       # global index -> local index (-1 if absent)
    disease_local: np.ndarray  # local indices of the disease nodes
    disease_nodes: np.ndarray  # matching global indices
    degree: np.ndarray         # degree of every local node


def build_ppr_graph(kg: KnowledgeGraph, relations=DEFAULT_PPR_RELATIONS) -> PPRGraph:
    """
    Build the undirected diffusion graph from the chosen relations.
    ---
    Input:
    - kg (type:KnowledgeGraph): Knowledge graph
    - relations (type:tuple): Relations kept for the diffusion
    ---
    Output:
    - graph(type:PPRGraph): Diffusion graph
    """
    e = kg.edges[kg.edges["relation"].isin(relations)]
    if e.empty:
        raise ValueError(f"No edge for {relations}. Available relations: {kg.edges['relation'].unique()}")
    used = np.unique(np.concatenate([e["x_index"].to_numpy(), e["y_index"].to_numpy()]))
    local_of = np.full(len(kg.nodes), -1, dtype=np.int64)
    local_of[used] = np.arange(len(used))
    x, y = local_of[e["x_index"].to_numpy()], local_of[e["y_index"].to_numpy()]
    n = len(used)
    adj = sparse.coo_matrix((np.ones(len(x), dtype=np.float32), (x, y)), shape=(n, n)).tocsr()
    adj = adj.maximum(adj.T)          # undirected graph
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=0)).ravel()
    A = (adj @ sparse.diags(1.0 / np.maximum(deg, 1.0))).tocsr().astype(np.float32)
    is_dis = kg.node_type[used] == DISEASE
    return PPRGraph(A, local_of, np.where(is_dis)[0], used[is_dis], deg)


DEGREE_MODES = ("none", "stationary", "null_z")


def _degree_mode(degree_correct) -> str:
    """
    Accept the old boolean (True -> 'stationary', False -> 'none') or a mode name.
    ---
    Input:
    - degree_correct (type:bool or str): Degree correction setting
    ---
    Output:
    - mode(type:str): 'none', 'stationary' or 'null_z'
    """
    if isinstance(degree_correct, bool):
        return "stationary" if degree_correct else "none"
    assert degree_correct in DEGREE_MODES, f"degree_correct must be in {DEGREE_MODES}"
    return degree_correct


def personalized_pagerank(graph: PPRGraph, seed_nodes: list, alpha: float = 0.15,
                          n_iter: int = 40, batch: int = 64, degree_correct: bool | str = True,
                          seed_weights: list | None = None, degree_power: float = 1.0) -> np.ndarray:
    """
    Score every disease for every patient by diffusing the signature genes in the graph.
    'stationary' divides by the stationary mass (~degree): the score becomes an enrichment.
    The weights may be negative (signed signature): they are normalised by sum |w|, and since the
    diffusion is linear the result is PPR(positive genes) - PPR(negative genes).
    ---
    Input:
    - graph (type:PPRGraph): Diffusion graph
    - seed_nodes (type:list): One array of GLOBAL gene indices per patient
    - alpha (type:float): Restart probability
    - n_iter (type:int): Number of power iterations
    - batch (type:int): Patients processed together
    - degree_correct (type:bool or str): Degree correction ('null_z' is handled by the model)
    - seed_weights (type:list or None): One array of weights per patient, may be negative (None = uniform)
    - degree_power (type:float): 'stationary' correction divides by stationary**degree_power
      (1 = by the degree, 0.5 = by its square root)
    ---
    Output:
    - scores(type:numpy.ndarray): Matrix (patients x diseases) of scores
    """
    degree_correct = _degree_mode(degree_correct) == "stationary"
    n_nodes = graph.A.shape[0]
    out = np.zeros((len(seed_nodes), len(graph.disease_local)), dtype=np.float32)
    for s in range(0, len(seed_nodes), batch):
        chunk = seed_nodes[s:s + batch]
        S = np.zeros((n_nodes, len(chunk)), dtype=np.float32)
        for j, nodes in enumerate(chunk):
            loc = graph.local_of[np.asarray(nodes, dtype=np.int64)]
            w = np.ones(len(loc)) if seed_weights is None else np.asarray(seed_weights[s + j], dtype=float)
            ok = loc >= 0                     # genes absent from the diffusion graph: ignored
            if ok.any() and np.abs(w[ok]).sum() > 0:
                np.add.at(S[:, j], loc[ok], w[ok] / np.abs(w[ok]).sum())
        P = S.copy()
        for _ in range(n_iter):
            P = (1 - alpha) * (graph.A @ P) + alpha * S
        out[s:s + len(chunk)] = P[graph.disease_local].T
    if degree_correct:
        stationary = graph.degree[graph.disease_local] / graph.degree.sum()
        out = out / np.maximum(stationary, 1e-12)[None, :] ** degree_power
    return out


################################################################################
#------------ 3. Pseudo-disease embedding & 4. Drug scores --------------------#
################################################################################
def pseudo_disease_embedding(kg: KnowledgeGraph, graph: PPRGraph, seed_nodes: list,
                             disease_scores: np.ndarray, mode: str = "mix",
                             top_n: int = 10, beta: float = 0.5) -> np.ndarray:
    """
    Embedding of a 'pseudo-disease' for every patient.
    'genes': mean of the signature genes ; 'diseases': weighted mean of the top_n diseases ;
    'mix': beta * genes + (1 - beta) * diseases (each normalised).
    ---
    Input:
    - kg (type:KnowledgeGraph): Knowledge graph
    - graph (type:PPRGraph): Diffusion graph
    - seed_nodes (type:list): Signature of every patient (global indices)
    - disease_scores (type:numpy.ndarray): Matrix (patients x diseases) from the PageRank
    - mode (type:str): 'genes', 'diseases' or 'mix'
    - top_n (type:int): Number of diseases averaged
    - beta (type:float): Weight of the gene part in 'mix'
    ---
    Output:
    - pseudo(type:numpy.ndarray): Matrix (patients x dim) of pseudo-disease embeddings
    """
    dim = next(iter(kg.emb.values())).shape[1]
    emb_dis = kg.embed(graph.disease_nodes)
    top = top_k_indices(disease_scores, top_n)
    out = np.zeros((len(seed_nodes), dim), dtype=np.float32)
    for i, nodes in enumerate(seed_nodes):
        g = unit(kg.embed(np.asarray(nodes)).mean(axis=0))
        w = np.maximum(disease_scores[i, top[i]], 0) + 1e-12
        d = unit((emb_dis[top[i]] * (w / w.sum())[:, None]).sum(axis=0))
        out[i] = {"genes": g, "diseases": d, "mix": beta * g + (1 - beta) * d}[mode]
    return out


def score_drugs(kg: KnowledgeGraph, pseudo: np.ndarray, rel: np.ndarray | None = None):
    """
    DistMult score of every drug: sum_k(h_drug[k] * rel[k] * h_disease[k]).
    ---
    Input:
    - kg (type:KnowledgeGraph): Knowledge graph
    - pseudo (type:numpy.ndarray): Matrix (patients x dim) of (pseudo-)disease embeddings
    - rel (type:numpy.ndarray or None): Relation vector ('indication'); None = plain dot product
    ---
    Output:
    - scores(type:numpy.ndarray): Matrix (patients x drugs) of scores
    - drug_nodes(type:numpy.ndarray): Global indices of the drugs (columns)
    """
    drug_nodes = kg.nodes_of_type(DRUG)
    D = kg.embed(drug_nodes)
    r = np.ones(D.shape[1], dtype=np.float32) if rel is None else rel
    return pseudo @ (D * r).T, drug_nodes


#######################################################################################
#------------ 4 ter. Disease vote: drug scores WITHOUT pseudo-disease --------------------#
#######################################################################################
# Pseudo-disease: top diseases -> ONE averaged embedding (+ mean of the gene embeddings) -> decoder.
# Vote: decoder on EVERY top disease separately -> each disease ranks the drugs -> weighted vote.
# Why ranks and not a weighted sum of the decoder scores? DistMult is LINEAR in h_disease:
#     sum_d w_d * score(drug, d) = score(drug, sum_d w_d * h_d)
# so a weighted sum of scores IS the decoder on the weighted mean embedding, i.e. the pseudo-disease
# (emb_mode='diseases'): nothing would change. The vote must be NON-LINEAR to keep the diseases
# apart. Reciprocal rank fusion: vote of disease d for a drug = 1 / (rrf_k + rank of the drug for d),
# so a drug ranked first by ONE disease keeps a strong vote instead of being diluted.
# Hub drugs: before ranking, the scores of every disease are z-scored per drug against random real
# diseases (drug_correct='null_z', same drug_mean_ / drug_std_): a drug ranks high for a disease
# only if it is MORE indicated for it than for any disease.
VOTE_AGGS = ("rrf", "percentile", "linear")
DISEASE_WEIGHTS = ("score", "rank", "uniform")


def disease_weights(top_scores: np.ndarray, mode: str = "score") -> np.ndarray:
    """
    Weight of every disease of the top list of every patient (each row sums to 1).
    ---
    Input:
    - top_scores (type:numpy.ndarray): Scores of the top-n diseases, sorted (patients x n)
    - mode (type:str): 'score' (positive part of the PageRank score, as the pseudo-disease),
      'rank' (1 / position in the list) or 'uniform'
    ---
    Output:
    - w(type:numpy.ndarray): Weights (patients x n)
    """
    assert mode in DISEASE_WEIGHTS, f"weight must be in {DISEASE_WEIGHTS}"
    if mode == "score":
        w = np.maximum(top_scores, 0) + 1e-12
    elif mode == "rank":
        w = np.tile(1.0 / np.arange(1, top_scores.shape[1] + 1), (len(top_scores), 1))
    else:
        w = np.ones_like(top_scores, dtype=float)
    return (w / w.sum(axis=1, keepdims=True)).astype(np.float32)


def drug_votes(S: np.ndarray, agg: str = "rrf", rrf_k: float = 60.0) -> np.ndarray:
    """
    Turn the drug scores of ONE disease per row into its vote for every drug.
    ---
    Input:
    - S (type:numpy.ndarray): Decoder scores (diseases x drugs), already corrected for hub drugs
    - agg (type:str): 'rrf' (1 / (rrf_k + rank)), 'percentile' (1 = best, 0 = worst) or
      'linear' (S itself: ablation, ~ pseudo-disease with emb_mode 'diseases')
    - rrf_k (type:float): Smoothing of the reciprocal rank fusion (larger = flatter vote)
    ---
    Output:
    - V(type:numpy.ndarray): Votes (diseases x drugs)
    """
    assert agg in VOTE_AGGS, f"agg must be in {VOTE_AGGS}"
    if agg == "linear":
        return S.astype(np.float32)
    R = rank_matrix(S)  # 1 = best drug of this disease
    if agg == "rrf":
        return (1.0 / (rrf_k + R)).astype(np.float32)
    return (1.0 - (R - 1) / max(S.shape[1] - 1, 1)).astype(np.float32)


def vote_drug_scores(kg: KnowledgeGraph, graph: PPRGraph, disease_scores: np.ndarray, rel: np.ndarray | None = None,
                     drug_mean: np.ndarray | None = None, drug_std: np.ndarray | None = None, n: int = 10,
                     agg: str = "rrf", weight: str = "score", rrf_k: float = 60.0, batch: int = 16,
                     anchor_node: str | None = None, anchor_w: float = 0.0):
    """
    Drug scores of every patient = weighted vote of her top-n diseases, each one decoded separately.
    Patients are processed by batches: only the diseases present in the batch are decoded
    (never a full diseases x drugs matrix in memory).
    ---
    Input:
    - kg (type:KnowledgeGraph): Knowledge graph
    - graph (type:PPRGraph): Diffusion graph (columns of disease_scores = graph.disease_nodes)
    - disease_scores (type:numpy.ndarray): PageRank disease scores (patients x diseases)
    - rel (type:numpy.ndarray or None): 'indication' relation vector of the decoder
    - drug_mean, drug_std (type:numpy.ndarray or None): Per-drug statistics over random diseases
      (drug_correct='null_z'); None = no hub correction
    - n (type:int): Number of diseases that vote
    - agg (type:str): See drug_votes
    - weight (type:str): See disease_weights
    - rrf_k (type:float): See drug_votes
    - batch (type:int): Patients processed together. The result does not depend on it (every patient
      votes on her own diseases); only the size of the intermediate matrices does. Kept small: the
      ranking of a batch allocates two int64 matrices (diseases of the batch x drugs), and that peak
      is what made the machine reboot on long runs.
    - anchor_node (type:str or None): Disease added to the voters of EVERY patient (None = none).
      Vote transposition of the anchored variant: a real disease votes for everyone, the diseases
      of the patient share what is left.
    - anchor_w (type:float): Weight of the anchor in [0, 1]; the patient's diseases are scaled by
      (1 - anchor_w). 0 = the vote as before, 1 = every patient gets the anchor's ranking.
    ---
    Output:
    - scores(type:numpy.ndarray): Matrix (patients x drugs)
    - drug_nodes(type:numpy.ndarray): Global indices of the drugs (columns)
    """
    assert 0.0 <= anchor_w <= 1.0, "anchor_w must be in [0, 1]"
    drug_nodes = kg.nodes_of_type(DRUG)
    D = kg.embed(drug_nodes)
    DR = (D * (np.ones(D.shape[1], dtype=np.float32) if rel is None else rel)).T  # decoder, as score_drugs
    emb_dis = unit(kg.embed(graph.disease_nodes)).astype(np.float32)  # unit norm, as the drug null
    top = top_k_indices(disease_scores, n)
    w = disease_weights(np.take_along_axis(disease_scores, top, axis=1), weight)
    if anchor_node is not None and anchor_w > 0:
        pos = np.flatnonzero(graph.disease_nodes == find_disease(kg, anchor_node))
        if not len(pos):
            raise ValueError(f"anchor '{anchor_node}' is not a disease of the diffusion graph")
        top = np.concatenate([top, np.full((len(top), 1), int(pos[0]), dtype=top.dtype)], axis=1)
        w = np.concatenate([(1.0 - anchor_w) * w,
                            np.full((len(w), 1), anchor_w, dtype=w.dtype)], axis=1)
    out = np.zeros((len(disease_scores), len(drug_nodes)), dtype=np.float32)
    for s in range(0, len(top), batch):
        t, ws = top[s:s + batch], w[s:s + batch]
        uniq, inv = np.unique(t.ravel(), return_inverse=True)
        S = emb_dis[uniq] @ DR                                    # (diseases of the batch, drugs)
        if drug_mean is not None:
            S = (S - drug_mean) / drug_std
        V = drug_votes(S, agg, rrf_k)
        rows = np.repeat(np.arange(len(t)), t.shape[1])
        W = sparse.csr_matrix((ws.ravel(), (rows, inv.ravel())), shape=(len(t), len(uniq)))
        out[s:s + len(t)] = W @ V
    return out, drug_nodes


############################################################################################
#------------ 4 bis. 'indication' relation vector in the TxGNN weights --------------------#
############################################################################################
# TxGNN scores a (drug, disease) pair with DistMult:
#     score = sum_k h_drug[k] * w_rel[k] * h_disease[k]
# The checkpoint stores one w_rel vector per relation type, without saying which is which.
# For each row we score the true 'indication' pairs of the graph against random pairs:
# the row that separates them best (highest AUROC) is the 'indication' relation.
# DistMult is symmetric: 'indication' and 'rev_indication' both work.
def known_pairs(kg: KnowledgeGraph, relation: str = "indication") -> np.ndarray:
    """
    (drug, disease) pairs of GLOBAL indices linked by a relation in the graph.
    ---
    Input:
    - kg (type:KnowledgeGraph): Knowledge graph
    - relation (type:str): Relation name
    ---
    Output:
    - pairs(type:numpy.ndarray): Array (n x 2) of (drug, disease) indices
    """
    e = kg.edges[kg.edges["relation"] == relation]
    x, y = e["x_index"].to_numpy(), e["y_index"].to_numpy()
    tx, ty = kg.node_type[x], kg.node_type[y]
    fwd = (tx == DRUG) & (ty == DISEASE)
    bwd = (tx == DISEASE) & (ty == DRUG)
    pairs = np.vstack([np.c_[x[fwd], y[fwd]], np.c_[y[bwd], x[bwd]]])
    pairs = np.unique(pairs, axis=0)
    has_emb = kg.nodes["type_idx"].notna().to_numpy()  # only the nodes that have an embedding
    return pairs[has_emb[pairs[:, 0]] & has_emb[pairs[:, 1]]]


def find_relation_row(kg: KnowledgeGraph, relation: str = "indication", n_max: int = 5000,
                      seed: int = 0) -> pd.DataFrame:
    """
    AUROC of every row of kg.w_rels (and of a plain dot product) on the pairs of a relation.
    ---
    Input:
    - kg (type:KnowledgeGraph): Knowledge graph with w_rels
    - relation (type:str): Relation to look for
    - n_max (type:int): Maximum number of positive pairs
    - seed (type:int): Random seed for the negative pairs
    ---
    Output:
    - table(type:pandas.DataFrame): Rows sorted by AUROC: the first one is the best candidate
    """
    if kg.w_rels is None:
        raise ValueError("kg.w_rels is None: load model.pt with load_kg() first.")
    rng = np.random.default_rng(seed)
    pos = known_pairs(kg, relation)
    if len(pos) == 0:
        raise ValueError(f"No '{relation}' edge found. Relations: {kg.edges['relation'].unique()}")
    if len(pos) > n_max:
        pos = pos[rng.choice(len(pos), n_max, replace=False)]

    # Negatives: random (drug, disease) pairs that are not known positives
    drugs, diseases = kg.nodes_of_type(DRUG), kg.nodes_of_type(DISEASE)
    known = set(map(tuple, known_pairs(kg, relation)))
    neg = []
    while len(neg) < len(pos):
        p = (rng.choice(drugs), rng.choice(diseases))
        if p not in known:
            neg.append(p)
    neg = np.array(neg)

    pairs = np.vstack([pos, neg])
    labels = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    h_drug = kg.embed(pairs[:, 0])
    h_dis = kg.embed(pairs[:, 1])

    rows = [{"row": "dot product (no w_rel)",
             "auroc": roc_auc_score(labels, (h_drug * h_dis).sum(1))}]
    for r, w in enumerate(np.asarray(kg.w_rels)):
        rows.append({"row": r, "auroc": roc_auc_score(labels, (h_drug * w * h_dis).sum(1))})
    out = pd.DataFrame(rows).sort_values("auroc", ascending=False).reset_index(drop=True)
    print(f"{len(pos)} '{relation}' pairs vs {len(neg)} random pairs")
    return out


def indication_vector(kg: KnowledgeGraph, mode: str = "auto"):
    """
    Vector w_rel of the 'indication' relation (or None = plain dot product).
    ---
    Input:
    - kg (type:KnowledgeGraph): Knowledge graph
    - mode (type:str): 'auto' (search w_rels) or 'none'
    ---
    Output:
    - rel(type:numpy.ndarray or None): Relation vector
    """
    if mode == "none" or kg.w_rels is None:
        return None
    try:
        table = find_relation_row(kg, "indication")
    except ValueError as e:
        print(f"⚠️ {e} -> plain dot product")
        return None
    print(table.head(4).to_string(index=False))
    best = table[table["row"] != "dot product (no w_rel)"].iloc[0]
    print(f"-> ligne {best['row']} of w_rels used (AUROC {best['auroc']:.3f})")
    return kg.w_rels[int(best["row"])]


####################################################################################################
#------------ 3 bis. Pseudo-disease anchored on a real disease node (optional) --------------------#
####################################################################################################
ANCHOR_MODES = ("none", "breast", "subtype")
BREAST_NODE = "breast cancer"
# PAM50 subtypes whose TxGNN node gives consistent drugs. The others fall back
# on BREAST_NODE: in TxGNN, 'luminal A' and 'luminal B' have identical embeddings, and
# 'basal-like' ranks tamoxifen first (inconsistent: basal tumours are usually ER-).
SUBTYPE_NODES = {"Her2": "HER2 positive breast carcinoma"}


def find_disease(kg: KnowledgeGraph, name: str) -> int:
    """
    Global index of the disease node with a given name (case insensitive).
    ---
    Input:
    - kg (type:KnowledgeGraph): Knowledge graph
    - name (type:str): Disease name
    ---
    Output:
    - node(type:int): Global node index
    """
    dis = kg.nodes_of_type(DISEASE)
    hit = dis[np.char.lower(kg.names(dis).astype(str)) == name.lower()]
    if len(hit) == 0:
        raise ValueError(f"No disease named '{name}' in the graph.")
    return int(hit[0])


def anchor_embeddings(kg: KnowledgeGraph, n: int, subtypes=None, anchor_node: str = BREAST_NODE,
                      subtype_nodes: dict | None = None) -> np.ndarray:
    """
    Unit embedding of the anchor of every patient (one disease, or one per subtype).
    ---
    Input:
    - kg (type:KnowledgeGraph): Knowledge graph
    - n (type:int): Number of patients
    - subtypes (type:numpy.ndarray or None): Subtype of every patient (None = same anchor for all)
    - anchor_node (type:str): Name of the default anchor disease
    - subtype_nodes (type:dict or None): Subtype -> anchor disease name
    ---
    Output:
    - A(type:numpy.ndarray): Matrix (n x dim) of anchor embeddings
    """
    subtype_nodes = SUBTYPE_NODES if subtype_nodes is None else subtype_nodes
    A = np.tile(unit(kg.embed([find_disease(kg, anchor_node)])[0]), (n, 1))
    if subtypes is not None:
        subtypes = np.asarray(subtypes)
        for st, name in subtype_nodes.items():
            mask = subtypes == st
            if mask.any():
                A[mask] = unit(kg.embed([find_disease(kg, name)])[0])
    return A.astype(np.float32)


def anchored_pseudo(anchor: np.ndarray, pseudo: np.ndarray, center: np.ndarray, scale: float,
                    lam: float) -> np.ndarray:
    """
    unit(anchor) + lam * centred deviation of the patient (deviation scaled to a mean norm of 1).
    ---
    Input:
    - anchor (type:numpy.ndarray): Anchor embeddings (patients x dim)
    - pseudo (type:numpy.ndarray): Pseudo-disease embeddings (patients x dim)
    - center (type:numpy.ndarray): Cohort mean of the pseudo-diseases
    - scale (type:float): Mean norm of the deviation
    - lam (type:float): Weight of the deviation (0 = anchor only)
    ---
    Output:
    - h(type:numpy.ndarray): Anchored embeddings (patients x dim)
    """
    return anchor + lam * (pseudo - center) / scale


##############################################
#------------ Full model --------------------#
##############################################
class PatientToDrugModel:
    """
    Patient -> signature -> diseases (PageRank) -> pseudo-disease -> drugs (original version).
    ---
    Input:
    - kg (type:KnowledgeGraph): Knowledge graph
    - graph (type:PPRGraph): Diffusion graph
    - col_nodes (type:numpy.ndarray): Global node index of every gene column
    - ... (type:various): Settings, see __init__
    ---
    Output:
    - None
    """

    def __init__(self, kg: KnowledgeGraph, graph: PPRGraph, col_nodes: np.ndarray, k: int = 100,
                 sig_mode: str = "abs", alpha: float = 0.15, top_n: int = 10,
                 degree_correct: bool | str = True, emb_mode: str = "mix", rel: np.ndarray | None = None,
                 n_null: int = 200, seed: int = 0, anchor: str = "none", lam: float = 0.5,
                 anchor_node: str = BREAST_NODE, subtype_nodes: dict | None = None, min_expr: float = 0.0,
                 seed_weight: str = "uniform", mix_beta: float = 0.5, degree_power: float = 1.0):
        """
        Store the settings of the pipeline.
        ---
        Input:
        - kg (type:KnowledgeGraph): Knowledge graph
        - graph (type:PPRGraph): Diffusion graph
        - col_nodes (type:numpy.ndarray): Global node index of every gene column
        - k (type:int): Signature size
        - sig_mode (type:str): 'abs', 'up' or 'down'
        - alpha (type:float): PageRank restart probability
        - top_n (type:int): Diseases used for the pseudo-disease
        - degree_correct (type:bool or str): 'none', 'stationary' or 'null_z'
        - emb_mode (type:str): 'genes', 'diseases' or 'mix'
        - rel (type:numpy.ndarray or None): 'indication' relation vector
        - n_null (type:int): Null signatures used by 'null_z'
        - seed (type:int): Random seed
        - anchor (type:str): 'none', 'breast' or 'subtype'
        - lam (type:float): Weight of the patient deviation (anchored variant)
        - anchor_node (type:str): Default anchor disease
        - subtype_nodes (type:dict or None): Subtype -> anchor disease
        - min_expr (type:float): Expression quantile filter of the signature
        - seed_weight (type:str): PageRank start weights: 'uniform', 'z' (|z|), 'sign' (+1 over-expressed /
          -1 under-expressed) or 'z_signed' (z with its sign)
        - mix_beta (type:float): emb_mode 'mix': weight of the signature genes in the pseudo-disease
          (1 - mix_beta = weight of the top diseases)
        - degree_power (type:float): 'stationary' correction divides by stationary**degree_power
          (1 = by the degree, original ; 0.5 = by its square root)
        ---
        Output:
        - None
        """
        self.kg, self.graph, self.col_nodes = kg, graph, np.asarray(col_nodes)
        self.extractor = SignatureExtractor(k, sig_mode, min_expr)
        self.alpha, self.top_n = alpha, top_n
        self.degree_mode = _degree_mode(degree_correct)
        self.emb_mode, self.rel = emb_mode, rel
        self.n_null, self.seed = n_null, seed
        assert anchor in ANCHOR_MODES, f"anchor must be in {ANCHOR_MODES}"
        self.anchor, self.lam = anchor, lam
        self.anchor_node, self.subtype_nodes = anchor_node, subtype_nodes
        assert seed_weight in SEED_WEIGHTS, f"seed_weight must be one of {SEED_WEIGHTS}"
        self.seed_weight = seed_weight  # 'z': every start gene weighs its |z| in the PageRank
        self.mix_beta = mix_beta
        self.degree_power = degree_power

    def fit(self, X: np.ndarray, X_ref: np.ndarray | None = None):
        """
        Learn the z-score reference (and the null / centre statistics if needed).
    Default reference = the cohort itself: what distinguishes a patient from the OTHER patients.
        ---
        Input:
        - X (type:numpy.ndarray): Expression matrix (patients x genes)
        - X_ref (type:numpy.ndarray or None): Reference for the z-scores, e.g. normal tissue
        ---
        Output:
        - self(type:PatientToDrugModel): The fitted model
        """
        self.extractor.fit(X if X_ref is None else X_ref)
        if self.degree_mode == "null_z":
            self._fit_null(X)
        if self.anchor != "none":
            self._fit_center(X)
        return self

    def _fit_center(self, X: np.ndarray):
        """
        Mean pseudo-disease of the cohort and mean norm of the deviation to it (anchored variant).
        ---
        Input:
        - X (type:numpy.ndarray): Expression matrix (patients x genes)
        ---
        Output:
        - None
        """
        seeds = self.seeds(X)
        base = pseudo_disease_embedding(self.kg, self.graph, seeds, self.disease_scores(seeds, self.seed_weights(X)),
                                        self.emb_mode, self.top_n, getattr(self, "mix_beta", 0.5))
        self.center_ = base.mean(axis=0)
        self.scale_ = float(np.linalg.norm(base - self.center_, axis=1).mean()) + 1e-12

    def _fit_null(self, X: np.ndarray):
        """
        Mean / std of every disease score for degree-matched null signatures ('null_z').
        ---
        Input:
        - X (type:numpy.ndarray): Expression matrix (patients x genes)
        ---
        Output:
        - None
        """
        from analysis import make_null_seeds  # local import: avoids a circular import
        rng = np.random.default_rng(self.seed)
        real = self.seeds(X)
        pick = rng.choice(len(real), min(self.n_null, len(real)), replace=False)
        pool = self.col_nodes[self.extractor.keep_]  # same allowed genes as the real signature
        gdeg = self.graph.degree[self.graph.local_of[pool]]
        null = make_null_seeds("degree_matched", [real[i] for i in pick], pool, gdeg, seed=self.seed)
        # weights of the DRAWN genes (same rule as the null controls of analysis.py)
        raw = personalized_pagerank(self.graph, null, self.alpha, degree_correct="none",
                                    seed_weights=self.seed_weights_of(X[pick], null))
        self.null_mean_ = raw.mean(axis=0)
        self.null_std_ = raw.std(axis=0) + 1e-12

    def seeds(self, X: np.ndarray) -> list:
        """
        Signature of every patient, as global node indices.
        ---
        Input:
        - X (type:numpy.ndarray): Expression matrix (patients x genes)
        ---
        Output:
        - seeds(type:list): One array of global gene indices per patient
        """
        return [self.col_nodes[row] for row in self.extractor.transform(X)]

    def seed_weights(self, X: np.ndarray) -> list | None:
        """
        |z| weights of the signature genes (None if seed_weight == 'uniform').
        ---
        Input:
        - X (type:numpy.ndarray): Expression matrix (patients x genes)
        ---
        Output:
        - weights(type:list or None): One array of weights per patient
        """
        if self.seed_weight == "uniform":
            return None
        idx = self.extractor.transform(X)
        if self.seed_weight == "z":
            return list(self.extractor.weights(X, idx))
        v = self.extractor.signed_values(X, idx)
        return list(np.sign(v) if self.seed_weight == "sign" else v)

    def seed_weights_of(self, X: np.ndarray, seeds: list) -> list | None:
        """
        Weights of the GIVEN genes, read on the patient herself. Used by the null controls: the genes
        drawn at random start the PageRank with THEIR OWN z (or profile value), not with the z of the
        real signature. The only difference with the real model is then the choice of the genes.
        ---
        Input:
        - X (type:numpy.ndarray): Expression matrix (patients x genes)
        - seeds (type:list): One array of global node indices per patient (same order as the rows of X)
        ---
        Output:
        - weights(type:list or None): One array of weights per patient (None if seed_weight == 'uniform')
        """
        if self.seed_weight == "uniform":
            return None
        if getattr(self, "_col_of", None) is None:
            self._col_of = {int(n): j for j, n in enumerate(self.col_nodes)}
            assert len(self._col_of) == len(self.col_nodes), \
                "two gene columns share the same node: node -> column is ambiguous"
        idx = np.stack([np.array([self._col_of[int(g)] for g in s], dtype=int) for s in seeds])
        if self.seed_weight == "z":
            return list(self.extractor.weights(X, idx))
        v = self.extractor.signed_values(X, idx)
        return list(np.sign(v) if self.seed_weight == "sign" else v)

    def disease_scores(self, seeds: list, weights: list | None = None) -> np.ndarray:
        """
        Disease scores of every patient (PageRank + degree correction).
        ---
        Input:
        - seeds (type:list): Signature of every patient (global indices)
        - weights (type:list or None): Weights of the signature genes
        ---
        Output:
        - scores(type:numpy.ndarray): Matrix (patients x diseases)
        """
        if self.degree_mode == "null_z":
            raw = personalized_pagerank(self.graph, seeds, self.alpha, degree_correct="none", seed_weights=weights)
            return (raw - self.null_mean_) / self.null_std_
        return personalized_pagerank(self.graph, seeds, self.alpha, degree_correct=self.degree_mode,
                                     seed_weights=weights, degree_power=getattr(self, "degree_power", 1.0))

    def predict(self, X: np.ndarray, seeds: list | None = None, subtypes=None) -> dict:
        """
        Run the whole pipeline: diseases, pseudo-disease and drug scores.
        ---
        Input:
        - X (type:numpy.ndarray): Expression matrix (patients x genes)
        - seeds (type:list or None): Signatures to use (None = the real ones; given for the null controls)
        - subtypes (type:numpy.ndarray or None): Subtype of every patient (only for anchor='subtype')
        ---
        Output:
        - pred(type:dict): seeds, disease_scores, pseudo, drug_scores, drug_nodes
        """
        if seeds is None:
            seeds, weights = self.seeds(X), self.seed_weights(X)
        else:
            # Controls (given seeds): weights read on the given genes, not on the real signature
            weights = self.seed_weights_of(X, seeds)
        dis = self.disease_scores(seeds, weights)
        pseudo = pseudo_disease_embedding(self.kg, self.graph, seeds, dis, self.emb_mode, self.top_n,
                                          getattr(self, "mix_beta", 0.5))
        if self.anchor != "none":
            if self.anchor == "subtype" and subtypes is None:
                raise ValueError("anchor='subtype': pass `subtypes` to predict().")
            A = anchor_embeddings(self.kg, len(seeds), subtypes if self.anchor == "subtype" else None,
                                  self.anchor_node, self.subtype_nodes)
            pseudo = anchored_pseudo(A, pseudo, self.center_, self.scale_, self.lam)
        drugs, drug_nodes = score_drugs(self.kg, pseudo, self.rel)
        return {"seeds": seeds, "disease_scores": dis, "pseudo": pseudo,
                "drug_scores": drugs, "drug_nodes": drug_nodes}

###############################################################################################
#------------ Improved version: subclass, the original class is unchanged --------------------#
###############################################################################################
DRUG_CORRECT_MODES = ("none", "null_z")
DRUG_METHODS = ("pseudo", "vote")
SEED_WEIGHTS = ("uniform", "z", "sign", "z_signed")


class ImprovedPatientToDrugModel(PatientToDrugModel):
    """
    PatientToDrugModel with optional improvements (defaults = original behaviour).
    ---
    Input:
    - X_ref (type:numpy.ndarray or None): FIXED z-score reference, e.g. normal tissue
    - min_disease_genes (type:int): Diseases linked to fewer genes can never be ranked first
    - drug_correct (type:str): 'null_z': drug scores z-scored against random real diseases
    - n_drug_null (type:int): Number of random diseases for drug_correct
    - drug_method (type:str): 'pseudo' (decoder on the pseudo-disease, original) or 'vote' (section 4 ter)
    ---
    Output:
    - None
    """

    def __init__(self, *args, X_ref: np.ndarray | None = None, min_disease_genes: int = 0,
                 drug_correct: str = "none", n_drug_null: int = 2000, std_floor_q: float = 0.0,
                 drug_method: str = "pseudo", vote_n: int | None = None, vote_agg: str = "rrf",
                 vote_weight: str = "score", rrf_k: float = 60.0,
                 vote_anchor: str | None = None, vote_anchor_w: float = 0.0, **kwargs):
        """
        Store the extra settings and pass the others to PatientToDrugModel.
        ---
        Input:
        - *args (type:tuple): Positional arguments of PatientToDrugModel
        - X_ref (type:numpy.ndarray or None): Fixed z-score reference (also used by cross-validation)
        - min_disease_genes (type:int): Minimum number of genes of a ranked disease
        - drug_correct (type:str): 'none' or 'null_z'
        - n_drug_null (type:int): Number of random diseases for drug_correct
        - std_floor_q (type:float): Floor of the reference std (quantile), see SignatureExtractor
        - drug_method (type:str): 'pseudo' or 'vote'
        - vote_n (type:int or None): Number of diseases that vote (None = top_n, as the pseudo-disease)
        - vote_agg (type:str): 'rrf', 'percentile' or 'linear' (see drug_votes)
        - vote_weight (type:str): 'score', 'rank' or 'uniform' (see disease_weights)
        - rrf_k (type:float): Smoothing of the reciprocal rank fusion
        - vote_anchor (type:str or None): Disease that votes for every patient (None = none)
        - vote_anchor_w (type:float): Weight of that anchor in [0, 1] (0 = plain vote)
        - **kwargs (type:dict): Keyword arguments of PatientToDrugModel
        ---
        Output:
        - None
        """
        super().__init__(*args, **kwargs)
        assert drug_correct in DRUG_CORRECT_MODES, f"drug_correct must be in {DRUG_CORRECT_MODES}"
        assert drug_method in DRUG_METHODS, f"drug_method must be in {DRUG_METHODS}"
        assert vote_agg in VOTE_AGGS and vote_weight in DISEASE_WEIGHTS
        assert 0.0 <= vote_anchor_w <= 1.0, "vote_anchor_w must be in [0, 1]"
        self.vote_anchor, self.vote_anchor_w = vote_anchor, vote_anchor_w
        self.X_ref, self.min_disease_genes = X_ref, min_disease_genes
        self.drug_correct, self.n_drug_null = drug_correct, n_drug_null
        self.extractor.std_floor_q = std_floor_q
        self.drug_method, self.vote_n = drug_method, (self.top_n if vote_n is None else vote_n)
        self.vote_agg, self.vote_weight, self.rrf_k = vote_agg, vote_weight, rrf_k

    def fit(self, X: np.ndarray, X_ref: np.ndarray | None = None):
        # Before super().fit: _fit_null / _fit_center already call disease_scores (hence the mask)
        """
        Compute the disease mask and the drug null statistics, then fit as the original model.
        ---
        Input:
        - X (type:numpy.ndarray): Expression matrix (patients x genes)
        - X_ref (type:numpy.ndarray or None): Reference for the z-scores (None = self.X_ref)
        ---
        Output:
        - self(type:ImprovedPatientToDrugModel): The fitted model
        """
        self.disease_ok_ = self.graph.degree[self.graph.disease_local] >= self.min_disease_genes
        if self.drug_correct == "null_z":
            self._fit_drug_null()
        return super().fit(X, self.X_ref if X_ref is None else X_ref)

    def _fit_drug_null(self):
        """
        Mean / std of every drug score against REAL diseases drawn at random. Some drugs score
    high for any disease ('hubs'); z-scoring them asks 'is this drug more indicated for THIS
    patient than for any disease?'.
        ---
        Input:
        - None
        ---
        Output:
        - None
        """
        rng = np.random.default_rng(self.seed)
        dis = self.graph.disease_nodes
        pick = rng.choice(dis, min(self.n_drug_null, len(dis)), replace=False)
        S, _ = score_drugs(self.kg, unit(self.kg.embed(pick)), self.rel)
        self.drug_mean_ = S.mean(axis=0)
        self.drug_std_ = S.std(axis=0) + 1e-12

    def disease_scores(self, seeds: list, weights: list | None = None) -> np.ndarray:
        """
        Disease scores of the original model, with excluded diseases set to the row minimum.
        ---
        Input:
        - seeds (type:list): Signature of every patient (global indices)
        - weights (type:list or None): Weights of the signature genes
        ---
        Output:
        - scores(type:numpy.ndarray): Matrix (patients x diseases)
        """
        dis = super().disease_scores(seeds, weights)
        ok = getattr(self, "disease_ok_", None)
        if ok is None or ok.all():
            return dis
        # excluded diseases: set to the row minimum, so never ranked first
        return np.where(ok[None, :], dis, dis.min(axis=1, keepdims=True))

    def predict(self, X: np.ndarray, seeds: list | None = None, subtypes=None) -> dict:
        """
        Prediction of the original model, with the drug correction applied if requested.
        drug_method='vote': drug scores = vote of the top diseases (the hub correction is then applied
        per disease, BEFORE the vote). pred['pseudo'] is still returned (bottleneck), but not used.
        ---
        Input:
        - X (type:numpy.ndarray): Expression matrix (patients x genes)
        - seeds (type:list or None): Signatures to use (None = the real ones)
        - subtypes (type:numpy.ndarray or None): Subtype of every patient (anchored variant)
        ---
        Output:
        - pred(type:dict): seeds, disease_scores, pseudo, drug_scores, drug_nodes
        """
        out = super().predict(X, seeds=seeds, subtypes=subtypes)
        null_z = self.drug_correct == "null_z"
        if getattr(self, "drug_method", "pseudo") == "vote":
            out["drug_scores"], out["drug_nodes"] = vote_drug_scores(
                self.kg, self.graph, out["disease_scores"], self.rel,
                self.drug_mean_ if null_z else None, self.drug_std_ if null_z else None,
                n=self.vote_n, agg=self.vote_agg, weight=self.vote_weight, rrf_k=self.rrf_k,
                anchor_node=getattr(self, "vote_anchor", None),
                anchor_w=getattr(self, "vote_anchor_w", 0.0))
        elif null_z:
            out["drug_scores"] = (out["drug_scores"] - self.drug_mean_) / self.drug_std_
        return out


#####################################################################################################
#------------ 6. PCA shrinked profile (overlap weighting, random matrix theory) --------------------#
#####################################################################################################
# The z-scores of one patient against a small healthy reference are noisy. The profile is projected
# on the PCA basis of the cohort, every direction being weighted by its THEORETICAL overlap with the
# true direction (spiked model): a direction under the Marchenko-Pastur bulk edge gets weight 0.
# Only the personal part is denoised; the deviation to the healthy tissue is kept as it is.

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
#------------ Overlap profile inside the pipeline (healthy tissue reference) --------------------#
#############################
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
    - r (type:int): Number of PCA directions (81 = all those out of the bulk, training patients)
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
