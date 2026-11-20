"""Modèle patient -> maladies -> médicaments, construit autour du graphe TxGNN.

Pipeline (cf. diapo 5) :
  1. SignatureExtractor      : top-k gènes les plus atypiques de chaque patiente
  2. personalized_pagerank   : diffusion de ces gènes vers les nœuds "maladie"   (méthode 1)
  3. pseudo_disease_embedding: embedding 512-d d'une "pseudo-maladie"             (méthode 2)
  4. score_drugs             : score médicament = décodeur de type DistMult
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from load_data import DISEASE, DRUG, KnowledgeGraph
from tools import top_k_indices, zscore

# ⚠️ À vérifier avec : kg.edges["relation"].unique()
# On diffuse uniquement via gène-gène et gène-maladie : les arêtes médicament-maladie
# (indication...) doivent rester HORS de la diffusion, sinon on triche.
DEFAULT_PPR_RELATIONS = ("protein_protein", "disease_protein")


# --------------------------------------------------------------------------
# 1. Signature génique
# --------------------------------------------------------------------------
class SignatureExtractor:
    """Pour chaque patiente, les k gènes dont l'expression s'écarte le plus de la cohorte."""

    def __init__(self, k: int = 100, mode: str = "abs"):
        assert mode in ("abs", "up", "down")
        self.k, self.mode = k, mode

    def fit(self, X: np.ndarray):
        _, self.mean_, self.std_ = zscore(X)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z, _, _ = zscore(X, self.mean_, self.std_)
        score = {"abs": np.abs(Z), "up": Z, "down": -Z}[self.mode]
        return top_k_indices(score, self.k)  # (n_patients, k) indices de colonnes


# --------------------------------------------------------------------------
# 2. Diffusion dans le graphe
# --------------------------------------------------------------------------
@dataclass
class PPRGraph:
    A: sparse.csr_matrix       # matrice de transition (stochastique par colonne)
    local_of: np.ndarray       # indice global -> indice local (-1 si absent)
    disease_local: np.ndarray  # indices locaux des nœuds maladie
    disease_nodes: np.ndarray  # indices globaux correspondants
    degree: np.ndarray         # degré de chaque nœud local


def build_ppr_graph(kg: KnowledgeGraph, relations=DEFAULT_PPR_RELATIONS) -> PPRGraph:
    e = kg.edges[kg.edges["relation"].isin(relations)]
    if e.empty:
        raise ValueError(f"Aucune arête pour {relations}. Relations dispo : {kg.edges['relation'].unique()}")
    used = np.unique(np.concatenate([e["x_index"].to_numpy(), e["y_index"].to_numpy()]))
    local_of = np.full(len(kg.nodes), -1, dtype=np.int64)
    local_of[used] = np.arange(len(used))
    x, y = local_of[e["x_index"].to_numpy()], local_of[e["y_index"].to_numpy()]
    n = len(used)
    adj = sparse.coo_matrix((np.ones(len(x), dtype=np.float32), (x, y)), shape=(n, n)).tocsr()
    adj = adj.maximum(adj.T)          # graphe non orienté
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=0)).ravel()
    A = (adj @ sparse.diags(1.0 / np.maximum(deg, 1.0))).tocsr().astype(np.float32)
    is_dis = kg.node_type[used] == DISEASE
    return PPRGraph(A, local_of, np.where(is_dis)[0], used[is_dis], deg)


def personalized_pagerank(graph: PPRGraph, seed_nodes: list, alpha: float = 0.15,
                          n_iter: int = 40, batch: int = 64, degree_correct: bool = True) -> np.ndarray:
    """Scores de chaque maladie pour chaque patiente. seed_nodes : liste d'arrays d'indices GLOBAUX.

    degree_correct=True divise par la masse stationnaire (~degré) : le score devient un
    *enrichissement* et non plus le simple reflet de la connectivité (cf. diapo 6).
    """
    n_nodes = graph.A.shape[0]
    out = np.zeros((len(seed_nodes), len(graph.disease_local)), dtype=np.float32)
    for s in range(0, len(seed_nodes), batch):
        chunk = seed_nodes[s:s + batch]
        S = np.zeros((n_nodes, len(chunk)), dtype=np.float32)
        for j, nodes in enumerate(chunk):
            loc = graph.local_of[np.asarray(nodes)]
            loc = loc[loc >= 0]
            if len(loc):
                S[loc, j] = 1.0 / len(loc)
        P = S.copy()
        for _ in range(n_iter):
            P = (1 - alpha) * (graph.A @ P) + alpha * S
        out[s:s + len(chunk)] = P[graph.disease_local].T
    if degree_correct:
        stationary = graph.degree[graph.disease_local] / graph.degree.sum()
        out = out / np.maximum(stationary, 1e-12)[None, :]
    return out


# --------------------------------------------------------------------------
# 3. Pseudo-embedding de maladie  &  4. Score des médicaments
# --------------------------------------------------------------------------
def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def pseudo_disease_embedding(kg: KnowledgeGraph, graph: PPRGraph, seed_nodes: list,
                             disease_scores: np.ndarray, mode: str = "mix",
                             top_n: int = 10, beta: float = 0.5) -> np.ndarray:
    """Embedding d'une "pseudo-maladie" par patiente.

    'genes'    : moyenne des embeddings des gènes de la signature
    'diseases' : moyenne pondérée des embeddings des top_n maladies du PageRank
    'mix'      : beta * genes + (1 - beta) * diseases   (chacun normalisé)
    """
    dim = next(iter(kg.emb.values())).shape[1]
    emb_dis = kg.embed(graph.disease_nodes)
    top = top_k_indices(disease_scores, top_n)
    out = np.zeros((len(seed_nodes), dim), dtype=np.float32)
    for i, nodes in enumerate(seed_nodes):
        g = _unit(kg.embed(np.asarray(nodes)).mean(axis=0))
        w = np.maximum(disease_scores[i, top[i]], 0) + 1e-12
        d = _unit((emb_dis[top[i]] * (w / w.sum())[:, None]).sum(axis=0))
        out[i] = {"genes": g, "diseases": d, "mix": beta * g + (1 - beta) * d}[mode]
    return out


def score_drugs(kg: KnowledgeGraph, pseudo: np.ndarray, rel: np.ndarray | None = None):
    """Score DistMult : sum_k( h_drug[k] * rel[k] * h_disease[k] ).

    rel = None -> produit scalaire simple. Pour utiliser le vrai vecteur de la relation
    'indication' de TxGNN, passer kg.w_rels[i] (indice i à retrouver dans le code TxGNN).
    """
    drug_nodes = kg.nodes_of_type(DRUG)
    D = kg.embed(drug_nodes)
    r = np.ones(D.shape[1], dtype=np.float32) if rel is None else rel
    return pseudo @ (D * r).T, drug_nodes


# --------------------------------------------------------------------------
# Modèle complet
# --------------------------------------------------------------------------
class PatientToDrugModel:
    def __init__(self, kg: KnowledgeGraph, graph: PPRGraph, col_nodes: np.ndarray, k: int = 100,
                 sig_mode: str = "abs", alpha: float = 0.15, top_n: int = 10,
                 degree_correct: bool = True, emb_mode: str = "mix", rel: np.ndarray | None = None):
        self.kg, self.graph, self.col_nodes = kg, graph, np.asarray(col_nodes)
        self.extractor = SignatureExtractor(k, sig_mode)
        self.alpha, self.top_n, self.degree_correct = alpha, top_n, degree_correct
        self.emb_mode, self.rel = emb_mode, rel

    def fit(self, X: np.ndarray):
        self.extractor.fit(X)
        return self

    def seeds(self, X: np.ndarray) -> list:
        """Signature de chaque patiente, sous forme d'indices globaux de nœuds."""
        return [self.col_nodes[row] for row in self.extractor.transform(X)]

    def disease_scores(self, seeds: list) -> np.ndarray:
        return personalized_pagerank(self.graph, seeds, self.alpha, degree_correct=self.degree_correct)

    def predict(self, X: np.ndarray, seeds: list | None = None) -> dict:
        seeds = self.seeds(X) if seeds is None else seeds
        dis = self.disease_scores(seeds)
        pseudo = pseudo_disease_embedding(self.kg, self.graph, seeds, dis, self.emb_mode, self.top_n)
        drugs, drug_nodes = score_drugs(self.kg, pseudo, self.rel)
        return {"seeds": seeds, "disease_scores": dis, "pseudo": pseudo,
                "drug_scores": drugs, "drug_nodes": drug_nodes}
