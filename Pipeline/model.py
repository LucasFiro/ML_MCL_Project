"""Modèle patient -> maladies -> médicaments, construit autour du graphe TxGNN.

Pipeline (cf. diapo 5) :
  1. SignatureExtractor      : top-k gènes les plus atypiques de chaque patiente
  2. personalized_pagerank   : diffusion de ces gènes vers les nœuds "maladie"   (méthode 1)
  3. pseudo_disease_embedding: embedding 512-d d'une "pseudo-maladie"             (méthode 2)
  4. score_drugs             : score médicament = décodeur de type DistMult

Variante « ancrée » (optionnelle, anchor != 'none') : au lieu d'utiliser directement la
pseudo-maladie, on part d'un VRAI nœud maladie connu (ex. 'breast cancer') et on le déplace
selon l'écart propre à la patiente :
    h_patiente = unit(h_ancre) + lam * (pseudo - moyenne_cohorte) / norme_moyenne_écart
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

    def __init__(self, k: int = 100, mode: str = "abs", min_expr: float = 0.0):
        """min_expr : quantile (entre 0 et 1) de l'expression moyenne des gènes. Les gènes dont la
        moyenne est sous ce quantile ne peuvent pas entrer dans la signature (0 = aucun filtre).
        Raison : les gènes faiblement exprimés ont une distribution asymétrique (presque toujours
        au plancher, parfois un pic) qui leur donne des z-scores extrêmes chez quelques patientes."""
        assert mode in ("abs", "up", "down")
        assert 0.0 <= min_expr < 1.0
        self.k, self.mode, self.min_expr = k, mode, min_expr

    def fit(self, X: np.ndarray):
        _, self.mean_, self.std_ = zscore(X)
        self.keep_ = self.mean_ >= np.quantile(self.mean_, self.min_expr) if self.min_expr > 0 \
            else np.ones(X.shape[1], dtype=bool)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z, _, _ = zscore(X, self.mean_, self.std_)
        score = {"abs": np.abs(Z), "up": Z, "down": -Z}[self.mode]
        score = np.where(self.keep_, score, -np.inf)  # gènes filtrés : jamais sélectionnés
        return top_k_indices(score, self.k)  # (n_patients, k) indices de colonnes

    def weights(self, X: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """|z| de chaque gène sélectionné (même forme que idx) : son « poids » dans la signature."""
        Z, _, _ = zscore(X, self.mean_, self.std_)
        return np.abs(np.take_along_axis(Z, idx, axis=1))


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


DEGREE_MODES = ("none", "stationary", "null_z")


def _degree_mode(degree_correct) -> str:
    """Accepte l'ancien booléen (True -> 'stationary', False -> 'none') ou un nom de mode."""
    if isinstance(degree_correct, bool):
        return "stationary" if degree_correct else "none"
    assert degree_correct in DEGREE_MODES, f"degree_correct doit être dans {DEGREE_MODES}"
    return degree_correct


def personalized_pagerank(graph: PPRGraph, seed_nodes: list, alpha: float = 0.15,
                          n_iter: int = 40, batch: int = 64, degree_correct: bool | str = True,
                          seed_weights: list | None = None) -> np.ndarray:
    """Scores de chaque maladie pour chaque patiente. seed_nodes : liste d'arrays d'indices GLOBAUX.

    degree_correct=True / 'stationary' divise par la masse stationnaire (~degré) : le score devient
    un *enrichissement* et non plus le simple reflet de la connectivité (cf. diapo 6).
    'none' (ou False) renvoie la masse brute. 'null_z' se gère dans PatientToDrugModel
    (il faut un contrôle nul) : ici il revient à 'none'.
    seed_weights : liste (une par patiente) de poids positifs alignés sur seed_nodes. Le point de
    départ du PageRank est alors réparti selon ces poids au lieu d'être uniforme (None = uniforme).
    """
    degree_correct = _degree_mode(degree_correct) == "stationary"
    n_nodes = graph.A.shape[0]
    out = np.zeros((len(seed_nodes), len(graph.disease_local)), dtype=np.float32)
    for s in range(0, len(seed_nodes), batch):
        chunk = seed_nodes[s:s + batch]
        S = np.zeros((n_nodes, len(chunk)), dtype=np.float32)
        for j, nodes in enumerate(chunk):
            loc = graph.local_of[np.asarray(nodes)]
            w = np.ones(len(loc)) if seed_weights is None else np.asarray(seed_weights[s + j], dtype=float)
            ok = loc >= 0                     # gènes absents du graphe de diffusion : ignorés
            if ok.any():
                np.add.at(S[:, j], loc[ok], w[ok] / w[ok].sum())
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
# 3 bis. Pseudo-maladie ancrée sur un vrai nœud maladie (optionnel)
# --------------------------------------------------------------------------
ANCHOR_MODES = ("none", "breast", "subtype")
BREAST_NODE = "breast cancer"
# Sous-types PAM50 dont le nœud TxGNN donne des médicaments cohérents. Les autres retombent
# sur BREAST_NODE : dans TxGNN, 'luminal A' et 'luminal B' ont des embeddings identiques, et
# 'basal-like' classe le tamoxifène en tête (incohérent : les basal sont en général ER-).
SUBTYPE_NODES = {"Her2": "HER2 positive breast carcinoma"}


def find_disease(kg: KnowledgeGraph, name: str) -> int:
    """Indice global du nœud maladie de nom `name` (insensible à la casse)."""
    dis = kg.nodes_of_type(DISEASE)
    hit = dis[np.char.lower(kg.names(dis).astype(str)) == name.lower()]
    if len(hit) == 0:
        raise ValueError(f"Aucune maladie nommée '{name}' dans le graphe.")
    return int(hit[0])


def anchor_embeddings(kg: KnowledgeGraph, n: int, subtypes=None, anchor_node: str = BREAST_NODE,
                      subtype_nodes: dict | None = None) -> np.ndarray:
    """(n, dim) : embedding unitaire de l'ancre de chaque patiente.

    subtypes = None -> tout le monde a l'ancre `anchor_node`.
    Sinon, les patientes d'un sous-type présent dans `subtype_nodes` ont l'ancre de ce sous-type.
    """
    subtype_nodes = SUBTYPE_NODES if subtype_nodes is None else subtype_nodes
    A = np.tile(_unit(kg.embed([find_disease(kg, anchor_node)])[0]), (n, 1))
    if subtypes is not None:
        subtypes = np.asarray(subtypes)
        for st, name in subtype_nodes.items():
            mask = subtypes == st
            if mask.any():
                A[mask] = _unit(kg.embed([find_disease(kg, name)])[0])
    return A.astype(np.float32)


def anchored_pseudo(anchor: np.ndarray, pseudo: np.ndarray, center: np.ndarray, scale: float,
                    lam: float) -> np.ndarray:
    """unit(ancre) + lam * écart centré, l'écart étant ramené à une norme moyenne de 1.

    lam = 0 : classement de l'ancre seule (identique pour toutes les patientes d'une même ancre).
    lam = 1 : l'écart de la patiente pèse en moyenne autant que l'ancre.
    """
    return anchor + lam * (pseudo - center) / scale


# --------------------------------------------------------------------------
# Modèle complet
# --------------------------------------------------------------------------
class PatientToDrugModel:
    """Patiente -> signature -> maladies (PPR) -> pseudo-maladie -> médicaments.

    degree_correct :
      'none'       masse PPR brute (les hubs dominent)
      'stationary' divisée par la masse stationnaire (≈ degré)       [= True, ancien défaut]
      'null_z'     z-score de chaque maladie par rapport à des signatures
                   nulles « même degré » : (score - moyenne_nulle) / écart-type_nul.
                   Répond à : « cette maladie sort-elle plus que pour des gènes
                   au hasard de même connectivité ? »

    anchor (défaut 'none' = comportement d'origine, rien ne change) :
      'breast'     h = ancre 'breast cancer' + lam * écart centré de la patiente
      'subtype'    idem, mais l'ancre dépend du sous-type (cf. SUBTYPE_NODES) ;
                   il faut alors passer `subtypes` à predict()
    """

    def __init__(self, kg: KnowledgeGraph, graph: PPRGraph, col_nodes: np.ndarray, k: int = 100,
                 sig_mode: str = "abs", alpha: float = 0.15, top_n: int = 10,
                 degree_correct: bool | str = True, emb_mode: str = "mix", rel: np.ndarray | None = None,
                 n_null: int = 200, seed: int = 0, anchor: str = "none", lam: float = 0.5,
                 anchor_node: str = BREAST_NODE, subtype_nodes: dict | None = None, min_expr: float = 0.0,
                 seed_weight: str = "uniform"):
        self.kg, self.graph, self.col_nodes = kg, graph, np.asarray(col_nodes)
        self.extractor = SignatureExtractor(k, sig_mode, min_expr)
        self.alpha, self.top_n = alpha, top_n
        self.degree_mode = _degree_mode(degree_correct)
        self.emb_mode, self.rel = emb_mode, rel
        self.n_null, self.seed = n_null, seed
        assert anchor in ANCHOR_MODES, f"anchor doit être dans {ANCHOR_MODES}"
        self.anchor, self.lam = anchor, lam
        self.anchor_node, self.subtype_nodes = anchor_node, subtype_nodes
        assert seed_weight in ("uniform", "z"), "seed_weight doit être 'uniform' ou 'z'"
        self.seed_weight = seed_weight  # 'z' : chaque gène de départ pèse selon son |z| dans le PageRank

    def fit(self, X: np.ndarray, X_ref: np.ndarray | None = None):
        """X_ref : matrice de référence pour les z-scores (ex. tissu normal, même colonnes que X).

        Par défaut (None) la référence est la cohorte elle-même : on trouve ce qui distingue une
        patiente des AUTRES cancers du sein, pas ce qui distingue un cancer du sein d'un tissu sain.
        """
        self.extractor.fit(X if X_ref is None else X_ref)
        if self.degree_mode == "null_z":
            self._fit_null(X)
        if self.anchor != "none":
            self._fit_center(X)
        return self

    def _fit_center(self, X: np.ndarray):
        """Moyenne des pseudo-maladies de la cohorte (X) et norme moyenne de l'écart à cette moyenne."""
        seeds = self.seeds(X)
        base = pseudo_disease_embedding(self.kg, self.graph, seeds, self.disease_scores(seeds, self.seed_weights(X)),
                                        self.emb_mode, self.top_n)
        self.center_ = base.mean(axis=0)
        self.scale_ = float(np.linalg.norm(base - self.center_, axis=1).mean()) + 1e-12

    def _fit_null(self, X: np.ndarray):
        from analysis import make_null_seeds  # import local : évite un import circulaire
        rng = np.random.default_rng(self.seed)
        real = self.seeds(X)
        pick = rng.choice(len(real), min(self.n_null, len(real)), replace=False)
        pool = self.col_nodes[self.extractor.keep_]  # mêmes gènes autorisés que la vraie signature
        gdeg = self.graph.degree[self.graph.local_of[pool]]
        null = make_null_seeds("degree_matched", [real[i] for i in pick], pool, gdeg, seed=self.seed)
        w = self.seed_weights(X)
        raw = personalized_pagerank(self.graph, null, self.alpha, degree_correct="none",
                                    seed_weights=None if w is None else [w[i] for i in pick])
        self.null_mean_ = raw.mean(axis=0)
        self.null_std_ = raw.std(axis=0) + 1e-12

    def seeds(self, X: np.ndarray) -> list:
        """Signature de chaque patiente, sous forme d'indices globaux de nœuds."""
        return [self.col_nodes[row] for row in self.extractor.transform(X)]

    def seed_weights(self, X: np.ndarray) -> list | None:
        """Poids |z| des gènes de chaque signature (None si seed_weight == 'uniform')."""
        if self.seed_weight == "uniform":
            return None
        return list(self.extractor.weights(X, self.extractor.transform(X)))

    def disease_scores(self, seeds: list, weights: list | None = None) -> np.ndarray:
        if self.degree_mode == "null_z":
            raw = personalized_pagerank(self.graph, seeds, self.alpha, degree_correct="none", seed_weights=weights)
            return (raw - self.null_mean_) / self.null_std_
        return personalized_pagerank(self.graph, seeds, self.alpha, degree_correct=self.degree_mode,
                                     seed_weights=weights)

    def predict(self, X: np.ndarray, seeds: list | None = None, subtypes=None) -> dict:
        """subtypes : un sous-type par patiente, utilisé seulement si anchor == 'subtype'."""
        seeds = self.seeds(X) if seeds is None else seeds
        # Contrôles (seeds fournis) : mêmes poids que la vraie signature, posés sur d'autres gènes
        dis = self.disease_scores(seeds, self.seed_weights(X))
        pseudo = pseudo_disease_embedding(self.kg, self.graph, seeds, dis, self.emb_mode, self.top_n)
        if self.anchor != "none":
            if self.anchor == "subtype" and subtypes is None:
                raise ValueError("anchor='subtype' : passer `subtypes` à predict().")
            A = anchor_embeddings(self.kg, len(seeds), subtypes if self.anchor == "subtype" else None,
                                  self.anchor_node, self.subtype_nodes)
            pseudo = anchored_pseudo(A, pseudo, self.center_, self.scale_, self.lam)
        drugs, drug_nodes = score_drugs(self.kg, pseudo, self.rel)
        return {"seeds": seeds, "disease_scores": dis, "pseudo": pseudo,
                "drug_scores": drugs, "drug_nodes": drug_nodes}

# ==========================================================================
# AMÉLIORATIONS (ajout) : classe dérivée, la classe d'origine n'est pas modifiée
# ==========================================================================
DRUG_CORRECT_MODES = ("none", "null_z")


class ImprovedPatientToDrugModel(PatientToDrugModel):
    """PatientToDrugModel + trois options (défauts = comportement d'origine) :

    X_ref              référence FIXE des z-scores (ex. tissu normal). Utilisée par fit() quand on
                       ne lui en passe pas, donc aussi dans cross_validation.cross_validate.
    min_disease_genes  les maladies reliées à moins de n gènes ne peuvent plus être en tête
                       (après correction de degré, 1 gène touché suffit à propulser une maladie de degré 1).
    drug_correct       'null_z' : score de chaque médicament z-scoré contre de VRAIES maladies tirées au
                       hasard -> retire les médicaments « hubs » qui sortent haut pour n'importe quelle maladie.
    (sig_mode et alpha existent déjà dans PatientToDrugModel.)
    """

    def __init__(self, *args, X_ref: np.ndarray | None = None, min_disease_genes: int = 0,
                 drug_correct: str = "none", n_drug_null: int = 2000, **kwargs):
        super().__init__(*args, **kwargs)
        assert drug_correct in DRUG_CORRECT_MODES, f"drug_correct doit être dans {DRUG_CORRECT_MODES}"
        self.X_ref, self.min_disease_genes = X_ref, min_disease_genes
        self.drug_correct, self.n_drug_null = drug_correct, n_drug_null

    def fit(self, X: np.ndarray, X_ref: np.ndarray | None = None):
        # Avant super().fit : _fit_null / _fit_center appellent déjà disease_scores (donc le masque)
        self.disease_ok_ = self.graph.degree[self.graph.disease_local] >= self.min_disease_genes
        if self.drug_correct == "null_z":
            self._fit_drug_null()
        return super().fit(X, self.X_ref if X_ref is None else X_ref)

    def _fit_drug_null(self):
        rng = np.random.default_rng(self.seed)
        dis = self.graph.disease_nodes
        pick = rng.choice(dis, min(self.n_drug_null, len(dis)), replace=False)
        S, _ = score_drugs(self.kg, _unit(self.kg.embed(pick)), self.rel)
        self.drug_mean_ = S.mean(axis=0)
        self.drug_std_ = S.std(axis=0) + 1e-12

    def disease_scores(self, seeds: list, weights: list | None = None) -> np.ndarray:
        dis = super().disease_scores(seeds, weights)
        ok = getattr(self, "disease_ok_", None)
        if ok is None or ok.all():
            return dis
        # maladies exclues : ramenées au minimum de la ligne, donc jamais en tête
        return np.where(ok[None, :], dis, dis.min(axis=1, keepdims=True))

    def predict(self, X: np.ndarray, seeds: list | None = None, subtypes=None) -> dict:
        out = super().predict(X, seeds=seeds, subtypes=subtypes)
        if self.drug_correct == "null_z":
            out["drug_scores"] = (out["drug_scores"] - self.drug_mean_) / self.drug_std_
        return out