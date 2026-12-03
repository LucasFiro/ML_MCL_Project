"""Chargement des données : TCGA-BRCA, graphe TxGNN, et un jeu synthétique pour tester."""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from tools import (collapse_duplicate_columns, make_rng, protein_to_symbol,
                   strip_ensembl_version)

PAM50 = "paper_BRCA_Subtype_PAM50"
GENE, DISEASE, DRUG = "gene/protein", "disease", "drug"


# ==========================================================================
# Graphe de connaissances
# ==========================================================================
@dataclass
class KnowledgeGraph:
    nodes: pd.DataFrame            # index = node_index ; node_id, node_type, node_name, type_idx
    edges: pd.DataFrame            # relation, x_index, y_index (indices GLOBAUX)
    emb: dict                      # type de nœud -> array (n_type, dim)
    w_rels: np.ndarray | None = None
    node_type: np.ndarray = field(init=False)

    def __post_init__(self):
        self.nodes = self.nodes.sort_index()
        self.node_type = self.nodes["node_type"].to_numpy()

    def nodes_of_type(self, node_type: str) -> np.ndarray:
        """Indices globaux des nœuds d'un type (ceux qui ont un embedding)."""
        sub = self.nodes[(self.nodes["node_type"] == node_type) & self.nodes["type_idx"].notna()]
        return sub.index.to_numpy()

    def embed(self, node_idx: np.ndarray) -> np.ndarray:
        """Embeddings de nœuds d'un MÊME type, donnés par leurs indices globaux."""
        node_idx = np.asarray(node_idx)
        types = np.unique(self.node_type[node_idx])
        assert len(types) == 1, f"embed() attend un seul type de nœud, reçu {types}"
        t_idx = self.nodes.loc[node_idx, "type_idx"].to_numpy().astype(int)
        return self.emb[types[0]][t_idx]

    def names(self, node_idx) -> np.ndarray:
        return self.nodes.loc[np.asarray(node_idx), "node_name"].to_numpy()

    def gene_lookup(self) -> pd.Series:
        """symbole -> indice global (gènes ayant un embedding)."""
        g = self.nodes.loc[self.nodes_of_type(GENE)]
        s = pd.Series(g.index.to_numpy(), index=g["node_name"].to_numpy())
        return s[~s.index.duplicated()]


def _norm_id(s: pd.Series) -> pd.Series:
    return s.astype(str).str.replace(r"\.0$", "", regex=True)


def load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_kg(txgnn_dir) -> KnowledgeGraph:
    """Charge node.csv / edges.csv / kg_directed.csv / node_emb.pkl / model.pt (w_rels)."""
    d = Path(txgnn_dir)
    nodes = pd.read_csv(d / "node.csv", sep="\t", dtype={"node_id": str}).set_index("node_index")
    nodes["node_id"] = _norm_id(nodes["node_id"])
    edges = pd.read_csv(d / "edges.csv", usecols=["relation", "x_index", "y_index"])

    # kg_directed.csv donne l'indice DANS le type (x_idx / y_idx) = ligne de node_emb[type].
    kgd = pd.read_csv(d / "kg_directed.csv", dtype={"x_id": str, "y_id": str}, low_memory=False,
                      usecols=["x_type", "x_id", "x_idx", "y_type", "y_id", "y_idx"])
    cols = ["node_type", "node_id", "type_idx"]
    ids = pd.concat([kgd[["x_type", "x_id", "x_idx"]].set_axis(cols, axis=1),
                     kgd[["y_type", "y_id", "y_idx"]].set_axis(cols, axis=1)])
    ids["node_id"] = _norm_id(ids["node_id"])
    ids = ids.drop_duplicates(["node_type", "node_id"])
    nodes = nodes.reset_index().merge(ids, on=["node_type", "node_id"], how="left").set_index("node_index")
    miss = nodes["type_idx"].isna().mean()
    if miss > 0.01:
        print(f"⚠️ {miss:.1%} des nœuds sans type_idx : vérifier le format des identifiants.")

    import torch  # import tardif : lourd
    raw = load_pkl(d / "node_emb.pkl")
    emb = {k: (v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)) for k, v in raw.items()}
    ckpt = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
    w_rels = ckpt["w_rels"].numpy() if "w_rels" in ckpt else None
    return KnowledgeGraph(nodes, edges, emb, w_rels)


# ==========================================================================
# Données TCGA-BRCA
# ==========================================================================
def load_omics(brca_dir, names=("transcriptomics",)) -> dict:
    """Retourne {nom: {'expr': DataFrame, 'meta': DataFrame}}."""
    out = {}
    for n in names:
        d = load_pkl(Path(brca_dir) / f"{n}.pkl")
        out[n] = {"expr": d["expr"], "meta": d["meta"]}
        print(f"✔ {n:<16} expr={d['expr'].shape}")
    return out


def ensembl_to_symbol(ensembl_ids, cache=None, mapping_csv=None) -> pd.Series:
    """Table Ensembl (sans version) -> symbole. Via un CSV (colonnes ensembl,symbol) ou mygene."""
    if mapping_csv:
        return pd.read_csv(mapping_csv).set_index("ensembl")["symbol"]
    if cache and Path(cache).exists():
        return pd.read_csv(cache, index_col=0)["symbol"]
    import mygene  # pip install mygene
    mg = mygene.MyGeneInfo()
    res = mg.querymany(list(pd.Index(ensembl_ids).unique()), scopes="ensembl.gene",
                       fields="symbol", species="human", as_dataframe=True)
    res = res[~res.index.duplicated()]
    s = res["symbol"].dropna()
    s.index.name, s.name = "ensembl", "symbol"
    if cache:
        s.to_frame().to_csv(cache)
    return s


def to_gene_matrix(name: str, expr: pd.DataFrame, mapping: pd.Series | None) -> pd.DataFrame:
    """Matrice patients x symboles de gènes, à partir d'une omique."""
    if name == "transcriptomics":
        ens = strip_ensembl_version(expr.columns)
        symbols = pd.Series(ens).map(mapping).to_numpy()
        G = expr.copy()
        G.columns = symbols
        G = G.loc[:, G.columns.notna()]
    elif name == "proteomics":
        G = expr.copy()
        G.columns = [protein_to_symbol(c) for c in expr.columns]
    else:
        raise NotImplementedError(
            f"'{name}' : il faut d'abord annoter les sondes CpG -> gènes (manifeste Illumina 450K).")
    return collapse_duplicate_columns(G)


def build_gene_matrix(omics: dict, mapping: pd.Series | None = None):
    """Fusionne les omiques demandées (patients communs) en une matrice patients x gènes."""
    patients = sorted(set.intersection(*[set(o["expr"].index) for o in omics.values()]))
    mats = []
    for name, o in omics.items():
        G = to_gene_matrix(name, o["expr"].loc[patients], mapping)
        if len(omics) > 1:  # échelles différentes entre omiques -> on standardise
            G = (G - G.mean()) / G.std().replace(0, 1)
        mats.append(G)
    X = collapse_duplicate_columns(pd.concat(mats, axis=1))
    meta = next(iter(omics.values()))["meta"].loc[patients]
    print(f"Matrice gènes : {X.shape[0]} patients x {X.shape[1]} gènes")
    return X, meta


def align_to_kg(X: pd.DataFrame, kg: KnowledgeGraph):
    """Garde les gènes présents dans le KG. Retourne (X filtrée, indice global du nœud de chaque colonne)."""
    lookup = kg.gene_lookup()
    keep = [c for c in X.columns if c in lookup.index]
    print(f"Gènes retrouvés dans le KG : {len(keep)} / {X.shape[1]}")
    return X[keep], lookup.loc[keep].to_numpy()


# ==========================================================================
# Jeu synthétique (pour tester toute la chaîne sans les vraies données)
# ==========================================================================
def make_synthetic(n_patients=200, n_genes=600, dim=32, seed=0):
    """Mini KG + patients dont l'expression porte un signal par sous-type."""
    rng = make_rng(seed)
    subtypes = ["LumA", "LumB", "Basal", "Her2", "Normal"]
    n_mod, mod_size = len(subtypes), 80
    gene_mod = np.full(n_genes, -1)
    for m in range(n_mod):
        gene_mod[m * mod_size:(m + 1) * mod_size] = m

    # --- nœuds -----------------------------------------------------------
    n_dis_per, n_dis_bg, n_drug_per, n_drug_bg = 4, 40, 2, 20
    n_dis = n_mod * n_dis_per + n_dis_bg
    n_drug = n_mod * n_drug_per + n_drug_bg
    rows = []
    for i in range(n_genes):
        rows.append((GENE, f"{i}", f"GENE{i}", i))
    for i in range(n_dis):
        rows.append((DISEASE, f"D{i}", f"disease_{subtypes[i // n_dis_per]}_{i}" if i < n_mod * n_dis_per
                     else f"disease_bg_{i}", i))
    drug_names = []
    for i in range(n_drug):
        nm = f"Drug_{subtypes[i // n_drug_per]}_{i}" if i < n_mod * n_drug_per else f"Drug_bg_{i}"
        drug_names.append(nm)
        rows.append((DRUG, f"DB{i}", nm, i))
    nodes = pd.DataFrame(rows, columns=["node_type", "node_id", "node_name", "type_idx"])
    nodes.index.name = "node_index"
    g0, d0, r0 = 0, n_genes, n_genes + n_dis   # décalages globaux

    # --- arêtes ------------------------------------------------------------
    edges = []
    same = gene_mod[:, None] == gene_mod[None, :]
    p = np.where(same & (gene_mod[:, None] >= 0), 0.08, 0.004)
    ii, jj = np.where(np.triu(rng.random((n_genes, n_genes)) < p, 1))
    edges += [("protein_protein", a, b) for a, b in zip(ii, jj)]
    for i in range(n_dis):
        if i < n_mod * n_dis_per:
            pool = np.where(gene_mod == i // n_dis_per)[0]
        else:
            pool = np.arange(n_genes)
        for g in rng.choice(pool, int(rng.integers(10, 35)), replace=False):
            edges.append(("disease_protein", d0 + i, g))
        for i in range(n_mod * n_drug_per):  # indications : médicament d'un sous-type -> ses maladies
            m = i // n_drug_per
            for j in range(m * n_dis_per, (m + 1) * n_dis_per):
                edges.append(("indication", r0 + i, d0 + j))
    edges = pd.DataFrame(edges, columns=["relation", "x_index", "y_index"])
    edges = pd.concat([edges, edges.rename(columns={"x_index": "y_index", "y_index": "x_index"})],
                      ignore_index=True)

    # --- embeddings --------------------------------------------------------
    centers = rng.normal(size=(n_mod, dim))
    gene_emb = rng.normal(scale=0.3, size=(n_genes, dim))
    for m in range(n_mod):
        gene_emb[gene_mod == m] += centers[m]
    dis_emb = np.zeros((n_dis, dim))
    for i in range(n_dis):
        linked = edges[(edges.relation == "disease_protein") & (edges.x_index == d0 + i)]["y_index"].to_numpy()
        dis_emb[i] = gene_emb[linked].mean(0) + rng.normal(scale=0.1, size=dim)
    drug_emb = rng.normal(scale=0.5, size=(n_drug, dim))
    for i in range(n_mod * n_drug_per):
        drug_emb[i] += centers[i // n_drug_per]
    emb = {GENE: gene_emb.astype(np.float32), DISEASE: dis_emb.astype(np.float32),
           DRUG: drug_emb.astype(np.float32)}
    w_rels = rng.normal(size=(6, dim)).astype(np.float32)   # faux décodeur : la ligne 3 = "indication"
    w_rels[3] = 1.0
    kg = KnowledgeGraph(nodes, edges, emb, w_rels)
    
    # --- patients ------------------------------------------------------------
    labels = rng.choice(subtypes, n_patients, p=[.45, .2, .17, .1, .08])
    X = rng.normal(size=(n_patients, n_genes))
    for m, st in enumerate(subtypes):
        X[np.ix_(labels == st, gene_mod == m)] += 1.2
    idx = [f"P{i:04d}" for i in range(n_patients)]
    X = pd.DataFrame(X, index=idx, columns=[f"GENE{i}" for i in range(n_genes)])
    meta = pd.DataFrame({PAM50: labels}, index=idx)
    expected = {st: [n for n in drug_names if f"_{st}_" in n] for st in subtypes}
    return X, meta, kg, expected

# ==========================================================================
# AMÉLIORATIONS (ajout) : repérer le tissu normal
# ==========================================================================
def sample_kind(index, meta: pd.DataFrame | None = None) -> np.ndarray:
    """'tumor' / 'normal' / 'unknown' pour chaque échantillon.

    Cherche d'abord une colonne de métadonnées TCGA (shortLetterCode, sample_type, definition),
    sinon lit le code échantillon du barcode (TCGA-XX-XXXX-<01..09 = tumeur, 10..19 = normal>)."""
    index = pd.Index(index).astype(str)
    if meta is not None:
        for col in ("shortLetterCode", "sample_type", "definition"):
            if col in meta.columns:
                v = meta.reindex(index)[col].astype(str).str.lower().str.strip()
                is_norm = v.str.contains("normal") | v.isin(["nt", "nb"])
                unknown = v.isin(["nan", "none", ""])
                return np.where(is_norm, "normal", np.where(unknown, "unknown", "tumor"))
    code = pd.to_numeric(index.str.extract(r"^TCGA-\w{2}-\w{4}-(\d{2})")[0], errors="coerce")
    return np.where(code.between(10, 19), "normal", np.where(code.between(1, 9), "tumor", "unknown"))


def make_synthetic_with_normals(n_normals: int = 40, seed: int = 1):
    """make_synthetic() + des échantillons de tissu normal (pour tester --zref normal).

    Comme dans TCGAbiolinks, ils portent le PAM50 d'une patiente (colonne sample_type pour les repérer).
    Les tumeurs sont identiques à make_synthetic()."""
    X, meta, kg, expected = make_synthetic()
    rng = make_rng(seed)
    module_genes = np.arange(5 * 80)  # gènes des modules de sous-type dans make_synthetic
    Xn = rng.normal(size=(n_normals, X.shape[1]))
    Xn[:, module_genes] -= 0.6
    nidx = [f"N{i:04d}" for i in range(n_normals)]
    X = pd.concat([X, pd.DataFrame(Xn, index=nidx, columns=X.columns)])
    meta = meta.assign(sample_type="Primary Tumor")
    meta = pd.concat([meta, pd.DataFrame({PAM50: rng.choice(meta[PAM50].to_numpy(), n_normals),
                                          "sample_type": "Solid Tissue Normal"}, index=nidx)])
    return X, meta, kg, expected