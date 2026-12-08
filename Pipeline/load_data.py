"""
Reading of the raw files: TxGNN graph, TCGA-BRCA omics, and a synthetic dataset for tests.

Nothing is transformed here (no z-score, no identifier conversion): that is the job of
clean_data.py.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from tools import make_rng

PAM50 = "paper_BRCA_Subtype_PAM50"
GENE, DISEASE, DRUG = "gene/protein", "disease", "drug"


#############################
#------------ Knowledge graph --------------------#
#############################
@dataclass
class KnowledgeGraph:
    """
    TxGNN knowledge graph: nodes, edges, node embeddings and decoder relation vectors.
    ---
    Input:
    - nodes (type:pandas.DataFrame): Nodes indexed by node_index (node_id, node_type, node_name, type_idx)
    - edges (type:pandas.DataFrame): Edges with relation, x_index, y_index (GLOBAL indices)
    - emb (type:dict): Node type -> embedding array (n_type x dim)
    - w_rels (type:numpy.ndarray or None): One decoder vector per relation type
    ---
    Output:
    - None
    """
    nodes: pd.DataFrame            # index = node_index ; node_id, node_type, node_name, type_idx
    edges: pd.DataFrame            # relation, x_index, y_index (GLOBAL indices)
    emb: dict                      # node type -> array (n_type, dim)
    w_rels: np.ndarray | None = None
    node_type: np.ndarray = field(init=False)

    def __post_init__(self):
        """
        Sort the nodes by index and cache the node types as an array.
        ---
        Input:
        - None
        ---
        Output:
        - None
        """
        self.nodes = self.nodes.sort_index()
        self.node_type = self.nodes["node_type"].to_numpy()

    def nodes_of_type(self, node_type: str) -> np.ndarray:
        """
        Global indices of the nodes of one type (only those with an embedding).
        ---
        Input:
        - node_type (type:str): Node type, e.g. 'disease'
        ---
        Output:
        - idx(type:numpy.ndarray): Global node indices
        """
        sub = self.nodes[(self.nodes["node_type"] == node_type) & self.nodes["type_idx"].notna()]
        return sub.index.to_numpy()

    def embed(self, node_idx: np.ndarray) -> np.ndarray:
        """
        Embeddings of nodes of a SINGLE type, given by their global indices.
        ---
        Input:
        - node_idx (type:numpy.ndarray): Global node indices (all of the same type)
        ---
        Output:
        - emb(type:numpy.ndarray): Matrix (n_nodes x dim) of embeddings
        """
        node_idx = np.asarray(node_idx)
        types = np.unique(self.node_type[node_idx])
        assert len(types) == 1, f"embed() attend un seul type de nœud, reçu {types}"
        t_idx = self.nodes.loc[node_idx, "type_idx"].to_numpy().astype(int)
        return self.emb[types[0]][t_idx]

    def names(self, node_idx) -> np.ndarray:
        """
        Names of nodes given by their global indices.
        ---
        Input:
        - node_idx (type:array-like): Global node indices
        ---
        Output:
        - names(type:numpy.ndarray): Node names
        """
        return self.nodes.loc[np.asarray(node_idx), "node_name"].to_numpy()

    def gene_lookup(self) -> pd.Series:
        """
        Lookup table from gene symbol to global node index (genes with an embedding).
        ---
        Input:
        - None
        ---
        Output:
        - lookup(type:pandas.Series): Gene symbol -> global node index
        """
        g = self.nodes.loc[self.nodes_of_type(GENE)]
        s = pd.Series(g.index.to_numpy(), index=g["node_name"].to_numpy())
        return s[~s.index.duplicated()]


def _norm_id(s: pd.Series) -> pd.Series:
    """
    Turn identifiers into strings and drop a trailing '.0' (ids read as floats).
    ---
    Input:
    - s (type:pandas.Series): Identifiers
    ---
    Output:
    - s_norm(type:pandas.Series): Cleaned identifiers
    """
    return s.astype(str).str.replace(r"\.0$", "", regex=True)


def load_pkl(path):
    """
    Load a pickle file.
    ---
    Input:
    - path (type:pathlib.Path or str): Path to the pickle file
    ---
    Output:
    - obj(type:object): The unpickled object
    """
    with open(path, "rb") as f:
        return pickle.load(f)


def load_kg(txgnn_dir) -> KnowledgeGraph:
    """
    Load the TxGNN graph: node.csv, edges.csv, kg_directed.csv, node_emb.pkl and model.pt (w_rels).
    ---
    Input:
    - txgnn_dir (type:pathlib.Path or str): Folder containing the TxGNN files
    ---
    Output:
    - kg(type:KnowledgeGraph): The loaded knowledge graph
    """
    d = Path(txgnn_dir)
    nodes = pd.read_csv(d / "node.csv", sep="\t", dtype={"node_id": str}).set_index("node_index")
    nodes["node_id"] = _norm_id(nodes["node_id"])
    edges = pd.read_csv(d / "edges.csv", usecols=["relation", "x_index", "y_index"])

    # kg_directed.csv gives the index WITHIN the type (x_idx / y_idx) = row of node_emb[type].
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

    import torch  # late import: heavy library
    raw = load_pkl(d / "node_emb.pkl")
    emb = {k: (v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)) for k, v in raw.items()}
    ckpt = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
    w_rels = ckpt["w_rels"].numpy() if "w_rels" in ckpt else None
    return KnowledgeGraph(nodes, edges, emb, w_rels)


#############################
#------------ TCGA-BRCA omics --------------------#
#############################
def load_omics(brca_dir, names=("transcriptomics",)) -> dict:
    """
    Load the requested TCGA-BRCA omics pickles.
    ---
    Input:
    - brca_dir (type:pathlib.Path or str): Folder containing <omics>.pkl
    - names (type:tuple): Omics names, e.g. ('transcriptomics',)
    ---
    Output:
    - omics(type:dict): Omics name -> {'expr': DataFrame, 'meta': DataFrame}
    """
    out = {}
    for n in names:
        d = load_pkl(Path(brca_dir) / f"{n}.pkl")
        out[n] = {"expr": d["expr"], "meta": d["meta"]}
        print(f"✔ {n:<16} expr={d['expr'].shape}")
    return out


def load_normals(data_dir, names=("transcriptomics",)) -> dict:
    """
    Load the healthy (normal tissue) omics pickles: <data_dir>/normal_<omics>.pkl.
    Same format as load_omics (expr = samples x features, indexed by patient barcode).
    Omics without a normal file are skipped.
    ---
    Input:
    - data_dir (type:pathlib.Path or str): Folder containing normal_<omics>.pkl (e.g. ../Data)
    - names (type:tuple): Omics names, e.g. ('transcriptomics',)
    ---
    Output:
    - normals(type:dict): Omics name -> {'expr': DataFrame, 'meta': DataFrame}
    """
    out = {}
    for n in names:
        path = Path(data_dir) / f"normal_{n}.pkl"
        if not path.exists():
            print(f"⚠️ {path} absent : pas de tissu normal pour '{n}'")
            continue
        d = load_pkl(path)
        out[n] = {"expr": d["expr"], "meta": d["meta"]}
        print(f"✔ normal_{n:<16} expr={d['expr'].shape}")
    return out


#############################
#------------ Synthetic dataset (tests the whole chain without real data) --------------------#
#############################
SYN_SUBTYPES = ["LumA", "LumB", "Basal", "Her2", "Normal"]


def make_synthetic(n_patients=200, n_genes=600, dim=32, seed=0):
    """
    Build a small fake graph and patients whose expression carries a signal per subtype.
    ---
    Input:
    - n_patients (type:int): Number of patients
    - n_genes (type:int): Number of genes
    - dim (type:int): Embedding dimension
    - seed (type:int): Random seed
    ---
    Output:
    - X(type:pandas.DataFrame): Expression matrix (patients x genes)
    - meta(type:pandas.DataFrame): Metadata with the PAM50 subtype
    - kg(type:KnowledgeGraph): Fake knowledge graph
    - expected(type:dict): Subtype -> names of the drugs expected for it
    """
    rng = make_rng(seed)
    subtypes = SYN_SUBTYPES
    n_mod, mod_size = len(subtypes), 80
    gene_mod = np.full(n_genes, -1)
    for m in range(n_mod):
        gene_mod[m * mod_size:(m + 1) * mod_size] = m

    #############################
    #------------ Nodes --------------------#
    #############################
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
    d0, r0 = n_genes, n_genes + n_dis   # global offsets (diseases, drugs)

    #############################
    #------------ Edges --------------------#
    #############################
    edges = []
    same = gene_mod[:, None] == gene_mod[None, :]
    p = np.where(same & (gene_mod[:, None] >= 0), 0.08, 0.004)
    ii, jj = np.where(np.triu(rng.random((n_genes, n_genes)) < p, 1))
    edges += [("protein_protein", a, b) for a, b in zip(ii, jj)]
    for i in range(n_dis):
        pool = np.where(gene_mod == i // n_dis_per)[0] if i < n_mod * n_dis_per else np.arange(n_genes)
        for g in rng.choice(pool, int(rng.integers(10, 35)), replace=False):
            edges.append(("disease_protein", d0 + i, g))
    for i in range(n_mod * n_drug_per):  # indications: drug of a subtype -> its diseases
        m = i // n_drug_per
        for j in range(m * n_dis_per, (m + 1) * n_dis_per):
            edges.append(("indication", r0 + i, d0 + j))
    edges = pd.DataFrame(edges, columns=["relation", "x_index", "y_index"])
    edges = pd.concat([edges, edges.rename(columns={"x_index": "y_index", "y_index": "x_index"})],
                      ignore_index=True)

    #############################
    #------------ Embeddings --------------------#
    #############################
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
    w_rels = rng.normal(size=(6, dim)).astype(np.float32)   # fake decoder: row 3 = "indication"
    w_rels[3] = 1.0
    kg = KnowledgeGraph(nodes, edges, emb, w_rels)

    #############################
    #------------ Patients --------------------#
    #############################
    labels = rng.choice(subtypes, n_patients, p=[.45, .2, .17, .1, .08])
    X = rng.normal(size=(n_patients, n_genes))
    for m, st in enumerate(subtypes):
        X[np.ix_(labels == st, gene_mod == m)] += 1.2
    idx = [f"P{i:04d}" for i in range(n_patients)]
    X = pd.DataFrame(X, index=idx, columns=[f"GENE{i}" for i in range(n_genes)])
    meta = pd.DataFrame({PAM50: labels}, index=idx)
    expected = {st: [n for n in drug_names if f"_{st}_" in n] for st in subtypes}
    return X, meta, kg, expected


def make_synthetic_with_normals(n_normals: int = 40, seed: int = 1):
    """
    make_synthetic() plus normal tissue samples, to test the normal-tissue reference.
    As in TCGAbiolinks, the normal samples carry the PAM50 label of a patient.
    ---
    Input:
    - n_normals (type:int): Number of normal tissue samples
    - seed (type:int): Random seed for the normal samples
    ---
    Output:
    - X(type:pandas.DataFrame): Expression matrix (tumours then normal samples)
    - meta(type:pandas.DataFrame): Metadata with PAM50 and sample_type
    - kg(type:KnowledgeGraph): Fake knowledge graph
    - expected(type:dict): Subtype -> names of the drugs expected for it
    """
    X, meta, kg, expected = make_synthetic()
    rng = make_rng(seed)
    module_genes = np.arange(5 * 80)  # genes of the subtype modules in make_synthetic
    Xn = rng.normal(size=(n_normals, X.shape[1]))
    Xn[:, module_genes] -= 0.6
    nidx = [f"N{i:04d}" for i in range(n_normals)]
    X = pd.concat([X, pd.DataFrame(Xn, index=nidx, columns=X.columns)])
    meta = meta.assign(sample_type="Primary Tumor")
    meta = pd.concat([meta, pd.DataFrame({PAM50: rng.choice(meta[PAM50].to_numpy(), n_normals),
                                          "sample_type": "Solid Tissue Normal"}, index=nidx)])
    return X, meta, kg, expected
