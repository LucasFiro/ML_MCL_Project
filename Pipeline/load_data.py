"""
###########################################################################
Reading of the raw files: TxGNN graph, TCGA-BRCA omics and normal tissue.

Nothing is transformed here, modification on data are made in clean_data.py
###########################################################################
"""
from __future__ import annotations

import copy
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

PAM50 = "paper_BRCA_Subtype_PAM50"
GENE, DISEASE, DRUG = "gene/protein", "disease", "drug"


###################################################
#------------ Knowledge graph --------------------#
###################################################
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
    - drug_pool (type:numpy.ndarray or None): If set, the only drugs returned by nodes_of_type (see restrict_drugs)
    ---
    Output:
    - None
    """
    nodes: pd.DataFrame            # index = node_index ; node_id, node_type, node_name, type_idx
    edges: pd.DataFrame            # relation, x_index, y_index (GLOBAL indices)
    emb: dict                      # node type -> array (n_type, dim)
    w_rels: np.ndarray | None = None
    drug_pool: np.ndarray | None = None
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
        idx = sub.index.to_numpy()
        pool = getattr(self, "drug_pool", None)
        return idx[np.isin(idx, pool)] if node_type == DRUG and pool is not None else idx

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
        assert len(types) == 1, f"embed() expects a single node type, got {types}"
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


def restrict_drugs(kg: KnowledgeGraph, pool: str = "indicated",
                   relations=("indication",)) -> KnowledgeGraph:
    """
    Drug pool option: 'all' (every drug of the graph, as before) or 'indicated' (only the drugs with
    at least one known indication). Every function that lists the drugs (score_drugs, reference
    drugs, controls...) then ranks the drugs among this pool only. The original graph is unchanged.
    ---
    Input:
    - kg (type:KnowledgeGraph): Knowledge graph
    - pool (type:str): 'all' or 'indicated'
    - relations (type:tuple): Edge types that count as a known indication
    ---
    Output:
    - kg_pool(type:KnowledgeGraph): Same graph, drugs restricted to the pool ('all': kg itself)
    """
    assert pool in ("all", "indicated"), "pool must be 'all' or 'indicated'"
    if pool == "all":
        return kg
    e = kg.edges[kg.edges["relation"].isin(relations)]
    linked = np.union1d(e["x_index"].to_numpy(), e["y_index"].to_numpy())
    new = copy.copy(kg)                       # shallow copy: the tables are shared, not duplicated
    new.drug_pool = np.intersect1d(kg.nodes_of_type(DRUG), linked)
    print(f"drug pool '{pool}': {len(new.drug_pool)} / {len(kg.nodes_of_type(DRUG))} drugs")
    return new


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
        print(f"⚠️ {miss:.1%} of the nodes without type_idx: check the format of the identifiers.")

    import torch  # late import: heavy library
    raw = load_pkl(d / "node_emb.pkl")
    emb = {k: (v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)) for k, v in raw.items()}
    ckpt = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
    w_rels = ckpt["w_rels"].numpy() if "w_rels" in ckpt else None
    return KnowledgeGraph(nodes, edges, emb, w_rels)


###################################################
#------------ TCGA-BRCA omics --------------------#
###################################################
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
            print(f"⚠️ {path} not found: no normal tissue for '{n}'")
            continue
        d = load_pkl(path)
        out[n] = {"expr": d["expr"], "meta": d["meta"]}
        print(f"✔ normal_{n:<16} expr={d['expr'].shape}")
    return out

