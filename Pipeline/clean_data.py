"""
Data preparation: from the raw files to the patients x genes matrix aligned on the graph.

    Ensembl / protein ids  -> gene symbols              (ensembl_to_symbol, protein_to_symbol)
    one or several omics   -> patients x genes matrix   (build_gene_matrix)
    genes absent from graph -> removed                  (align_to_kg)
    tumour / normal tissue -> detected                  (sample_kind)
    all of the above       -> X, subtypes, graph        (load_inputs: entry point)
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from load_data import (PAM50, KnowledgeGraph, load_kg, load_normals, load_omics, make_synthetic,
                       make_synthetic_with_normals)


#############################
#------------ Gene identifiers --------------------#
#############################
def strip_ensembl_version(ids) -> pd.Index:
    """
    Remove the version suffix of Ensembl ids ('ENSG00000000003.15' -> 'ENSG00000000003').
    ---
    Input:
    - ids (type:array-like): Ensembl identifiers
    ---
    Output:
    - ids_clean(type:pandas.Index): Identifiers without version
    """
    return pd.Index(ids).str.replace(r"\.\d+$", "", regex=True)


# Common aliases of proteomics assay labels -> HGNC symbol.
# NOT exhaustive: complete it by looking at the unrecognised labels.
PROTEIN_ALIASES = {
    "4EBP1": "EIF4EBP1", "1433BETA": "YWHAB", "1433EPSILON": "YWHAE",
    "1433ZETA": "YWHAZ", "ACC1": "ACACA", "BETACATENIN": "CTNNB1",
    "CMET": "MET", "CMYC": "MYC", "CRAF": "RAF1", "ERALPHA": "ESR1",
    "HER2": "ERBB2", "HER3": "ERBB3", "PR": "PGR", "P53": "TP53",
    "S6": "RPS6", "ECADHERIN": "CDH1", "NCADHERIN": "CDH2",
    "CAVEOLIN1": "CAV1", "AMPKALPHA": "PRKAA1",
}
_PHOSPHO_SUFFIX = re.compile(r"_p[STY]\d+.*$", flags=re.IGNORECASE)


def protein_to_symbol(label: str) -> str:
    """
    Map a proteomics assay label to a gene symbol ('4EBP1_pS65' -> 'EIF4EBP1').
    ---
    Input:
    - label (type:str): Assay label
    ---
    Output:
    - symbol(type:str): HGNC gene symbol
    """
    base = _PHOSPHO_SUFFIX.sub("", str(label)).upper()
    return PROTEIN_ALIASES.get(base, base)


def collapse_duplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Average the columns that share the same name (e.g. several phospho-sites).
    ---
    Input:
    - df (type:pandas.DataFrame): Table with possibly duplicated column names
    ---
    Output:
    - df_unique(type:pandas.DataFrame): Table with unique column names
    """
    if df.columns.is_unique:
        return df
    return df.T.groupby(level=0).mean().T


def ensembl_to_symbol(ensembl_ids, cache=None, mapping_csv=None) -> pd.Series:
    """
    Table from Ensembl id (without version) to gene symbol, from a CSV, a cache or mygene.
    ---
    Input:
    - ensembl_ids (type:array-like): Ensembl identifiers to map
    - cache (type:pathlib.Path or None): CSV used to store / reuse the mapping
    - mapping_csv (type:str or None): CSV with columns ensembl,symbol (has priority)
    ---
    Output:
    - mapping(type:pandas.Series): Ensembl id -> gene symbol
    """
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


#############################
#------------ Patients x genes matrix --------------------#
#############################
def to_gene_matrix(name: str, expr: pd.DataFrame, mapping: pd.Series | None) -> pd.DataFrame:
    """
    Turn one omics table into a patients x gene symbols matrix.
    ---
    Input:
    - name (type:str): Omics name ('transcriptomics' or 'proteomics')
    - expr (type:pandas.DataFrame): Omics table (patients x features)
    - mapping (type:pandas.Series or None): Ensembl id -> gene symbol (transcriptomics only)
    ---
    Output:
    - G(type:pandas.DataFrame): Matrix (patients x gene symbols)
    """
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


def median_offset(T: pd.DataFrame, N: pd.DataFrame, min_q: float = 0.5) -> float:
    """
    Global shift between the tumour and the normal files (e.g. VST / size factors computed
    separately on each file). Most genes are NOT differentially expressed between tumour and
    normal tissue, so the median over genes of (median tumour - median normal) should be ~0;
    what remains is a technical offset. Only expressed genes are used (floor values are not shifted).
    ---
    Input:
    - T (type:pandas.DataFrame): Tumour matrix (samples x genes)
    - N (type:pandas.DataFrame): Normal matrix (samples x genes), same columns
    - min_q (type:float): Only genes whose tumour median is above this quantile are used
    ---
    Output:
    - offset(type:float): Value to ADD to the normal matrix
    """
    mt, mn = T.median(), N.median()
    ok = mn.notna() & (mt >= mt.quantile(min_q))
    return float((mt - mn)[ok].median())


def build_gene_matrix(omics: dict, mapping: pd.Series | None = None, normals: dict | None = None,
                      align_normals: bool = True):
    """
    Merge the requested omics (common patients) into one patients x genes matrix.
    If normal tissue files are given, they go through EXACTLY the same steps (same mapping,
    same standardisation, learned on the tumours) so that both matrices share one scale.
    ---
    Input:
    - omics (type:dict): Output of load_omics
    - mapping (type:pandas.Series or None): Ensembl id -> gene symbol
    - normals (type:dict or None): Output of load_normals (None = no normal tissue)
    - align_normals (type:bool): Remove the global tumour / normal offset (see median_offset)
    ---
    Output:
    - X(type:pandas.DataFrame): Matrix (patients x genes)
    - meta(type:pandas.DataFrame): Metadata of the common patients
    - X_norm(type:pandas.DataFrame or None): Normal tissue (samples x same genes), None if absent
    """
    patients = sorted(set.intersection(*[set(o["expr"].index) for o in omics.values()]))
    normals = normals or {}
    mats, nmats = [], []
    for name, o in omics.items():
        G = to_gene_matrix(name, o["expr"].loc[patients], mapping)
        N = None
        if name in normals:
            N = to_gene_matrix(name, normals[name]["expr"], mapping).reindex(columns=G.columns)
            if align_normals:
                off = median_offset(G, N)
                N = N + off
                print(f"  {name} : décalage global tumeur - normal = {off:+.3f} (retiré du tissu normal)")
        if len(omics) > 1:  # different scales between omics -> standardise (statistics of the tumours)
            mu, sd = G.mean(), G.std().replace(0, 1)
            G = (G - mu) / sd
            N = None if N is None else (N - mu) / sd
        mats.append(G)
        nmats.append(N)
    X = collapse_duplicate_columns(pd.concat(mats, axis=1))
    meta = next(iter(omics.values()))["meta"].loc[patients]
    print(f"Matrice gènes : {X.shape[0]} patients x {X.shape[1]} gènes")

    X_norm = None
    if normals and all(N is not None for N in nmats):
        common = sorted(set.intersection(*[set(N.index) for N in nmats]))
        if len(common) >= 10:
            X_norm = collapse_duplicate_columns(pd.concat([N.loc[common] for N in nmats], axis=1))
            X_norm = X_norm.reindex(columns=X.columns)
            print(f"Tissu normal : {X_norm.shape[0]} échantillons x {X_norm.shape[1]} gènes")
        else:
            print(f"⚠️ seulement {len(common)} échantillons normaux communs à toutes les omiques -> pas de référence")
    elif normals:
        print(f"⚠️ tissu normal absent pour {[n for n in omics if n not in normals]} -> pas de référence")
    return X, meta, X_norm


def fill_missing_reference(X_norm: pd.DataFrame, X: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """
    Genes measured in the tumours but not in the normal tissue: their reference becomes the
    tumour cohort itself (values of random tumours), so they behave as in the original version.
    ---
    Input:
    - X_norm (type:pandas.DataFrame): Normal tissue (samples x genes), may contain NaN columns
    - X (type:pandas.DataFrame): Tumours (patients x genes)
    - seed (type:int): Random seed
    ---
    Output:
    - X_norm(type:pandas.DataFrame): Normal tissue without NaN
    """
    miss = X_norm.isna().any(axis=0)
    if not miss.any():
        return X_norm
    print(f"⚠️ {int(miss.sum())} gènes sans valeur dans le tissu normal -> référence = cohorte pour ces gènes")
    rows = np.random.default_rng(seed).choice(len(X), len(X_norm), replace=len(X) < len(X_norm))
    X_norm = X_norm.copy()
    X_norm.loc[:, miss] = X.loc[:, miss].to_numpy()[rows]
    return X_norm


def align_to_kg(X: pd.DataFrame, kg: KnowledgeGraph):
    """
    Keep only the genes that exist in the knowledge graph.
    ---
    Input:
    - X (type:pandas.DataFrame): Matrix (patients x gene symbols)
    - kg (type:KnowledgeGraph): Knowledge graph
    ---
    Output:
    - X_kg(type:pandas.DataFrame): Filtered matrix
    - col_nodes(type:numpy.ndarray): Global node index of every kept column
    """
    lookup = kg.gene_lookup()
    keep = [c for c in X.columns if c in lookup.index]
    print(f"Gènes retrouvés dans le KG : {len(keep)} / {X.shape[1]}")
    return X[keep], lookup.loc[keep].to_numpy()


#############################
#------------ Tumour / normal tissue --------------------#
#############################
def sample_kind(index, meta: pd.DataFrame | None = None) -> np.ndarray:
    """
    Tell for every sample whether it is a tumour, normal tissue or unknown.
    Uses a TCGA metadata column if present, otherwise the sample code of the barcode.
    ---
    Input:
    - index (type:array-like): Sample identifiers
    - meta (type:pandas.DataFrame or None): Metadata (shortLetterCode, sample_type or definition)
    ---
    Output:
    - kinds(type:numpy.ndarray): 'tumor', 'normal' or 'unknown' for every sample
    """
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


#############################
#------------ Entry point --------------------#
#############################
def load_inputs(args, out: Path, with_ref: bool = False):
    """
    Load the graph and the omics and return everything the experiments need.
    ---
    Input:
    - args (type:argparse.Namespace): Options: synthetic, data_dir, omics, mapping_csv, optional zref / tumor_only
    - out (type:pathlib.Path): Output folder (used for the Ensembl mapping cache)
    - with_ref (type:bool): If True, also return the z-score reference (normal tissue).
      With args.zref == 'normal', the normal tissue is taken from Data/normal_<omics>.pkl if present,
      otherwise from the normal samples found among the patients.
    ---
    Output:
    - X(type:numpy.ndarray): Expression matrix (patients x genes)
    - labels(type:numpy.ndarray): PAM50 subtype of every patient
    - patients(type:pandas.Index): Patient identifiers
    - kg(type:KnowledgeGraph): Knowledge graph
    - col_nodes(type:numpy.ndarray): Global node index of every gene column
    - expected(type:dict): Subtype -> expected drugs
    - ref(type:dict): Only if with_ref: {'X_ref': normal tissue or None, 'X_excluded': removed samples}
    """
    from analysis import EXPECTED_DRUGS_BRCA  # local import: analysis already imports this module

    zref = getattr(args, "zref", "cohort")
    tumor_only = getattr(args, "tumor_only", False) or zref == "normal"
    X_norm = None  # normal tissue read from separate files (Data/normal_<omics>.pkl)
    if args.synthetic:
        if zref == "normal" or tumor_only or getattr(args, "synthetic_normals", False):
            X_df, meta, kg, expected = make_synthetic_with_normals()
        else:
            X_df, meta, kg, expected = make_synthetic()
    else:
        data = Path(args.data_dir)
        kg = load_kg(data / "TxGNN")
        omics = load_omics(data / "TCGA_BRCA", args.omics)
        mapping = None
        if "transcriptomics" in omics:
            ens = strip_ensembl_version(omics["transcriptomics"]["expr"].columns)
            mapping = ensembl_to_symbol(ens, cache=out / "ensembl2symbol.csv", mapping_csv=args.mapping_csv)
        normals = load_normals(data, args.omics) if zref == "normal" else None
        X_df, meta, X_norm = build_gene_matrix(omics, mapping, normals,
                                               align_normals=getattr(args, "align_normals", True))
        expected = EXPECTED_DRUGS_BRCA

    X_df, col_nodes = align_to_kg(X_df, kg)
    if X_norm is not None:
        X_norm = fill_missing_reference(X_norm.reindex(columns=X_df.columns), X_df)
    labels = meta.loc[X_df.index, PAM50].to_numpy()
    kinds = sample_kind(X_df.index, meta)
    normal = kinds == "normal"
    keep = pd.notna(labels)
    print(f"Types d'échantillons : {pd.Series(kinds).value_counts().to_dict()}")
    if (normal & keep).any() and not tumor_only:
        print(f"⚠️ {int((normal & keep).sum())} échantillons de TISSU NORMAL sont traités comme des patientes "
              f"(avec le PAM50 de la tumeur). Utiliser --tumor-only ou --zref normal.")
    excluded = keep & normal if tumor_only else np.zeros(len(keep), dtype=bool)
    if tumor_only:
        keep &= ~normal
    X_ref = None
    if zref == "normal":
        if X_norm is not None:  # separate files have priority: they are the matched healthy tissue
            X_ref = X_norm.to_numpy(dtype=np.float32)
            print(f"Référence des z-scores : {len(X_ref)} échantillons de tissu normal (fichiers normal_*.pkl)")
        elif normal.sum() >= 10:
            X_ref = X_df.to_numpy(dtype=np.float32)[normal]
            print(f"Référence des z-scores : {len(X_ref)} échantillons de tissu normal")
        else:
            print(f"⚠️ --zref normal : seulement {int(normal.sum())} échantillons normaux -> référence = cohorte")
    X, labels = X_df.to_numpy(dtype=np.float32)[keep], labels[keep].astype(str)
    counts = {k: int(v) for k, v in pd.Series(labels).value_counts().items()}
    print(f"{len(labels)} patientes | {X.shape[1]} gènes | sous-types : {counts}")

    res = (X, labels, X_df.index[keep], kg, col_nodes, expected)
    if not with_ref:
        return res
    return res + ({"X_ref": X_ref, "X_excluded": X_df.to_numpy(dtype=np.float32)[excluded]},)
