"""
Metrics, null controls and experiments. No file reading and no figure here.

Contents
    0. Constants (reference drugs and genes, settings of the versions)
    1. Subtype specificity (Jaccard within - between)
    2. Null controls 1 and 2 (random genes, same-degree genes)
    3. Degree bias
    4. Sub-goals 1 and 2: real vs null controls
    5. Cross-validation (predicted PAM50 subtype)
    6. Signature size
    7. Does the signature talk about breast cancer? (gene lists)
    8. Before / after comparison, one improvement at a time
    9. Patient specificity: AUROC per subtype + 3 controls
   10. Healthy tissue as reference
   11. Diagnostic of the signature selection (normal tissue reference)
   12. Where is the patient's information lost? (bottleneck + decoder on real nodes)
   13. Anchored variant retested (real disease node + patient's deviation)
   14. Disease vote vs pseudo-disease (drug scores without pseudo-disease)
   15. Which PageRank? (degree correction x restart probability x small diseases)
   16. Three-step summary: what the PageRank fix brings, and what the vote brings
   17. Held-out evaluation: the whole pipeline fitted on a training split only
"""
from __future__ import annotations

import warnings
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from load_data import DISEASE, GENE, KnowledgeGraph
from model import (PatientToDrugModel, SignatureExtractor, anchor_embeddings, anchored_pseudo, find_disease,
                   known_pairs, personalized_pagerank, score_drugs, vote_drug_scores)
from tools import (column_ranks, jaccard_from_binary, rank_matrix, spearman, top_k_indices, top_n_binary,
                   unit, zscore)

warnings.filterwarnings("ignore", category=FutureWarning)  # sklearn deprecation notices, no effect here


################################################
#------------ 0. Constants --------------------#
################################################
# Drug groups -> subtypes in which they should rank higher.
DRUG_GROUPS_BRCA = {
    "antiHER2": (["Trastuzumab", "Pertuzumab", "Lapatinib", "Neratinib", "Tucatinib"], ["Her2"]),
    "hormono": (["Tamoxifen", "Letrozole", "Anastrozole", "Exemestane", "Fulvestrant"], ["LumA", "LumB"]),
}
# The 50 genes of the PAM50 classifier (Parker et al., J Clin Oncol 2009)
PAM50_GENES = [
    "ACTR3B", "ANLN", "BAG1", "BCL2", "BIRC5", "BLVRA", "CCNB1", "CCNE1", "CDC20", "CDC6",
    "CDH3", "CENPF", "CEP55", "CXXC5", "EGFR", "ERBB2", "ESR1", "EXO1", "FGFR4", "FOXA1",
    "FOXC1", "GPR160", "GRB7", "KIF2C", "KRT14", "KRT17", "KRT5", "MAPT", "MDM2", "MELK",
    "MIA", "MKI67", "MLPH", "MMP11", "MYBL2", "MYC", "NAT1", "NDC80", "NUF2", "ORC6",
    "PGR", "PHGDH", "PTTG1", "RRM2", "SFRP1", "SLC39A6", "TMEM45B", "TYMS", "UBE2C", "UBE2T",
]
# Predisposition and driver genes frequently mutated in breast cancer
DRIVER_GENES = [
    "BRCA1", "BRCA2", "PALB2", "CHEK2", "ATM", "TP53", "PTEN", "CDH1", "STK11",
    "PIK3CA", "AKT1", "GATA3", "MAP3K1", "MAP2K4", "KMT2C", "CBFB", "RUNX1", "TBX3", "NF1", "RB1",
]
LITERATURE_GENES = sorted(set(PAM50_GENES + DRIVER_GENES))

# Settings of the original and improved versions (options of main.py run)
ORIGINAL = {"zref": "cohort", "tumor_only": False, "sig_mode": "abs", "alpha": 0.15,
            "min_disease_genes": 0, "drug_correct": "none", "std_floor_q": 0.0, "drug_method": "pseudo"}
IMPROVED = {"zref": "normal", "tumor_only": True, "sig_mode": "up", "alpha": 0.5,
            "min_disease_genes": 5, "drug_correct": "null_z", "std_floor_q": 0.1}


def is_original(args) -> bool:
    """
    Tell whether the options correspond to the original version (no improvement).
    ---
    Input:
    - args (type:argparse.Namespace): Command line options
    ---
    Output:
    - original(type:bool): True if every improvement option has its original value
    """
    return all(getattr(args, k, v) == v for k, v in ORIGINAL.items())


#####################################################################################
#------------ 1. Subtype specificity (Jaccard within - between) --------------------#
#####################################################################################
def _specificity_from_sim(sim: np.ndarray, labels: np.ndarray) -> float:
    """
    Mean Jaccard within subtypes minus mean Jaccard between subtypes.
    ---
    Input:
    - sim (type:numpy.ndarray): Similarity matrix between patients
    - labels (type:numpy.ndarray): Subtype of every patient
    ---
    Output:
    - spec(type:float): Specificity (> 0 = lists specific to the subtype)
    """
    same = labels[:, None] == labels[None, :]
    off_diag = ~np.eye(len(labels), dtype=bool)
    return float(sim[same & off_diag].mean() - sim[~same].mean())


############################################################
#------------ 2. Null controls 1 and 2 --------------------#
############################################################
def make_null_seeds(kind: str, real_seeds: list, col_nodes: np.ndarray, col_degree: np.ndarray,
                    seed: int = 0, n_bins: int = 20) -> list:
    """
    Replace every signature by a gene set of the same size (null controls 1 and 2).
    'random': random genes (tests chance) ; 'degree_matched': genes of similar degree (tests topology).
    ---
    Input:
    - kind (type:str): 'random' or 'degree_matched'
    - real_seeds (type:list): Real signatures (global indices)
    - col_nodes (type:numpy.ndarray): Genes the controls are drawn from
    - col_degree (type:numpy.ndarray): Degree of these genes in the diffusion graph
    - seed (type:int): Random seed
    - n_bins (type:int): Number of degree bins
    ---
    Output:
    - null_seeds(type:list): One array of global gene indices per patient
    """
    rng = np.random.default_rng(seed)
    col_nodes = np.asarray(col_nodes)
    pos_of = {g: i for i, g in enumerate(col_nodes)}
    if kind == "random":
        return [rng.choice(col_nodes, len(s), replace=False) for s in real_seeds]
    if kind == "degree_matched":
        edges = np.unique(np.quantile(col_degree, np.linspace(0, 1, n_bins + 1)))
        bins = np.clip(np.digitize(col_degree, edges[1:-1]), 0, len(edges) - 2)
        members = {b: np.where(bins == b)[0] for b in np.unique(bins)}
        out = []
        for s in real_seeds:
            picks = [rng.choice(members[bins[pos_of[g]]]) for g in s]
            out.append(col_nodes[np.array(picks)])
        return out
    raise ValueError(kind)


def null_conditions(model, X, seed: int = 0, pool_from_keep: bool = True) -> dict:
    """
    Real signatures plus the two null controls.
    ---
    Input:
    - model (type:PatientToDrugModel): Fitted model
    - X (type:numpy.ndarray): Expression matrix (patients x genes)
    - seed (type:int): Random seed
    - pool_from_keep (type:bool): Draw the controls among the genes allowed in the signature (min_expr)
    ---
    Output:
    - conditions(type:dict): 'real', 'random', 'degree_matched' -> signatures
    """
    real = model.seeds(X)
    pool = model.col_nodes[model.extractor.keep_] if pool_from_keep else model.col_nodes
    gdeg = model.graph.degree[model.graph.local_of[pool]]
    return {"real": real, **{k: make_null_seeds(k, real, pool, gdeg, seed=seed)
                             for k in ("random", "degree_matched")}}


##################################################
#------------ 3. Degree bias --------------------#
##################################################
def disease_frequency(disease_scores: np.ndarray, disease_names: np.ndarray, disease_degree: np.ndarray,
                      n: int = 10) -> pd.DataFrame:
    """
    How often every disease is in the top-n, together with its degree in the graph.
    ---
    Input:
    - disease_scores (type:numpy.ndarray): Matrix (patients x diseases)
    - disease_names (type:numpy.ndarray): Name of every disease
    - disease_degree (type:numpy.ndarray): Degree of every disease
    - n (type:int): Size of the top-n lists
    ---
    Output:
    - freq_df(type:pandas.DataFrame): disease, freq_in_top, degree (sorted by frequency)
    """
    freq = top_n_binary(disease_scores, n).mean(axis=0)
    df = pd.DataFrame({"disease": disease_names, "freq_in_top": freq, "degree": disease_degree})
    return df.sort_values("freq_in_top", ascending=False).reset_index(drop=True)


def degree_bias(freq_df: pd.DataFrame) -> float:
    """
    Spearman correlation between top-n frequency and degree (close to 0 = good sign).
    ---
    Input:
    - freq_df (type:pandas.DataFrame): Output of disease_frequency
    ---
    Output:
    - rho(type:float): Spearman correlation
    """
    return spearman(freq_df["freq_in_top"], freq_df["degree"])


###############################################################################
#------------ 4. Sub-goals 1 and 2: real vs null controls --------------------#
###############################################################################
def target_diseases(disease_names: np.ndarray, pattern: str = "breast") -> np.ndarray:
    """
    Positions (disease score columns) whose name contains a pattern.
    ---
    Input:
    - disease_names (type:numpy.ndarray): Name of every disease
    - pattern (type:str): Text to look for, e.g. 'breast'
    ---
    Output:
    - pos(type:numpy.ndarray): Matching positions
    """
    names = pd.Series(np.asarray(disease_names).astype(str))
    return np.where(names.str.contains(pattern, case=False, regex=False))[0]


def reference_drugs(kg: KnowledgeGraph, disease_nodes: np.ndarray, target_pos: np.ndarray,
                    drug_nodes: np.ndarray, relation: str = "indication") -> np.ndarray:
    """
    Positions (drug columns) of the drugs linked by a relation to a target disease.
    ---
    Input:
    - kg (type:KnowledgeGraph): Knowledge graph
    - disease_nodes (type:numpy.ndarray): Global index of every disease column
    - target_pos (type:numpy.ndarray): Positions of the target diseases
    - drug_nodes (type:numpy.ndarray): Global index of every drug column
    - relation (type:str): Relation, e.g. 'indication'
    ---
    Output:
    - ref_pos(type:numpy.ndarray): Positions of the reference drugs
    """
    targets = set(np.asarray(disease_nodes)[target_pos])
    pairs = known_pairs(kg, relation)
    drugs = {d for d, dis in pairs if dis in targets}
    return np.where(np.isin(drug_nodes, list(drugs)))[0]


def hit_rate(scores: np.ndarray, target_pos: np.ndarray, ks=(3, 5, 10)) -> dict:
    """
    Share of patients with at least one target column in their top-k.
    ---
    Input:
    - scores (type:numpy.ndarray): Matrix (patients x items)
    - target_pos (type:numpy.ndarray): Positions of the target columns
    - ks (type:tuple): Values of k
    ---
    Output:
    - hits(type:dict): 'hit@k' -> share of patients
    """
    out = {}
    for k in ks:
        top = top_k_indices(scores, k)
        out[f"hit@{k}"] = float(np.isin(top, target_pos).any(axis=1).mean())
    return out


def drug_ranks(scores: np.ndarray, ref_pos: np.ndarray, ks=(10, 50, 100), pool: np.ndarray | None = None) -> dict:
    """
    Median rank (1 = best) of the reference drugs and mean recall@k over patients.
    ---
    Input:
    - scores (type:numpy.ndarray): Matrix (patients x drugs)
    - ref_pos (type:numpy.ndarray): Positions of the reference drugs
    - ks (type:tuple): Values of k for the recall
    - pool (type:numpy.ndarray or None): Positions of the drugs to rank among (None = all)
    ---
    Output:
    - metrics(type:dict): median_rank and recall@k
    """
    if pool is not None:  # keep only the pool columns; references re-indexed inside it
        ref_pos = np.where(np.isin(pool, ref_pos))[0]
        scores = scores[:, pool]
    if len(ref_pos) == 0:
        return {"median_rank": np.nan, **{f"recall@{k}": np.nan for k in ks}}
    ranks = rank_matrix(scores)[:, ref_pos]  # (patients, n_ref)
    out = {"median_rank": float(np.median(ranks))}
    for k in ks:
        out[f"recall@{k}"] = float((ranks <= k).mean())
    return out


def evaluate_vs_nulls(model, X: np.ndarray, target_pattern: str = "breast", seed: int = 0) -> pd.DataFrame:
    """
    One row per condition (real + null controls) with the metrics of sub-goals 1 and 2.
    ---
    Input:
    - model (type:PatientToDrugModel): Fitted model
    - X (type:numpy.ndarray): Expression matrix (patients x genes)
    - target_pattern (type:str): Pattern of the target diseases
    - seed (type:int): Random seed of the controls
    ---
    Output:
    - table(type:pandas.DataFrame): Metrics indexed by condition
    """
    conditions = null_conditions(model, X, seed)
    dis_names = model.kg.names(model.graph.disease_nodes)
    tgt = target_diseases(dis_names, target_pattern)
    print(f"{len(tgt)} target diseases matching '{target_pattern}'")

    rows, ref = [], None
    for cond, seeds in conditions.items():
        pred = model.predict(X, seeds=seeds)
        if ref is None:
            ref = reference_drugs(model.kg, model.graph.disease_nodes, tgt, pred["drug_nodes"])
            print(f"{len(ref)} reference drugs (indications of the target diseases)")
        rows.append({"condition": cond,
                     **hit_rate(pred["disease_scores"], tgt),
                     **drug_ranks(pred["drug_scores"], ref)})
    return pd.DataFrame(rows).set_index("condition").round(3)


#########################################################################################
#------------ 5. Cross-validation: PAM50 subtype of unseen patients --------------------#
#########################################################################################
def disease_features(disease_scores: np.ndarray) -> np.ndarray:
    """
    Disease scores -> classifier features (log scale, except already centred z-scores).
    ---
    Input:
    - disease_scores (type:numpy.ndarray): Matrix (patients x diseases)
    ---
    Output:
    - F(type:numpy.ndarray): Feature matrix
    """
    if disease_scores.min() < 0:
        return disease_scores
    return np.log10(disease_scores + 1e-6)


def cross_validate(X: np.ndarray, labels: np.ndarray, model_factory, null_kinds=("random", "degree_matched"),
                   n_splits: int = 5, seed: int = 0) -> pd.DataFrame:
    """
    Can the disease scores recover the PAM50 subtype of unseen patients? Real vs null controls.
    ---
    Input:
    - X (type:numpy.ndarray): Expression matrix (patients x genes)
    - labels (type:numpy.ndarray): Subtype of every patient
    - model_factory (type:callable): Output a new unfitted model
    - null_kinds (type:tuple): Null controls to run
    - n_splits (type:int): Number of folds
    - seed (type:int): Random seed
    ---
    Output:
    - cv(type:pandas.DataFrame): Balanced accuracy and macro F1 per fold and condition
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    records = []
    for fold, (tr, te) in enumerate(skf.split(X, labels)):
        model = model_factory().fit(X[tr])
        real_seeds = model.seeds(X)
        gdeg = model.graph.degree[model.graph.local_of[model.col_nodes]]
        conditions = {"real": real_seeds}
        for kind in null_kinds:
            conditions[kind] = make_null_seeds(kind, real_seeds, model.col_nodes, gdeg, seed=seed + fold)
        for cond, seeds in conditions.items():
            F = disease_features(model.disease_scores(seeds))
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=0.05,
                                                                     class_weight="balanced"))
            clf.fit(F[tr], labels[tr])
            pred = clf.predict(F[te])
            records.append({"fold": fold, "condition": cond,
                            "balanced_accuracy": balanced_accuracy_score(labels[te], pred),
                            "f1_macro": f1_score(labels[te], pred, average="macro")})
        print(f"  pli {fold + 1}/{n_splits} terminé")
    return pd.DataFrame(records)


#####################################################
#------------ 6. Signature size --------------------#
#####################################################
# For every k, the PAM50 subtype is predicted (stratified CV) from:
#     signature_binary    1 if the gene is in the patient's top-k (what the graph sees)
#     signature_weighted  z-score of the gene if in the top-k, 0 otherwise (keeps strength and sign)
#     graph (option)      disease scores of the PageRank started from the signature
# and compared with raw expression (all genes).
# Regularisation: C is chosen by an INNER CV in the training fold, for every k.
# With a fixed C, a small k and a large k would not be compared fairly.
CS = np.logspace(-3, 2, 6)  # regularisation strengths tested in the training fold


def signature_classifier():
    """
    Logistic regression whose regularisation C is chosen by an INNER cross-validation.
    ---
    Input:
    - None
    ---
    Output:
    - clf(type:sklearn.pipeline.Pipeline): Unfitted classifier
    """
    return make_pipeline(StandardScaler(), LogisticRegressionCV(
        Cs=CS, cv=3, class_weight="balanced", scoring="balanced_accuracy", max_iter=2000))


def signature_features(Z: np.ndarray, k: int, keep: np.ndarray | None = None):
    """
    Binary and weighted (z-score) matrices of the k most atypical genes of every patient.
    ---
    Input:
    - Z (type:numpy.ndarray): Z-score matrix (patients x genes)
    - k (type:int): Signature size
    - keep (type:numpy.ndarray or None): Mask of the allowed genes (None = all)
    ---
    Output:
    - B(type:numpy.ndarray): 1 if the gene is in the signature, 0 otherwise
    - W(type:numpy.ndarray): z-score if the gene is in the signature, 0 otherwise
    """
    score = np.abs(Z) if keep is None else np.where(keep, np.abs(Z), -np.inf)
    idx = top_k_indices(score, k)
    B = np.zeros_like(Z, dtype=np.float32)
    np.put_along_axis(B, idx, 1.0, axis=1)
    return B, B * Z


def signature_size_cv(X, labels, ks, n_splits=5, seed=0, graph_ks=(), kg=None, graph=None, col_nodes=None,
                      min_expr=0.0) -> pd.DataFrame:
    """
    Cross-validated PAM50 prediction for every signature size, vs raw expression.
    ---
    Input:
    - X (type:numpy.ndarray): Expression matrix (patients x genes)
    - labels (type:numpy.ndarray): Subtype of every patient
    - ks (type:list): Signature sizes
    - n_splits (type:int): Number of folds
    - seed (type:int): Random seed
    - graph_ks (type:tuple): Sizes also tested through the graph
    - kg (type:KnowledgeGraph or None): Knowledge graph (graph_ks only)
    - graph (type:PPRGraph or None): Diffusion graph (graph_ks only)
    - col_nodes (type:numpy.ndarray or None): Global node index of every gene column
    - min_expr (type:float): Expression quantile filter
    ---
    Output:
    - res(type:pandas.DataFrame): One row per fold x condition x k (balanced accuracy, chosen C)
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rows = []

    def score(cond, k, F, tr, te, fold):
        """
        Fit the classifier on the training fold and store the test balanced accuracy.
        ---
        Input:
        - cond (type:str): Condition name
        - k (type:int): Signature size
        - F (type:numpy.ndarray): Feature matrix
        - tr (type:numpy.ndarray): Training indices
        - te (type:numpy.ndarray): Test indices
        - fold (type:int): Fold number
        ---
        Output:
        - None
        """
        clf = signature_classifier().fit(F[tr], labels[tr])
        C = float(clf[-1].C_[0])
        rows.append({"fold": fold, "condition": cond, "k": k, "C": C,
                     "balanced_accuracy": balanced_accuracy_score(labels[te], clf.predict(F[te]))})

    for fold, (tr, te) in enumerate(skf.split(X, labels)):
        _, mean, std = zscore(X[tr])            # statistics learned on the training fold only
        Z, _, _ = zscore(X, mean, std)
        keep = mean >= np.quantile(mean, min_expr) if min_expr > 0 else None  # filter learned on the training fold
        score("raw_expression", X.shape[1], X, tr, te, fold)
        for k in ks:
            B, W = signature_features(Z, k, keep)
            score("signature_binary", k, B, tr, te, fold)
            score("signature_weighted", k, W, tr, te, fold)
        for k in graph_ks:
            model = PatientToDrugModel(kg, graph, col_nodes, k=k, min_expr=min_expr).fit(X[tr])
            score("graph", k, disease_features(model.disease_scores(model.seeds(X))), tr, te, fold)
        print(f"  pli {fold + 1}/{n_splits} terminé")
    return pd.DataFrame(rows)


###################################################################################
#------------ 7. Does the signature talk about breast cancer? --------------------#
###################################################################################
# If a large share of a patient's k genes are breast cancer genes, the method
# should find breast cancer. We measure the share of every signature in two lists:
#     literature  known breast cancer genes (PAM50 + driver genes)
#     graph       genes linked (disease_protein edge) to a 'breast' disease of the graph
# and compare with the null controls.
#   real >> controls: the signature contains breast cancer; if the method still misses the
#                     disease, the problem is downstream (graph / embeddings)
#   real ≈ controls : the signature does not talk about breast cancer (expected with z-scores
#                     relative to the cohort: what all patients share disappears)
def graph_genes(kg: KnowledgeGraph, pattern: str = "breast") -> np.ndarray:
    """
    Global indices of the genes linked (disease_protein) to a disease whose name contains a pattern.
    ---
    Input:
    - kg (type:KnowledgeGraph): Knowledge graph
    - pattern (type:str): Text to look for in disease names
    ---
    Output:
    - genes(type:numpy.ndarray): Global gene indices
    """
    dis = kg.nodes_of_type(DISEASE)
    targets = set(dis[target_diseases(kg.names(dis), pattern)])
    e = kg.edges[kg.edges["relation"] == "disease_protein"]
    x, y = e["x_index"].to_numpy(), e["y_index"].to_numpy()
    genes = np.r_[y[np.isin(x, list(targets))], x[np.isin(y, list(targets))]]
    return np.unique(genes[kg.node_type[genes] == GENE])


def reference_sets(kg, col_nodes, pattern="breast", literature=LITERATURE_GENES) -> dict:
    """
    Boolean mask over the columns of X for every reference gene list.
    ---
    Input:
    - kg (type:KnowledgeGraph): Knowledge graph
    - col_nodes (type:numpy.ndarray): Global node index of every gene column
    - pattern (type:str): Pattern of the target diseases (graph list)
    - literature (type:list or None): Known breast cancer genes (None = skip)
    ---
    Output:
    - sets(type:dict): List name -> boolean mask
    """
    names = pd.Series(kg.names(col_nodes)).str.upper().to_numpy()
    sets = {"graph": np.isin(col_nodes, graph_genes(kg, pattern))}
    if literature:
        sets["literature"] = np.isin(names, [g.upper() for g in literature])
    for name, mask in sets.items():
        print(f"  liste '{name}' : {mask.sum()} gènes parmi les {len(col_nodes)} de X")
    return sets


def fractions(seeds: list, col_nodes: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Share of every signature that falls in a gene list.
    ---
    Input:
    - seeds (type:list): Signatures (global indices)
    - col_nodes (type:numpy.ndarray): Global node index of every gene column
    - mask (type:numpy.ndarray): Boolean mask of the gene list
    ---
    Output:
    - frac(type:numpy.ndarray): Share per patient
    """
    ref = set(np.asarray(col_nodes)[mask])
    return np.array([np.mean([g in ref for g in s]) for s in seeds])


def best_target_rank(disease_scores: np.ndarray, target_pos: np.ndarray) -> np.ndarray:
    """
    Rank (1 = best) of the best ranked target disease, for every patient.
    ---
    Input:
    - disease_scores (type:numpy.ndarray): Matrix (patients x diseases)
    - target_pos (type:numpy.ndarray): Positions of the target diseases
    ---
    Output:
    - rank(type:numpy.ndarray): Best rank per patient
    """
    return rank_matrix(disease_scores)[:, target_pos].min(axis=1)


###########################################################################################
#------------ 8. Before / after comparison, one improvement at a time --------------------#
###########################################################################################
# Every step ADDS one improvement to the previous one. Steps 1-2 are skipped without normal tissue.
STEPS = [
    ("original", {}),
    ("tumeurs seules", {"tumor_only": True}),
    ("réf. tissu normal", {"zref": "normal"}),
    ("plancher σ normal", {"std_floor_q": 0.1}),
    ("gènes sur-exprimés", {"sig_mode": "up"}),
    ("PPR α = 0.5", {"alpha": 0.5}),
    ("maladies ≥ 5 gènes", {"min_disease_genes": 5}),
    ("correction médicaments", {"drug_correct": "null_z"}),
]


def cumulative_configs(has_normals: bool, has_ref: bool):
    """
    Settings of every step of the before / after comparison (each step adds one improvement).
    ---
    Input:
    - has_normals (type:bool): Normal tissue samples were among the patients
    - has_ref (type:bool): Enough normal tissue to be used as reference
    ---
    Output:
    - configs(type:list): (step name, settings) for every kept step
    """
    cfg, out = dict(ORIGINAL), []
    for name, change in STEPS:
        if "tumor_only" in change and not has_normals:
            print(f"  étape '{name}' sautée : aucun échantillon de tissu normal parmi les patientes")
            cfg.update(change)
            continue
        if ("zref" in change or "std_floor_q" in change) and not has_ref:
            print(f"  étape '{name}' sautée : pas assez de tissu normal pour servir de référence")
            continue
        cfg.update(change)
        out.append((name, dict(cfg)))
    return out


def compare_step(model, X, labels, tgt, top_n, top=20, seed=0):
    """
    Metrics of one step: sub-goals 1 and 2 and subtype specificity, one PageRank per condition.
    ---
    Input:
    - model (type:PatientToDrugModel): Fitted model
    - X (type:numpy.ndarray): Expression matrix (patients x genes)
    - labels (type:numpy.ndarray): Subtype of every patient
    - tgt (type:numpy.ndarray): Positions of the target diseases
    - top_n (type:int): Size of the top-n disease lists
    - top (type:int): Size of the top-N drug lists
    - seed (type:int): Random seed of the controls
    ---
    Output:
    - table(type:pandas.DataFrame): One row per condition
    - n_ref(type:int): Number of reference drugs
    - n_drugs(type:int): Number of drugs
    """
    conditions = null_conditions(model, X, seed)
    rows, ref = [], None
    for cond, seeds in conditions.items():
        pred = model.predict(X, seeds=seeds)
        if ref is None:
            ref = reference_drugs(model.kg, model.graph.disease_nodes, tgt, pred["drug_nodes"])
        spec = _specificity_from_sim(jaccard_from_binary(top_n_binary(pred["disease_scores"], top_n)), labels)
        drug_spec = _specificity_from_sim(jaccard_from_binary(top_n_binary(pred["drug_scores"], top)), labels)
        freq = disease_frequency(pred["disease_scores"], np.arange(len(model.graph.disease_local)),
                                 model.graph.degree[model.graph.disease_local], top_n)
        rows.append({"condition": cond, **hit_rate(pred["disease_scores"], tgt),
                     **drug_ranks(pred["drug_scores"], ref),
                     "disease_subtype_spec": spec, "degree_bias_rho": degree_bias(freq),
                     f"jaccard_top{top}_spec": drug_spec})
    return pd.DataFrame(rows), len(ref), len(pred["drug_nodes"])


#########################################################################
#------------ 9. Patient specificity: main question --------------------#
#########################################################################
# For every target (e.g. Her2 -> disease 'HER2 positive breast ...', anti-HER2), every patient
# gets the rank of the target; the AUROC tells whether this rank separates the targeted patients
# from the others (0.5 = not specific). Controls: random genes, same degree, shuffled subtypes (p-value).
# Verdict 'OUI': p < 0.05 AND lower bound of the real 95 % CI above both controls.
SPECIFICITY_CONFIGS = {
    "original": {},
    "improved": {"min_disease_genes": 5, "drug_correct": "null_z"},
}
# (name, targeted subtypes, disease name patterns). Names must also contain 'breast'.
DISEASE_TARGETS_BRCA = [
    ("Her2", ["Her2"], ["her2", "erbb2"]),
    ("Basal", ["Basal"], ["basal-like", "basal like", "triple-negative", "triple negative"]),
    ("Luminal (A+B)", ["LumA", "LumB"], ["luminal", "estrogen-receptor positive", "estrogen receptor positive",
                                         "hormone receptor positive"]),
]
DRUG_TARGETS_BRCA = [("Her2 → anti-HER2", "antiHER2"), ("Luminal → hormono", "hormono")]


def disease_targets(disease_names) -> list:
    """
    Target diseases of every subtype; targets without any matching disease are skipped.
    ---
    Input:
    - disease_names (type:numpy.ndarray): Name of every disease
    ---
    Output:
    - targets(type:list): (name, targeted subtypes, disease positions)
    """
    names = pd.Series(np.asarray(disease_names).astype(str)).str.lower()
    out = []
    for name, sts, patterns in DISEASE_TARGETS_BRCA:
        hit = names.apply(lambda n: any(p in n for p in patterns))
        hit &= names.str.contains("breast")
        pos = np.where(hit)[0]
        print(f"  maladies cibles '{name}' : {len(pos)} -> {list(names[pos][:6])}{' ...' if len(pos) > 6 else ''}")
        if len(pos):
            out.append((name, sts, pos))
    return out


def drug_targets(drug_names) -> list:
    """
    Target drug groups of every subtype.
    ---
    Input:
    - drug_names (type:numpy.ndarray): Name of every drug
    ---
    Output:
    - targets(type:list): (name, targeted subtypes, drug positions)
    """
    lower = pd.Series(np.asarray(drug_names).astype(str)).str.lower().to_numpy()
    spec = [(name, *DRUG_GROUPS_BRCA[g]) for name, g in DRUG_TARGETS_BRCA]
    out = []
    for name, drugs, sts in spec:
        pos = np.where(np.isin(lower, [d.lower() for d in drugs]))[0]
        print(f"  médicaments '{name}' : {len(pos)} trouvés sur {len(drugs)}")
        if len(pos):
            out.append((name, sts, pos))
    return out


def auroc(y: np.ndarray, score: np.ndarray) -> float:
    """
    AUROC, or NaN when only one class is present.
    ---
    Input:
    - y (type:numpy.ndarray): 1 for the targeted patients, 0 otherwise
    - score (type:numpy.ndarray): Score of every patient
    ---
    Output:
    - auc(type:float): Area under the ROC curve
    """
    return float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else np.nan


def bootstrap_ci(y, score, n_boot=500, seed=0):
    """
    95 % confidence interval of the AUROC, by resampling the patients.
    ---
    Input:
    - y (type:numpy.ndarray): 1 for the targeted patients, 0 otherwise
    - score (type:numpy.ndarray): Score of every patient
    - n_boot (type:int): Number of bootstrap samples
    - seed (type:int): Random seed
    ---
    Output:
    - ci(type:numpy.ndarray): Lower and upper bounds
    """
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            vals.append(roc_auc_score(y[i], score[i]))
    return np.percentile(vals, [2.5, 97.5])


def permutation_p(y, score, n_perm=1000, seed=0):
    """
    Control 3: subtypes shuffled between patients.
    ---
    Input:
    - y (type:numpy.ndarray): 1 for the targeted patients, 0 otherwise
    - score (type:numpy.ndarray): Score of every patient
    - n_perm (type:int): Number of permutations
    - seed (type:int): Random seed
    ---
    Output:
    - p(type:float): Permutation p-value
    - null95(type:float): 95th percentile of the null AUROCs
    """
    rng = np.random.default_rng(seed)
    obs = roc_auc_score(y, score)
    null = np.array([roc_auc_score(rng.permutation(y), score) for _ in range(n_perm)])
    return (1 + (null >= obs).sum()) / (1 + n_perm), float(np.percentile(null, 95))


def specificity_metrics(model, X, labels, dis_targets, drg_targets, breast_pos, seed=0,
                        preds: dict | None = None) -> pd.DataFrame:
    """
    AUROC (+ CI, + permutation p for the real signatures) of every target, real and controls.
    ---
    Input:
    - model (type:PatientToDrugModel): Fitted model
    - X (type:numpy.ndarray): Expression matrix (patients x genes)
    - labels (type:numpy.ndarray): Subtype of every patient
    - dis_targets (type:list): Output of disease_targets
    - drg_targets (type:list): Output of drug_targets
    - breast_pos (type:numpy.ndarray): Positions of the 'breast' diseases
    - seed (type:int): Random seed
    - preds (type:dict or None): Condition -> output of model.predict, if already computed
    ---
    Output:
    - res(type:pandas.DataFrame): One row per target and condition
    """
    if preds is None:
        preds = {c: model.predict(X, seeds=s) for c, s in null_conditions(model, X, seed).items()}
    rows = []
    for cond, pred in preds.items():
        D, M = pred["disease_scores"], pred["drug_scores"]
        tasks = [("1. maladie", n, sts, column_ranks(D, pos).min(axis=1)) for n, sts, pos in dis_targets]
        tasks += [("2. médicament", n, sts, np.median(column_ranks(M, pos), axis=1)) for n, sts, pos in drg_targets]
        for obj, name, sts, rank in tasks:
            y = np.isin(labels, sts).astype(int)
            score = -rank  # best rank = highest score
            r = {"objective": obj, "target": name, "condition": cond, "n_target": int(y.sum()),
                 "auroc": auroc(y, score),
                 "median_rank_target": float(np.median(rank[y == 1])),
                 "median_rank_others": float(np.median(rank[y == 0]))}
            r["ci_low"], r["ci_high"] = bootstrap_ci(y, score, seed=seed)
            if cond == "real":
                r["perm_p"], r["perm_null95"] = permutation_p(y, score, seed=seed)
            rows.append(r)
        # 'Global' sub-goal 1: a breast disease in the top 10
        if len(breast_pos):
            hit10 = (column_ranks(D, breast_pos).min(axis=1) <= 10).astype(float)
            rng = np.random.default_rng(seed)
            boot = [hit10[rng.integers(0, len(hit10), len(hit10))].mean() for _ in range(500)]
            rows.append({"objective": "1. maladie", "target": "breast dans le top 10 (toutes)", "condition": cond,
                         "hit10": float(hit10.mean()), "ci_low": np.percentile(boot, 2.5),
                         "ci_high": np.percentile(boot, 97.5), "n_target": len(hit10)})
    return pd.DataFrame(rows)


def specificity_verdicts(res: pd.DataFrame) -> pd.DataFrame:
    """
    Verdict per target: specific if p < 0.05 AND the lower CI bound is above both controls.
    ---
    Input:
    - res (type:pandas.DataFrame): Output of specificity_metrics with a 'config' column
    ---
    Output:
    - verdicts(type:pandas.DataFrame): Readable table of AUROC, controls, p-value and verdict
    """
    out = []
    for (cfg, obj, tgt), d in res[res["auroc"].notna()].groupby(["config", "objective", "target"], sort=False):
        d = d.set_index("condition")
        real, nulls = d.loc["real"], d.drop("real")["auroc"]
        ok = (real["perm_p"] < 0.05) and (real["ci_low"] > nulls.max())
        out.append({"config": cfg, "objective": obj, "target": tgt,
                    "AUROC réel [IC 95 %]": f"{real['auroc']:.2f} [{real['ci_low']:.2f}-{real['ci_high']:.2f}]",
                    "AUROC hasard / même degré": f"{d.loc['random', 'auroc']:.2f} / {d.loc['degree_matched', 'auroc']:.2f}",
                    "p permutation": f"{real['perm_p']:.3f}",
                    "spécifique ?": "OUI" if ok else "non"})
    return pd.DataFrame(out)


#############################################################################################
#------------ 10. Healthy tissue as reference (Data/normal_<omics>.pkl) --------------------#
#############################################################################################
# Original version: z-scores relative to the cohort. Every patient has breast cancer, so what
# ALL tumours share (what makes them breast cancers) disappears from the signature; only what
# distinguishes a patient from the other patients is left.
# With healthy breast tissue as reference, the signature = what is abnormal in THIS tumour
# compared to a healthy breast. It should (a) contain known breast cancer genes, (b) send the
# PageRank towards 'breast' diseases, (c) rank breast cancer drugs higher, (d) keep the subtype
# information (Her2 -> ERBB2 up, luminal -> ESR1 kept, basal -> ESR1 lost ...).
# Every configuration is compared with the same 3 null controls as elsewhere.
NORMAL_REF_CONFIGS = {
    "cohorte (original)": {"ref": "cohort", "sig_mode": "abs"},
    "cohorte + corrections": {"ref": "cohort", "sig_mode": "abs", "min_disease_genes": 5, "drug_correct": "null_z"},
    "normal |z|": {"ref": "normal", "sig_mode": "abs", "std_floor_q": 0.1},
    "normal ↑": {"ref": "normal", "sig_mode": "up", "std_floor_q": 0.1},
    "normal ↑ + corrections": {"ref": "normal", "sig_mode": "up", "std_floor_q": 0.1, "min_disease_genes": 5,
                               "drug_correct": "null_z"},
}
# Marker genes shown per subtype (gene, group)
MARKER_GENES = [("ERBB2", "HER2"), ("GRB7", "HER2"), ("ESR1", "luminal"), ("PGR", "luminal"),
                ("FOXA1", "luminal"), ("GATA3", "luminal"), ("KRT5", "basal"), ("KRT14", "basal"),
                ("FOXC1", "basal"), ("MKI67", "prolifération"), ("BIRC5", "prolifération"),
                ("CCNB1", "prolifération")]


def normal_ref_metrics(model, X, labels, col_nodes, sets: dict, tgt, ref_drugs, dis_t, drg_t, seed=0):
    """
    Every metric of one configuration, real signatures vs the null controls, with ONE PageRank
    per condition: signature content, sub-goal 1 (breast disease), sub-goal 2 (breast drugs),
    patient specificity (AUROC per subtype target).
    ---
    Input:
    - model (type:PatientToDrugModel): Fitted model
    - X (type:numpy.ndarray): Expression matrix (patients x genes)
    - labels (type:numpy.ndarray): Subtype of every patient
    - col_nodes (type:numpy.ndarray): Global node index of every gene column
    - sets (type:dict): Reference gene lists (output of reference_sets)
    - tgt (type:numpy.ndarray): Positions of the target ('breast') diseases
    - ref_drugs (type:numpy.ndarray): Positions of the reference drugs
    - dis_t (type:list): Output of disease_targets
    - drg_t (type:list): Output of drug_targets
    - seed (type:int): Random seed of the controls
    ---
    Output:
    - summary(type:pandas.DataFrame): One row per condition
    - per_patient(type:pandas.DataFrame): Best breast disease rank and reference drug rank per patient
    - spec(type:pandas.DataFrame): Output of specificity_metrics
    """
    conditions = null_conditions(model, X, seed)
    preds = {c: model.predict(X, seeds=s) for c, s in conditions.items()}
    rows, pp = [], []
    for cond, pred in preds.items():
        D, M = pred["disease_scores"], pred["drug_scores"]
        best = best_target_rank(D, tgt) if len(tgt) else np.full(len(X), np.nan)
        drug_med = np.median(rank_matrix(M)[:, ref_drugs], axis=1) if len(ref_drugs) else np.full(len(X), np.nan)
        rows.append({"condition": cond,
                     **{f"pct_{s}": 100 * float(fractions(conditions[cond], col_nodes, m).mean())
                        for s, m in sets.items()},
                     **hit_rate(D, tgt), "breast_rank_median": float(np.median(best)),
                     **drug_ranks(M, ref_drugs)})
        pp.append(pd.DataFrame({"condition": cond, "subtype": labels, "best_breast_rank": best,
                                "ref_drug_rank": drug_med}))
    spec = specificity_metrics(model, X, labels, dis_t, drg_t, tgt, seed=seed, preds=preds)
    return pd.DataFrame(rows), pd.concat(pp, ignore_index=True), spec


def marker_table(X, labels, gene_names, extractors: dict, markers=MARKER_GENES) -> pd.DataFrame:
    """
    For every marker gene and subtype: median z-score with each reference, and % of the
    patients whose signature contains the gene.
    ---
    Input:
    - X (type:numpy.ndarray): Expression matrix (patients x genes)
    - labels (type:numpy.ndarray): Subtype of every patient
    - gene_names (type:numpy.ndarray): Gene symbol of every column
    - extractors (type:dict): Reference name -> fitted SignatureExtractor (its z-scores and signature)
    - markers (type:list): (gene, group) pairs
    ---
    Output:
    - table(type:pandas.DataFrame): ref, gene, group, subtype, median_z, pct_in_signature
    """
    upper = pd.Series(np.asarray(gene_names).astype(str)).str.upper().to_numpy()
    groups = [st for st in ["LumA", "LumB", "Her2", "Basal", "Normal"] if st in set(labels)]
    groups += sorted(set(labels) - set(groups))
    rows = []
    for ref, ext in extractors.items():
        Z = zscore(X, ext.mean_, ext.std_)[0]
        in_sig = np.zeros(X.shape, dtype=bool)
        np.put_along_axis(in_sig, ext.transform(X), True, axis=1)
        for gene, grp in markers:
            j = np.where(upper == gene)[0]
            if not len(j):
                continue
            for st in groups:
                m = labels == st
                rows.append({"ref": ref, "gene": gene, "group": grp, "subtype": st,
                             "median_z": float(np.median(Z[m, j[0]])),
                             "pct_in_signature": 100 * float(in_sig[m, j[0]].mean())})
    return pd.DataFrame(rows)


#######################################################################################################
#------------ 11. Diagnostic of the signature selection (normal tissue reference) --------------------#
#######################################################################################################
# With the normal tissue as reference the z-scores carry the right biology (ERBB2 up in Her2,
# ESR1 lost in Basal, proliferation up...), but these genes almost never reach the top-k:
# other genes have even more extreme z-scores. Here: which genes dominate, and which selection
# settings (std floor, expression filter, k) bring the marker genes back into the signatures.
# Cheap: no PageRank in the grid; the PageRank is only run afterwards on a few settings.
MARKER_EXPECTED = [("ERBB2", ["Her2"]), ("GRB7", ["Her2"]), ("ESR1", ["LumA", "LumB"]), ("PGR", ["LumA", "LumB"]),
                   ("FOXA1", ["LumA", "LumB"]), ("GATA3", ["LumA", "LumB"]), ("FOXC1", ["Basal"]),
                   ("MKI67", ["LumB", "Her2", "Basal"]), ("BIRC5", ["LumB", "Her2", "Basal"]),
                   ("CCNB1", ["LumB", "Her2", "Basal"])]


def signature_grid(X, X_ref, labels, gene_names, sets: dict, ks=(100, 300), floors=(0.0, 0.1, 0.25, 0.5),
                   min_exprs=(0.0, 0.25, 0.5), mode="up", expected=MARKER_EXPECTED) -> pd.DataFrame:
    """
    For every selection setting: content of the signatures (known breast genes, enrichment over
    chance), recall of the marker genes in the subtypes where they are expected, subtype
    specificity of the signatures (Jaccard within - between) and number of distinct genes used.
    ---
    Input:
    - X (type:numpy.ndarray): Tumours (patients x genes)
    - X_ref (type:numpy.ndarray): Normal tissue (samples x genes)
    - labels (type:numpy.ndarray): Subtype of every patient
    - gene_names (type:numpy.ndarray): Gene symbol of every column
    - sets (type:dict): Reference gene lists (output of reference_sets)
    - ks (type:tuple): Signature sizes
    - floors (type:tuple): Values of std_floor_q
    - min_exprs (type:tuple): Values of min_expr (quantile of the mean expression in the NORMAL tissue)
    - mode (type:str): 'up', 'abs' or 'down'
    - expected (type:list): (marker gene, subtypes where it should be in the signature)
    ---
    Output:
    - grid(type:pandas.DataFrame): One row per (std_floor_q, min_expr, k)
    """
    upper = pd.Series(np.asarray(gene_names).astype(str)).str.upper().to_numpy()
    pairs = [(np.where(upper == g)[0], np.isin(labels, sts)) for g, sts in expected]
    pairs = [(j[0], m) for j, m in pairs if len(j) and m.any()]
    rows = []
    for floor, me in product(floors, min_exprs):
        ext = SignatureExtractor(max(ks), mode, me, floor).fit(X_ref)
        idx_all = ext.transform(X)  # sorted by decreasing score: the top-k = the first k columns
        for k in ks:
            B = np.zeros(X.shape, dtype=bool)
            np.put_along_axis(B, idx_all[:, :k], True, axis=1)
            r = {"std_floor_q": floor, "min_expr": me, "k": k}
            for s, mask in sets.items():
                r[f"pct_{s}"] = 100 * float(B[:, mask].sum(axis=1).mean()) / k
                chance = 100 * float(mask[ext.keep_].mean())  # % expected with random allowed genes
                r[f"enrich_{s}"] = r[f"pct_{s}"] / chance if chance > 0 else np.nan
            r["marker_recall"] = 100 * float(np.mean([B[m, j].mean() for j, m in pairs])) if pairs else np.nan
            r["subtype_spec"] = _specificity_from_sim(jaccard_from_binary(B), labels)
            r["genes_used"] = int(B.any(axis=0).sum())
            rows.append(r)
        print(f"  std_floor_q={floor:<5g} min_expr={me:<5g} fait")
    return pd.DataFrame(rows)


def dominant_genes(X, ext, gene_names, sets: dict, n: int = 40) -> pd.DataFrame:
    """
    Genes that come back most often in the signatures of a fitted extractor, with what explains
    their z-score: expression in the tumours and in the normal tissue, and the normal std.
    ---
    Input:
    - X (type:numpy.ndarray): Tumours (patients x genes)
    - ext (type:SignatureExtractor): Extractor fitted on the normal tissue
    - gene_names (type:numpy.ndarray): Gene symbol of every column
    - sets (type:dict): Reference gene lists
    - n (type:int): Number of genes returned
    ---
    Output:
    - tops(type:pandas.DataFrame): gene, pct_patients, median_z, mean_tumour, mean_normal, std_normal, in_<list>
    """
    Z = zscore(X, ext.mean_, ext.std_)[0]
    idx = ext.transform(X)
    counts = np.bincount(idx.ravel(), minlength=X.shape[1])
    in_sig = np.zeros(X.shape, dtype=bool)
    np.put_along_axis(in_sig, idx, True, axis=1)
    rows = []
    for j in np.argsort(-counts)[:n]:
        rows.append({"gene": gene_names[j], "pct_patients": round(100 * counts[j] / len(X), 1),
                     "median_z": round(float(np.median(Z[in_sig[:, j], j])), 1),
                     "mean_tumour": round(float(X[:, j].mean()), 2), "mean_normal": round(float(ext.mean_[j]), 2),
                     "std_normal": round(float(ext.std_[j]), 3),
                     **{f"in_{s}": bool(m[j]) for s, m in sets.items()}})
    return pd.DataFrame(rows)


def target_disease_report(kg, graph) -> pd.DataFrame:
    """
    For every subtype target: the matching diseases of the WHOLE graph, whether they are in the
    diffusion graph (otherwise the PageRank cannot score them) and their number of genes.
    ---
    Input:
    - kg (type:KnowledgeGraph): Knowledge graph
    - graph (type:PPRGraph): Diffusion graph
    ---
    Output:
    - report(type:pandas.DataFrame): target, disease, in_diffusion_graph, n_genes
    """
    dis = kg.nodes_of_type(DISEASE)
    names = pd.Series(kg.names(dis).astype(str)).str.lower()
    rows = []
    for name, _, patterns in DISEASE_TARGETS_BRCA:
        hit = names.apply(lambda s: any(p in s for p in patterns))
        hit &= names.str.contains("breast")
        for node, nm in zip(dis[hit.to_numpy()], names[hit]):
            loc = graph.local_of[node]
            rows.append({"target": name, "disease": nm, "in_diffusion_graph": bool(loc >= 0),
                         "n_genes": int(graph.degree[loc]) if loc >= 0 else 0})
    return pd.DataFrame(rows)


#############################################################################################
#------------ 12. Where is the patient's information lost? (bottleneck) --------------------#
#############################################################################################
# At every stage of the pipeline (expression -> signature -> disease scores -> pseudo-disease ->
# drug scores) two questions, for the real signatures and for the null controls:
#   (a) is the PAM50 subtype still predictable from this stage? (cross-validated balanced accuracy,
#       same classifier at every stage: standardisation + PCA(50) + logistic regression)
#   (b) do the patients still get different outputs? (mean Spearman correlation between patients;
#       1 = every patient gets the same vector)
# The stage where the real curve joins the control curves is where the information disappears.
# Plus the decoder alone: rank of the breast drugs when it receives REAL disease nodes.
# Can the TxGNN decoder rank the breast cancer drugs when it receives a REAL disease
# node? If so, a bad ranking in the pipeline comes from the pseudo-disease.
DECODER_NODES = {
    "nœud 'hereditary breast ovarian cancer syndrome'": "hereditary breast ovarian cancer syndrome",
    "nœud 'breast cancer'": "breast cancer",
    "nœud 'HER2 positive breast carcinoma'": "HER2 positive breast carcinoma",
}
STAGES = [("expression", "1. expression"), ("signature", "2. signature"),
          ("diseases", "3. maladies\n(PageRank)"), ("pseudo", "4. pseudo-\nmaladie"),
          ("drugs", "5. médica-\nments")]


def stage_classifier(n_features: int, n_comp: int = 50):
    """
    Same classifier at every stage, so that the stages are compared fairly: standardisation,
    PCA (fitted inside the training fold) and balanced logistic regression.
    ---
    Input:
    - n_features (type:int): Number of features of the stage
    - n_comp (type:int): Number of principal components
    ---
    Output:
    - clf(type:sklearn.pipeline.Pipeline): Unfitted classifier
    """
    return make_pipeline(StandardScaler(), PCA(n_components=min(n_comp, n_features), random_state=0),
                         LogisticRegression(max_iter=3000, C=0.1, class_weight="balanced"))


def stage_accuracy(F: np.ndarray, labels: np.ndarray, n_splits: int = 5, seed: int = 0) -> float:
    """
    Cross-validated balanced accuracy of the PAM50 subtype predicted from one stage.
    ---
    Input:
    - F (type:numpy.ndarray): Representation of the patients at this stage (patients x features)
    - labels (type:numpy.ndarray): Subtype of every patient
    - n_splits (type:int): Number of folds
    - seed (type:int): Random seed
    ---
    Output:
    - bacc(type:float): Balanced accuracy (chance = 1 / number of subtypes)
    """
    F = np.nan_to_num(np.asarray(F, dtype=np.float64))
    F = F[:, F.std(axis=0) > 0]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    pred = cross_val_predict(stage_classifier(F.shape[1]), F, labels, cv=skf)
    return float(balanced_accuracy_score(labels, pred))


def patient_similarity(F: np.ndarray, n: int = 300, seed: int = 0) -> float:
    """
    Mean Spearman correlation between the vectors of two different patients (1 = identical outputs).
    ---
    Input:
    - F (type:numpy.ndarray): Representation of the patients (patients x features)
    - n (type:int): Number of patients sampled
    - seed (type:int): Random seed
    ---
    Output:
    - rho(type:float): Mean correlation over the pairs of patients
    """
    idx = np.random.default_rng(seed).choice(len(F), min(n, len(F)), replace=False)
    R = rankdata(np.asarray(F, dtype=np.float64)[idx], axis=1)
    C = np.corrcoef(R)
    return float(C[~np.eye(len(C), dtype=bool)].mean())


def bottleneck_metrics(model, X, labels, col_nodes, ref_drugs, rel, seed=0) -> tuple:
    """
    Accuracy and between-patient similarity at every stage, real signatures vs null controls,
    and the decoder rank of the breast drugs obtained from the pipeline's pseudo-diseases.
    ---
    Input:
    - model (type:PatientToDrugModel): Fitted model
    - X (type:numpy.ndarray): Expression matrix (patients x genes)
    - labels (type:numpy.ndarray): Subtype of every patient
    - col_nodes (type:numpy.ndarray): Global node index of every gene column
    - ref_drugs (type:numpy.ndarray): Positions of the reference (breast) drugs
    - rel (type:numpy.ndarray or None): 'indication' relation vector
    - seed (type:int): Random seed of the controls
    ---
    Output:
    - stages(type:pandas.DataFrame): condition, stage, balanced_accuracy, similarity
    - decoder(type:pandas.DataFrame): condition, median_rank (breast drugs, raw decoder on the pseudo-disease)
    """
    pos_of = {g: i for i, g in enumerate(col_nodes)}
    rows, dec = [], []
    rows.append({"condition": "real", "stage": "expression", "balanced_accuracy": stage_accuracy(X, labels),
                 "similarity": patient_similarity(X)})
    for cond, seeds in null_conditions(model, X, seed).items():
        pred = model.predict(X, seeds=seeds)
        B = np.zeros(X.shape, dtype=np.float32)
        for i, s in enumerate(seeds):
            B[i, [pos_of[g] for g in s]] = 1.0
        feats = {"signature": B, "diseases": disease_features(pred["disease_scores"]),
                 "pseudo": pred["pseudo"], "drugs": pred["drug_scores"]}
        for stage, F in feats.items():
            rows.append({"condition": cond, "stage": stage, "balanced_accuracy": stage_accuracy(F, labels),
                         "similarity": patient_similarity(F)})
        if len(ref_drugs):
            S, _ = score_drugs(model.kg, pred["pseudo"], rel)  # raw decoder, as for the real nodes
            dec.append({"condition": cond, "median_rank": float(np.median(np.median(rank_matrix(S)[:, ref_drugs],
                                                                                    axis=1)))})
        print(f"  {cond:<15} fait")
    return pd.DataFrame(rows), pd.DataFrame(dec)


def decoder_real_nodes(kg, ref_drugs, rel, target="breast", n_random=200, nodes=DECODER_NODES) -> pd.DataFrame:
    """
    Median rank of the reference drugs when the decoder receives REAL disease nodes (no
    pseudo-disease): the named nodes, the mean of all target nodes, and random diseases.
    Nodes absent from the graph are skipped.
    ---
    Input:
    - kg (type:KnowledgeGraph): Knowledge graph
    - ref_drugs (type:numpy.ndarray): Positions of the reference drugs
    - rel (type:numpy.ndarray or None): 'indication' relation vector
    - target (type:str): Pattern of the target diseases
    - n_random (type:int): Number of random diseases
    - nodes (type:dict): Label -> disease name
    ---
    Output:
    - res(type:pandas.DataFrame): input, kind ('vrai nœud' / 'hasard'), median_rank
    """
    def med(H):
        S, _ = score_drugs(kg, np.atleast_2d(H), rel)
        return np.median(rank_matrix(S)[:, ref_drugs], axis=1)

    rows = []
    for lab, name in nodes.items():
        try:
            rows.append({"input": lab, "kind": "vrai nœud", "median_rank": float(med(kg.embed([find_disease(kg, name)]))[0])})
        except ValueError:
            continue
    dis = kg.nodes_of_type(DISEASE)
    tg = dis[np.char.find(np.char.lower(kg.names(dis).astype(str)), target.lower()) >= 0]
    if len(tg):
        rows.append({"input": f"moyenne des {len(tg)} nœuds « {target} »", "kind": "vrai nœud",
                     "median_rank": float(med(kg.embed(tg).mean(axis=0))[0])})
    rnd = np.random.default_rng(0).choice(dis, min(n_random, len(dis)), replace=False)
    rows.append({"input": f"maladie au hasard (médiane de {len(rnd)})", "kind": "hasard",
                 "median_rank": float(np.median(med(kg.embed(rnd))))})
    return pd.DataFrame(rows)


###########################################################################################################
#------------ 13. Anchored variant retested (real disease node + patient's deviation) --------------------#
###########################################################################################################
# The bottleneck figure shows that the pseudo-disease behaves like a random disease for the decoder,
# while some REAL breast nodes rank the breast drugs much better. The anchored variant starts from a
# real node and moves it with the patient's own deviation:
#     h_patient = unit(h_anchor) + lam * (pseudo - cohort_mean) / mean_deviation_norm
# lam = 0: every patient gets the anchor (same drugs for all: good ranks, NO personalisation).
# The real question: for lam > 0, does the patient's deviation do better than the deviation of
# random genes (null controls)? The PageRank runs once per condition, the anchors are replayed.
def predict_subtypes_cv(X: np.ndarray, labels: np.ndarray, n_splits: int = 5, seed: int = 0) -> np.ndarray:
    """
    PAM50 subtype predicted from expression OUT OF FOLD (honest anchor: the true PAM50 is not used).
    ---
    Input:
    - X (type:numpy.ndarray): Expression matrix (patients x genes)
    - labels (type:numpy.ndarray): True subtypes
    - n_splits (type:int): Number of folds
    - seed (type:int): Random seed
    ---
    Output:
    - pred(type:numpy.ndarray): Predicted subtype of every patient
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.01, class_weight="balanced"))
    return cross_val_predict(clf, X, labels, cv=skf)


def list_similarity(drug_scores: np.ndarray, top: int = 20) -> float:
    """
    Mean Jaccard between the top-N drug lists of two different patients (1 = same list for everyone).
    ---
    Input:
    - drug_scores (type:numpy.ndarray): Matrix (patients x drugs)
    - top (type:int): Size of the top-N lists
    ---
    Output:
    - sim(type:float): Mean Jaccard over the pairs of patients
    """
    sim = jaccard_from_binary(top_n_binary(drug_scores, top))
    return float(sim[~np.eye(len(sim), dtype=bool)].mean())


def anchor_comparison(model, X, labels, drg_t, ref_drugs, anchors: dict, lams, seed: int = 0, top: int = 20):
    """
    Compare the pipeline without anchor and the anchored variants (every anchor x lam), real
    signatures vs null controls: rank of the breast drugs, drug specificity (AUROC anti-HER2 /
    hormono) and similarity of the drug lists between patients.
    ---
    Input:
    - model (type:ImprovedPatientToDrugModel): Fitted model WITHOUT anchor
    - X (type:numpy.ndarray): Expression matrix (patients x genes)
    - labels (type:numpy.ndarray): Subtype of every patient
    - drg_t (type:list): Output of drug_targets
    - ref_drugs (type:numpy.ndarray): Positions of the reference (breast) drugs
    - anchors (type:dict): Anchor name -> subtypes used for the anchor (None = 'breast cancer' for all)
    - lams (type:list): Weights of the patient's deviation
    - seed (type:int): Random seed of the controls
    - top (type:int): Size of the top-N drug lists
    ---
    Output:
    - summary(type:pandas.DataFrame): anchor, lam, condition, median_rank, recall@k, list_similarity
    - spec(type:pandas.DataFrame): Output of specificity_metrics with 'anchor', 'lam' and 'config' columns
    """
    preds = {c: model.predict(X, seeds=s) for c, s in null_conditions(model, X, seed).items()}
    base = preds["real"]["pseudo"]
    center = base.mean(axis=0)  # centre and scale of the REAL patients, also used for the controls
    scale = float(np.linalg.norm(base - center, axis=1).mean()) + 1e-12

    def drugs_of(pseudo):
        """
        Decoder + the same drug correction as the model.
        ---
        Input:
        - pseudo (type:numpy.ndarray): (Anchored) pseudo-disease embeddings
        ---
        Output:
        - S(type:numpy.ndarray): Drug scores (patients x drugs)
        """
        S, _ = score_drugs(model.kg, pseudo, model.rel)
        if getattr(model, "drug_correct", "none") == "null_z":
            S = (S - model.drug_mean_) / model.drug_std_
        return S

    variants = {("sans ancre", np.nan): {c: p["drug_scores"] for c, p in preds.items()}}
    for a_name, sts in anchors.items():
        A = anchor_embeddings(model.kg, len(X), sts)
        for lam in lams:
            variants[(a_name, lam)] = {c: drugs_of(anchored_pseudo(A, p["pseudo"], center, scale, lam))
                                       for c, p in preds.items()}
        print(f"  ancre '{a_name}' : {len(lams)} valeurs de lam faites")
    rows, specs = [], []
    for (a_name, lam), Ms in variants.items():
        for cond, M in Ms.items():
            rows.append({"anchor": a_name, "lam": lam, "condition": cond, **drug_ranks(M, ref_drugs),
                         "list_similarity": list_similarity(M, top)})
        sp = specificity_metrics(model, X, labels, [], drg_t, np.array([], dtype=int), seed=seed,
                                 preds={c: {"disease_scores": preds[c]["disease_scores"], "drug_scores": M}
                                        for c, M in Ms.items()})
        name = a_name if np.isnan(lam) else f"{a_name} λ={lam:g}"
        specs.append(sp.assign(anchor=a_name, lam=lam, config=name))
    return pd.DataFrame(rows), pd.concat(specs, ignore_index=True)


###########################################################################################################
#------------ 14. Disease vote vs pseudo-disease (drug scores without pseudo-disease) --------------------#
###########################################################################################################
# ONE fitted model, ONE PageRank per condition (real, random genes, same-degree genes): every method
# only changes the last step (disease scores -> drug scores), so the comparison is exact.
#     pseudo-maladie (avant)      : decoder on the pseudo-disease (emb_mode of the model)
#     vote linéaire               : weighted sum of the decoder scores (ablation: = pseudo-disease 'diseases')
#     vote par rangs (n maladies) : every disease ranks the drugs, reciprocal rank fusion (model.py 4 ter)
VOTE_PSEUDO = "pseudo-maladie (avant)"
CEILING_NODE = "breast cancer"


def vote_method_scores(model, preds: dict, ns, with_linear: bool = True) -> dict:
    """
    Drug scores of every method and condition, from the SAME disease scores.
    ---
    Input:
    - model (type:ImprovedPatientToDrugModel): Fitted model with drug_method='pseudo' (drug_correct='null_z' advised)
    - preds (type:dict): Condition -> output of model.predict
    - ns (type:list): Numbers of voting diseases tested with the rank vote
    - with_linear (type:bool): Also the linear vote (ablation)
    ---
    Output:
    - scores(type:dict): Method name -> (kind, number of voting diseases, {condition -> drug scores})
    """
    null_z = getattr(model, "drug_correct", "none") == "null_z"

    def vote(D, n, agg):
        return vote_drug_scores(model.kg, model.graph, D, model.rel, model.drug_mean_ if null_z else None,
                                model.drug_std_ if null_z else None, n=n, agg=agg)[0]

    out = {VOTE_PSEUDO: ("pseudo", model.top_n, {c: p["drug_scores"] for c, p in preds.items()})}
    if with_linear:
        out[f"vote linéaire ({model.top_n} maladies)"] = (
            "linear", model.top_n, {c: vote(p["disease_scores"], model.top_n, "linear") for c, p in preds.items()})
    for n in ns:
        out[f"vote par rangs ({n} maladies)"] = ("rrf", n, {c: vote(p["disease_scores"], n, "rrf")
                                                            for c, p in preds.items()})
        print(f"  vote par rangs, {n} maladies : fait", flush=True)
    return out


def vote_ceiling_rank(model, ref_drugs, node: str = CEILING_NODE) -> float:
    """
    Median rank of the reference drugs when the decoder receives the REAL node 'breast cancer'
    (same hub correction as the model): what a perfect 'this is a breast cancer' input gives.
    ---
    Input:
    - model (type:ImprovedPatientToDrugModel): Fitted model
    - ref_drugs (type:numpy.ndarray): Positions of the reference drugs
    - node (type:str): Name of the disease node
    ---
    Output:
    - rank(type:float): Median rank (NaN if the node is absent)
    """
    try:
        h = unit(model.kg.embed([find_disease(model.kg, node)]))
    except ValueError:
        return np.nan
    S, _ = score_drugs(model.kg, h, model.rel)
    if getattr(model, "drug_correct", "none") == "null_z":
        S = (S - model.drug_mean_) / model.drug_std_
    return float(np.median(rank_matrix(S)[0, ref_drugs]))


def vote_comparison(model, X, labels, drg_t, ref_drugs, ns=(10, 50), seed: int = 0, top: int = 20,
                    with_linear: bool = True):
    """
    Pseudo-disease vs disease vote, real signatures vs null controls: rank of the breast drugs,
    drug specificity (AUROC anti-HER2 / hormono), PAM50 subtype found back from the drug scores
    and similarity of the drug lists between patients.
    ---
    Input:
    - model (type:ImprovedPatientToDrugModel): Fitted model with drug_method='pseudo'
    - X (type:numpy.ndarray): Expression matrix (patients x genes)
    - labels (type:numpy.ndarray): Subtype of every patient
    - drg_t (type:list): Output of drug_targets
    - ref_drugs (type:numpy.ndarray): Positions of the reference (breast) drugs
    - ns (type:list): Numbers of voting diseases tested with the rank vote
    - seed (type:int): Random seed of the controls (0 = same controls as the other experiments)
    - top (type:int): Size of the top-N drug lists
    - with_linear (type:bool): Also the linear vote (ablation)
    ---
    Output:
    - summary(type:pandas.DataFrame): method, kind, n_vote, condition, median_rank, recall@k, list_similarity, bacc_drugs
    - spec(type:pandas.DataFrame): Output of specificity_metrics with 'config' (= method), 'kind' and 'n_vote' columns
    """
    preds = {c: model.predict(X, seeds=s) for c, s in null_conditions(model, X, seed).items()}
    rows, specs = [], []
    for method, (kind, n_vote, Ms) in vote_method_scores(model, preds, ns, with_linear).items():
        for cond, M in Ms.items():
            rows.append({"method": method, "kind": kind, "n_vote": n_vote, "condition": cond,
                         **drug_ranks(M, ref_drugs),
                         "list_similarity": list_similarity(M, top), "bacc_drugs": stage_accuracy(M, labels)})
        sp = specificity_metrics(model, X, labels, [], drg_t, np.array([], dtype=int), seed=seed,
                                 preds={c: {"disease_scores": preds[c]["disease_scores"], "drug_scores": M}
                                        for c, M in Ms.items()})
        specs.append(sp.assign(config=method, kind=kind, n_vote=n_vote))
        print(f"=== {method} : métriques faites", flush=True)
    return pd.DataFrame(rows), pd.concat(specs, ignore_index=True)


##################################################################################################################
#------------ 15. Which PageRank? (degree correction x restart probability x small diseases) --------------------#
##################################################################################################################
# The vote showed that the decoder ranks the breast drugs well from the REAL 'breast cancer' node,
# but badly from the diseases chosen by the PageRank: the problem is upstream, in the disease scores.
# Suspect: 'stationary' divides the score by the degree, so a disease with 1-2 genes that touches one
# signature gene gets a huge score. Settings tested:
#     correction       'stationary' (/ degree, current), 'stationary_sqrt' (/ sqrt(degree)),
#                      'null_z' (z-score against degree-matched random signatures)
#     alpha            restart probability (0.15 = long walks through the hubs, 0.5 = stays local)
#     min_disease_genes diseases linked to fewer genes never ranked first
# The correction and min_disease_genes are applied AFTER the diffusion: ONE PageRank per alpha and
# condition, every correction is replayed on it (identical to the model, checked in the tests).
# Choice (sub-goal 1 only, never on the drugs, always against the controls):
#     score = (hit@10 real - best control) + mean over the subtype targets of (AUROC real - max(best control, 0.5))
# A control below 0.5 is not 'good news' for the real signature: it is counted as 0.5 (no specificity).
DEGREE_CORRECTIONS = {"stationary": ("stationary", 1.0), "stationary_sqrt": ("stationary", 0.5),
                      "null_z": ("null_z", 1.0)}


def ppr_setting_name(correction: str, alpha: float, min_genes: int) -> str:
    """
    Short readable name of a PageRank setting.
    ---
    Input:
    - correction (type:str): Key of DEGREE_CORRECTIONS
    - alpha (type:float): Restart probability
    - min_genes (type:int): min_disease_genes
    ---
    Output:
    - name(type:str): e.g. 'null_z, α=0.5, ≥3 gènes'
    """
    return f"{correction}, α={alpha:g}" + (f", ≥{min_genes} gènes" if min_genes > 0 else "")


def ppr_model_kwargs(correction: str, alpha: float, min_genes: int) -> dict:
    """
    Model settings (ImprovedPatientToDrugModel) of a PageRank setting.
    ---
    Input:
    - correction (type:str): Key of DEGREE_CORRECTIONS
    - alpha (type:float): Restart probability
    - min_genes (type:int): min_disease_genes
    ---
    Output:
    - kw(type:dict): degree_correct, degree_power, alpha, min_disease_genes
    """
    mode, power = DEGREE_CORRECTIONS[correction]
    return {"degree_correct": mode, "degree_power": power, "alpha": alpha, "min_disease_genes": min_genes}


def degree_null_stats(model, X, alpha: float):
    """
    Mean / std of every raw disease score for degree-matched null signatures: model._fit_null with
    another restart probability (same patients, same genes, same weights, same seed).
    ---
    Input:
    - model (type:PatientToDrugModel): Fitted model
    - X (type:numpy.ndarray): Expression matrix (patients x genes)
    - alpha (type:float): Restart probability
    ---
    Output:
    - mean(type:numpy.ndarray), std(type:numpy.ndarray): One value per disease
    """
    rng = np.random.default_rng(model.seed)
    real = model.seeds(X)
    pick = rng.choice(len(real), min(model.n_null, len(real)), replace=False)
    pool = model.col_nodes[model.extractor.keep_]
    gdeg = model.graph.degree[model.graph.local_of[pool]]
    null = make_null_seeds("degree_matched", [real[i] for i in pick], pool, gdeg, seed=model.seed)
    # weights of the DRAWN genes, as in model._fit_null and null_conditions
    raw = personalized_pagerank(model.graph, null, alpha, degree_correct="none",
                                seed_weights=model.seed_weights_of(X[pick], null))
    return raw.mean(axis=0), raw.std(axis=0) + 1e-12


def corrected_scores(raw: np.ndarray, graph, correction: str, null_stats=None, min_genes: int = 0) -> np.ndarray:
    """
    Disease scores of a setting from the raw PageRank scores (same formulas as the model).
    ---
    Input:
    - raw (type:numpy.ndarray): Raw PageRank scores (patients x diseases), degree_correct='none'
    - graph (type:PPRGraph): Diffusion graph
    - correction (type:str): Key of DEGREE_CORRECTIONS
    - null_stats (type:tuple or None): Output of degree_null_stats (for 'null_z')
    - min_genes (type:int): Diseases with fewer genes set to the row minimum
    ---
    Output:
    - D(type:numpy.ndarray): Corrected disease scores
    """
    mode, power = DEGREE_CORRECTIONS[correction]
    if mode == "stationary":
        stationary = graph.degree[graph.disease_local] / graph.degree.sum()
        D = raw / np.maximum(stationary, 1e-12)[None, :] ** power
    else:
        D = (raw - null_stats[0]) / null_stats[1]
    ok = graph.degree[graph.disease_local] >= min_genes
    return D if ok.all() else np.where(ok[None, :], D, D.min(axis=1, keepdims=True))


def pagerank_grid(model, X, labels, tgt, dis_t, ref_drugs=None, alphas=(0.15, 0.5),
                  corrections=tuple(DEGREE_CORRECTIONS), min_genes=(0, 3), n_vote: int = 10, seed: int = 0):
    """
    Every PageRank setting, real signatures vs null controls: sub-goal 1 (breast disease in the top 10,
    rank of the first breast disease, AUROC per subtype target), size of the top diseases, degree bias,
    and (information only) rank of the breast drugs with the rank vote.
    ---
    Input:
    - model (type:ImprovedPatientToDrugModel): Fitted model (signature, weights and drug null are reused)
    - X (type:numpy.ndarray): Expression matrix (patients x genes)
    - labels (type:numpy.ndarray): Subtype of every patient
    - tgt (type:numpy.ndarray): Positions of the 'breast' diseases
    - dis_t (type:list): Output of disease_targets
    - ref_drugs (type:numpy.ndarray or None): Positions of the breast drugs (None = no vote column)
    - alphas (type:tuple): Restart probabilities
    - corrections (type:tuple): Keys of DEGREE_CORRECTIONS
    - min_genes (type:tuple): Values of min_disease_genes
    - n_vote (type:int): Number of voting diseases for the drug column
    - seed (type:int): Random seed of the controls (0 = same controls as the other experiments)
    ---
    Output:
    - res(type:pandas.DataFrame): One row per setting and condition
    - spec(type:pandas.DataFrame): Output of specificity_metrics with a 'config' column
    """
    g = model.graph
    n_genes = g.degree[g.disease_local]
    conditions = null_conditions(model, X, seed)
    # weights of the genes of each condition: the controls start with the z of the genes drawn
    weights = {c: model.seed_weights_of(X, s) for c, s in conditions.items()}
    null_z = getattr(model, "drug_correct", "none") == "null_z"
    rows, specs = [], []
    for alpha in alphas:
        raws = {c: personalized_pagerank(g, s, alpha, degree_correct="none", seed_weights=weights[c])
                for c, s in conditions.items()}
        stats = degree_null_stats(model, X, alpha) if "null_z" in corrections else None
        print(f"  PageRank α={alpha:g} : fait", flush=True)
        for corr, mg in product(corrections, min_genes):
            name = ppr_setting_name(corr, alpha, mg)
            preds = {}
            for c, raw in raws.items():
                D = corrected_scores(raw, g, corr, stats, mg)
                top = top_k_indices(D, 10)
                r = {"config": name, "correction": corr, "alpha": alpha, "min_disease_genes": mg, "condition": c,
                     **hit_rate(D, tgt),
                     "breast_rank_median": float(np.median(best_target_rank(D, tgt))) if len(tgt) else np.nan,
                     "top10_genes_median": float(np.median(n_genes[top])),
                     "degree_bias_rho": degree_bias(disease_frequency(D, np.arange(len(n_genes)), n_genes, 10))}
                if ref_drugs is not None and len(ref_drugs):
                    M = vote_drug_scores(model.kg, g, D, model.rel, model.drug_mean_ if null_z else None,
                                         model.drug_std_ if null_z else None, n=n_vote)[0]
                    r["vote_median_rank"] = drug_ranks(M, ref_drugs)["median_rank"]
                rows.append(r)
                preds[c] = {"disease_scores": D, "drug_scores": None}
            sp = specificity_metrics(model, X, labels, dis_t, [], np.array([], dtype=int), seed=seed, preds=preds)
            specs.append(sp.assign(config=name))
            print(f"    {name:<32} fait", flush=True)
    return pd.DataFrame(rows), pd.concat(specs, ignore_index=True)


def real_top_diseases(model, X, n: int = 10) -> np.ndarray:
    """
    Top-n disease positions of the real patients for a fitted model.
    ---
    Input:
    - model (type:PatientToDrugModel): Fitted model
    - X (type:numpy.ndarray): Expression matrix (patients x genes)
    - n (type:int): Size of the top lists
    ---
    Output:
    - top(type:numpy.ndarray): Matrix (patients x n) of disease positions
    """
    return top_k_indices(model.disease_scores(model.seeds(X), model.seed_weights(X)), n)


def pagerank_choice(res: pd.DataFrame, spec: pd.DataFrame) -> pd.DataFrame:
    """
    Rank the PageRank settings on sub-goal 1, always against the null controls:
    score = (hit@10 real - best control) + mean over the targets of (AUROC real - max(best control, 0.5)).
    A control below 0.5 is counted as 0.5: it must not make the real signature look better.
    ---
    Input:
    - res (type:pandas.DataFrame): Output of pagerank_grid (res)
    - spec (type:pandas.DataFrame): Output of pagerank_grid (spec)
    ---
    Output:
    - choice(type:pandas.DataFrame): One row per setting, best first
    """
    rows = []
    for name, d in res.groupby("config", sort=False):
        d = d.set_index("condition")
        au = spec[(spec.config == name) & spec["auroc"].notna()].pivot_table(index="target", columns="condition",
                                                                             values="auroc")
        gap_hit = float(d.loc["real", "hit@10"] - d.drop("real")["hit@10"].max())
        ctrl = np.maximum(au.drop(columns="real").max(axis=1), 0.5)
        gap_au = float((au["real"] - ctrl).mean()) if len(au) else 0.0
        rows.append({"config": name, "correction": d.loc["real", "correction"], "alpha": d.loc["real", "alpha"],
                     "min_disease_genes": int(d.loc["real", "min_disease_genes"]),
                     "hit@10_real": float(d.loc["real", "hit@10"]), "gap_hit@10": gap_hit,
                     "auroc_real": float(au["real"].mean()) if len(au) else np.nan, "gap_auroc": gap_au,
                     "score": gap_hit + gap_au, "top10_genes_median": float(d.loc["real", "top10_genes_median"]),
                     **({"vote_median_rank": float(d.loc["real", "vote_median_rank"])}
                        if "vote_median_rank" in d else {})})
    return pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)


def top_disease_table(tops: dict, names, n_genes, configs, n: int = 15) -> pd.DataFrame:
    """
    Diseases that come back most often in the top 10 of the real patients, for a few settings.
    ---
    Input:
    - tops (type:dict): Setting name -> output of real_top_diseases
    - names (type:numpy.ndarray): Name of every disease (columns of the disease scores)
    - n_genes (type:numpy.ndarray): Number of genes of every disease in the diffusion graph
    - configs (type:list): Settings to describe
    - n (type:int): Diseases per setting
    ---
    Output:
    - table(type:pandas.DataFrame): config, disease, pct_patients, n_genes, is_breast
    """
    rows = []
    for cfg in configs:
        top = tops[cfg]
        counts = np.bincount(top.ravel(), minlength=len(names))
        for j in np.argsort(-counts)[:n]:
            rows.append({"config": cfg, "disease": str(names[j]), "pct_patients": 100 * counts[j] / len(top),
                         "n_genes": int(n_genes[j]), "is_breast": "breast" in str(names[j]).lower()})
    return pd.DataFrame(rows)


###########################################################################################
#------------ 16. Three-step summary: PageRank fix, then disease vote --------------------#
###########################################################################################
# One ablation, everything else held constant (PCA shrinked profile, healthy tissue, signed z weights,
# drug null_z). Three steps, each adding ONE change to the previous one:
#     1. original              PageRank 'stationary', alpha 0.15, no gene filter + pseudo-disease
#     2. + PageRank corrige    PageRank 'null_z', alpha 0.5, diseases with >= 3 genes + pseudo-disease
#     3. + vote des maladies   same PageRank, drug scores by the rank vote (NO pseudo-disease)
# Steps 2 and 3 share the same disease scores, so the PageRank runs once for both: any difference
# between them comes from the last step only, and any difference on the disease panels is zero by
# construction (the vote cannot change what the PageRank found).
IMPROVEMENT_STEPS = [
    ("original", ("stationary", 0.15, 0), "pseudo"),
    ("+ PageRank corrigé", ("null_z", 0.5, 3), "pseudo"),
    ("+ vote des maladies", ("null_z", 0.5, 3), "vote"),
]


def improvement_steps(make_model, X, labels, tgt, ref_drugs, dis_t, drg_t, steps=None, vote_n: int = 200,
                      seed: int = 0, top: int = 20):
    """
    Metrics of every step of the ablation, real signatures vs the two null controls.
    ---
    Input:
    - make_model (type:callable): make_model(**ppr_kwargs) -> fitted model (pseudo-disease drugs)
    - X (type:numpy.ndarray): Expression matrix (patients x genes)
    - labels (type:numpy.ndarray): Subtype of every patient
    - tgt (type:numpy.ndarray): Positions of the 'breast' diseases
    - ref_drugs (type:numpy.ndarray): Positions of the breast cancer drugs
    - dis_t (type:list): Output of disease_targets
    - drg_t (type:list): Output of drug_targets
    - steps (type:list or None): (name, PageRank settings, 'pseudo' or 'vote'); None = IMPROVEMENT_STEPS
    - vote_n (type:int): Number of diseases that vote at the 'vote' step
    - seed (type:int): Random seed of the controls (0 = same controls as the other experiments)
    - top (type:int): Size of the top-N drug lists
    ---
    Output:
    - summary(type:pandas.DataFrame): step, condition, hit@k, breast_rank_median, median_rank,
      recall@k, list_similarity, bacc_drugs
    - spec(type:pandas.DataFrame): Output of specificity_metrics with a 'config' column (= step)
    """
    steps = IMPROVEMENT_STEPS if steps is None else steps
    rows, specs, cache = [], [], {}
    for name, ppr, drug in steps:
        if ppr not in cache:  # one PageRank per distinct setting, shared by the steps that reuse it
            m = make_model(**ppr_model_kwargs(*ppr))
            cache[ppr] = (m, {c: m.predict(X, seeds=s) for c, s in null_conditions(m, X, seed).items()})
        model, preds = cache[ppr]
        null_z = getattr(model, "drug_correct", "none") == "null_z"
        Ms = {}
        for c, p in preds.items():
            Ms[c] = p["drug_scores"] if drug == "pseudo" else vote_drug_scores(
                model.kg, model.graph, p["disease_scores"], model.rel,
                model.drug_mean_ if null_z else None, model.drug_std_ if null_z else None, n=vote_n)[0]
        for c, M in Ms.items():
            D = preds[c]["disease_scores"]
            rows.append({"step": name, "drug_method": drug, "condition": c, **hit_rate(D, tgt),
                         "breast_rank_median": float(np.median(best_target_rank(D, tgt))) if len(tgt)
                         else np.nan,
                         **drug_ranks(M, ref_drugs), "list_similarity": list_similarity(M, top),
                         "bacc_drugs": stage_accuracy(M, labels)})
        sp = specificity_metrics(model, X, labels, dis_t, drg_t, tgt, seed=seed,
                                 preds={c: {"disease_scores": preds[c]["disease_scores"], "drug_scores": M}
                                        for c, M in Ms.items()})
        specs.append(sp.assign(config=name, drug_method=drug))
        print(f"=== {name} : fait", flush=True)
    return pd.DataFrame(rows), pd.concat(specs, ignore_index=True)


#########################################################################################################
#------------ 17. Held-out evaluation: the pipeline fitted on a training split only --------------------#
#########################################################################################################
# Everywhere else the model is fitted on ALL the patients. Two things are then learned from the very
# patients we evaluate: the cohort mean / std and the PCA basis of the profile (fit_cohort), and the
# null statistics of the degree correction (_fit_null). No label is used, so the leak is mild, but a
# patient's own expression does help build the directions that produce her profile.
# Here: stratified K-fold. For every fold the WHOLE pipeline is fitted on the training patients only,
# then applied to everyone; only the predictions of the held-out patients are kept. Pooling the
# out-of-fold predictions gives one prediction per patient, each from a model that never saw her,
# with the full cohort available for the metrics.
# The healthy tissue (X_ref) is NOT split: those are other people, a reference atlas, not the patients
# being evaluated. The null controls go through exactly the same folds.
HOLDOUT_CONFIGS = [
    ("original", ("stationary", 0.15, 0), "pseudo"),
    ("+ PageRank corrigé", ("null_z", 0.5, 3), "pseudo"),
    ("+ vote des maladies", ("null_z", 0.5, 3), "vote"),
]


def _fold_subtypes(F_train, y_train, F_test):
    """
    PAM50 subtype predicted for the held-out patients from one stage of the pipeline.
    Same classifier as the bottleneck figure (standardisation, PCA, balanced logistic regression),
    fitted on the training fold only.
    ---
    Input:
    - F_train (type:numpy.ndarray): Representation of the training patients
    - y_train (type:numpy.ndarray): Their subtypes
    - F_test (type:numpy.ndarray): Representation of the held-out patients
    ---
    Output:
    - pred(type:numpy.ndarray): Predicted subtype of every held-out patient
    """
    keep = np.asarray(F_train).std(axis=0) > 0          # constant features: useless and break the scaler
    A = np.nan_to_num(np.asarray(F_train, dtype=np.float64)[:, keep])
    B = np.nan_to_num(np.asarray(F_test, dtype=np.float64)[:, keep])
    return stage_classifier(A.shape[1]).fit(A, y_train).predict(B)


def holdout_predictions(make_model, X, labels, configs=None, n_splits: int = 5, vote_n: int = 200,
                        seed: int = 0):
    """
    Stratified K-fold over the patients: fit the pipeline on the training fold, keep the predictions
    of the held-out fold. Configurations that share the same PageRank settings share the same fitted
    model (only the drug step differs), so the PageRank runs once for both.
    ---
    Input:
    - make_model (type:callable): make_model(X_fit, **ppr_kwargs) -> model fitted on X_fit
    - X (type:numpy.ndarray): Expression matrix (patients x genes)
    - labels (type:numpy.ndarray): Subtype of every patient
    - configs (type:list or None): (name, PageRank settings, 'pseudo' or 'vote'); None = HOLDOUT_CONFIGS
    - n_splits (type:int): Number of folds
    - vote_n (type:int): Number of voting diseases at a 'vote' step
    - seed (type:int): Random seed of the folds and of the null controls
    ---
    Output:
    - out(type:dict): config -> condition -> {'D': disease scores, 'M': drug scores,
      'pam_dis': subtype predicted from the diseases, 'pam_drug': from the drugs}, all out of fold
    - model(type:PatientToDrugModel): Model of the last fold (for vote_ceiling_rank only)
    """
    configs = HOLDOUT_CONFIGS if configs is None else configs
    labels = np.asarray(labels)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    out, model = {}, None
    for fold, (tr, te) in enumerate(skf.split(X, labels)):
        cache = {}
        for name, ppr, drug in configs:
            if ppr not in cache:  # one fit (PCA + nulls) and one PageRank per condition, shared
                m = make_model(X[tr], **ppr_model_kwargs(*ppr))
                conds = null_conditions(m, X, seed)      # same controls for everyone, split-independent
                cache[ppr] = (m, {c: m.predict(X, seeds=s) for c, s in conds.items()})
                model = m
            m, preds = cache[ppr]
            null_z = getattr(m, "drug_correct", "none") == "null_z"
            cfg = out.setdefault(name, {})
            for c, p in preds.items():
                D = p["disease_scores"]
                M = p["drug_scores"] if drug == "pseudo" else vote_drug_scores(
                    m.kg, m.graph, D, m.rel, m.drug_mean_ if null_z else None,
                    m.drug_std_ if null_z else None, n=vote_n)[0]
                r = cfg.setdefault(c, {"D": np.zeros_like(D), "M": np.zeros_like(M),
                                       "pam_dis": np.empty(len(X), dtype=object),
                                       "pam_drug": np.empty(len(X), dtype=object)})
                r["D"][te], r["M"][te] = D[te], M[te]    # only the held-out patients are kept
                Fd = disease_features(D)
                r["pam_dis"][te] = _fold_subtypes(Fd[tr], labels[tr], Fd[te])
                r["pam_drug"][te] = _fold_subtypes(M[tr], labels[tr], M[te])
            print(f"  pli {fold + 1}/{n_splits} : {name} fait", flush=True)
    return out, model


def holdout_metrics(preds: dict, labels, tgt, ref_drugs, dis_t, drg_t, top: int = 20, seed: int = 0):
    """
    Metrics of every configuration on the pooled out-of-fold predictions, real vs null controls.
    ---
    Input:
    - preds (type:dict): Output of holdout_predictions
    - labels (type:numpy.ndarray): Subtype of every patient
    - tgt (type:numpy.ndarray): Positions of the 'breast' diseases
    - ref_drugs (type:numpy.ndarray): Positions of the breast cancer drugs
    - dis_t (type:list): Output of disease_targets
    - drg_t (type:list): Output of drug_targets
    - top (type:int): Size of the top-N drug lists
    - seed (type:int): Random seed of the bootstrap and permutations
    ---
    Output:
    - summary(type:pandas.DataFrame): config, condition, hit@k, breast_rank_median, median_rank,
      recall@k, list_similarity, pam50_diseases, pam50_drugs
    - spec(type:pandas.DataFrame): Output of specificity_metrics with a 'config' column
    """
    labels = np.asarray(labels)
    rows, specs = [], []
    for name, conds in preds.items():
        for c, r in conds.items():
            D, M = r["D"], r["M"]
            rows.append({"config": name, "condition": c, **hit_rate(D, tgt),
                         "breast_rank_median": float(np.median(best_target_rank(D, tgt))) if len(tgt)
                         else np.nan,
                         **drug_ranks(M, ref_drugs), "list_similarity": list_similarity(M, top),
                         "pam50_diseases": float(balanced_accuracy_score(labels, r["pam_dis"])),
                         "pam50_drugs": float(balanced_accuracy_score(labels, r["pam_drug"]))})
        sp = specificity_metrics(None, None, labels, dis_t, drg_t, tgt, seed=seed,
                                 preds={c: {"disease_scores": r["D"], "drug_scores": r["M"]}
                                        for c, r in conds.items()})
        specs.append(sp.assign(config=name))
        print(f"=== {name} : métriques hors échantillon faites", flush=True)
    return pd.DataFrame(rows), pd.concat(specs, ignore_index=True)


##########################################################################################
#------------ 18. Information flow along the pipeline (main.py flow) --------------------#
##########################################################################################
FLOW_STAGES = [("expression", "1. expression"), ("signature", "2. signature"),
               ("diseases", "3. PageRank"), ("pseudo", "4. pseudo-disease"),
               ("drugs", "5. drugs")]


def flow_metrics(make_model, X, labels, col_nodes, configs=None, vote_n: int = 200, seed: int = 0):
    """
    What survives of the patient at every stage of the pipeline, for every configuration:
    cross-validated PAM50 balanced accuracy and mean between-patient similarity, real signatures
    vs the null controls. A 'vote' configuration has no pseudo-disease stage, so that stage is
    simply absent from its rows. Configurations sharing a PageRank setting share one fit and one
    set of predictions.
    ---
    Input:
    - make_model (type:callable): make_model(**ppr_kwargs) -> fitted model
    - X (type:numpy.ndarray): Expression matrix (patients x genes)
    - labels (type:numpy.ndarray): Subtype of every patient
    - col_nodes (type:numpy.ndarray): Global node index of every gene column
    - configs (type:list or None): (name, PageRank settings, 'pseudo' or 'vote'); None = HOLDOUT_CONFIGS
    - vote_n (type:int): Number of voting diseases at a 'vote' configuration
    - seed (type:int): Random seed of the null controls
    ---
    Output:
    - stages(type:pandas.DataFrame): config, condition, stage, balanced_accuracy, similarity
    """
    configs = HOLDOUT_CONFIGS if configs is None else configs
    labels = np.asarray(labels)
    pos_of = {g: i for i, g in enumerate(col_nodes)}
    acc_x, sim_x = stage_accuracy(X, labels), patient_similarity(X)   # same for every configuration
    rows, cache = [], {}
    for name, ppr, drug in configs:
        if ppr not in cache:          # one fit and one PageRank per condition, shared
            m = make_model(**ppr_model_kwargs(*ppr))
            conds = null_conditions(m, X, seed)
            cache[ppr] = (m, conds, {c: m.predict(X, seeds=s) for c, s in conds.items()})
        m, conds, preds = cache[ppr]
        null_z = getattr(m, "drug_correct", "none") == "null_z"
        rows.append({"config": name, "condition": "real", "stage": "expression",
                     "balanced_accuracy": acc_x, "similarity": sim_x})
        for c, p in preds.items():
            B = np.zeros(X.shape, dtype=np.float32)
            for i, s in enumerate(conds[c]):
                B[i, [pos_of[g] for g in s]] = 1.0
            feats = {"signature": B, "diseases": disease_features(p["disease_scores"])}
            if drug == "pseudo":
                feats["pseudo"] = p["pseudo"]
                feats["drugs"] = p["drug_scores"]
            else:
                feats["drugs"] = vote_drug_scores(m.kg, m.graph, p["disease_scores"], m.rel,
                                                  m.drug_mean_ if null_z else None,
                                                  m.drug_std_ if null_z else None, n=vote_n)[0]
            for stage, F in feats.items():
                rows.append({"config": name, "condition": c, "stage": stage,
                             "balanced_accuracy": stage_accuracy(F, labels),
                             "similarity": patient_similarity(F)})
            print(f"  {name} / {c:<15} fait", flush=True)
    return pd.DataFrame(rows)
