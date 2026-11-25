# From patient molecular profiles to drug rankings with TxGNN

![Python](https://img.shields.io/badge/Python-3.9+-blue)

CS-433 Machine Learning (EPFL), Project 2 — ML4Science with the Fellay Lab
(supervision: Chaimae El Houjjaji).

TxGNN (Huang et al., *Nature Medicine* 2024) ranks drugs for a **disease**. We adapt it to
rank drugs for a **patient**: from the molecular profile of 603 TCGA-BRCA breast-cancer
patients, we build a per-patient gene signature, project it onto the TxGNN knowledge graph and
score drugs with TxGNN's pretrained embeddings and decoder. TxGNN itself is not retrained: we
use the embeddings (`node_emb.pkl`) and decoder weights (`model.pt`) provided by the lab.

Two sub-goals:
1. **profile → disease**: does a breast disease come out among the top-k diseases of a patient?
2. **profile → drugs**: where do drugs indicated for breast cancer rank?

Every result is compared with **null controls** (random genes, degree-matched genes), because
breast-cancer nodes are hubs of the graph and can come out for any input.

---

## Method

```
expression (patients × genes)
  │  1. signature : top-k genes by |z-score| per patient            (SignatureExtractor)
  ▼
seed genes ──2. Personalized PageRank on gene–gene + gene–disease edges──► disease scores
  │            degree correction: none / stationary / null_z           (personalized_pagerank)
  ▼
  3. pseudo-disease embedding (512-d)                                  (pseudo_disease_embedding)
     genes    = mean of seed-gene embeddings            -> method 2 (no PageRank)
     diseases = weighted mean of top_n disease embeddings -> method 1 (Chaimae)
     mix      = average of both
  ▼
  4. drug score = DistMult  Σ h_drug · w_indication · h_pseudo           (score_drugs)
```

The `w_indication` vector is not labelled in the checkpoint: `relations.py` finds it as the row
of `w_rels` that best separates known indication pairs from random pairs (AUROC).

Drug–disease edges are **not** used in the PageRank, otherwise the evaluation would leak.

---

## Installation

```bash
git clone https://github.com/LucasFiro/ML_MCL_Project.git
cd ML_MCL_Project
pip install -r requirements.txt
```

Data (not versioned, several GB) go in `Data/`:

```
Data/
├── TCGA_BRCA/   transcriptomics.pkl, proteomics.pkl, methylation.pkl
└── TxGNN/       node.csv, edges.csv, kg_directed.csv, node_emb.pkl, model.pt, ...
```

---

## Usage

All scripts are run from `Pipeline/`.

```bash
cd Pipeline
python main.py --synthetic                 # quick check of the whole chain on fake data (~5 s)
python main.py --data-dir ../Data          # real data, transcriptomics, default settings
python experiments.py --data-dir ../Data   # grid of settings, real vs null controls
```

Main options of `main.py`:

| Option | Values | Meaning |
|---|---|---|
| `--omics` | `transcriptomics` `proteomics` | omics used (several allowed) |
| `--k` | int (100) | signature size |
| `--top-n` | int (10) | diseases kept for the pseudo-disease |
| `--degree-correct` | `none` `stationary` `null_z` | correction of the hub bias |
| `--emb-mode` | `genes` `diseases` `mix` | method 2 / method 1 / both |
| `--rel` | `auto` `none` | indication vector of TxGNN, or plain dot product |
| `--target` | text (`breast`) | pattern of the target diseases (sub-goal 1) |
| `--skip-cv` | – | skip the PAM50 cross-validation |

Outputs (in `results/`): `evaluation_vs_nulls.csv`, `patient_rankings.csv`, `cv_results.csv`,
`experiments.csv` and figures.

---

## Repository structure

- `Pipeline/`
  - `load_data.py` — loading of the knowledge graph and TCGA omics, gene-symbol mapping, synthetic data
  - `model.py` — signature, Personalized PageRank, pseudo-disease embedding, drug scoring, `PatientToDrugModel`
  - `relations.py` — finds the `indication` row of TxGNN's `w_rels`
  - `evaluation.py` — sub-goal 1 (hit@k) and sub-goal 2 (rank of reference drugs) vs null controls
  - `experiments.py` — grid over k, degree correction, top_n and method 1 / 2
  - `analysis.py` — subtype specificity, permutation test, null signatures, degree bias
  - `cross_validation.py` — stratified CV: predicting PAM50 subtypes from disease scores
  - `plotting.py`, `tools.py`, `main.py`
- `Exploration/Tester.ipynb` — data exploration
- `results/`, `figures/` — outputs
- `Data/` — local data (not versioned)

---

## Known limitations

- All TCGA samples are primary tumours: z-scores are computed **within the cohort**, so the
  signature captures what differs between patients, not what is shared by all breast cancers.
  `PatientToDrugModel.fit(X, X_ref=...)` accepts an external reference (e.g. normal tissue) if available.
- Methylation is not used yet (needs a CpG → gene annotation, Illumina 450K manifest).

---

## Authors

Célia Budelot, Manon Cesbron Darnaud, Lucas Firouzi