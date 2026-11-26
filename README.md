# From patient molecular profiles to drug rankings with TxGNN

![Python](https://img.shields.io/badge/Python-3.9+-blue)

CS-433 Machine Learning (EPFL), Project 2 — ML4Science with the Fellay Lab
(supervision: Chaimae El Houjjaji).

TxGNN (Huang et al., *Nature Medicine* 2024) ranks drugs for a **disease**. We adapt it to
rank drugs for a **patient**: from the molecular profile of 1,047 TCGA-BRCA breast-cancer
patients, we build a per-patient gene signature, project it onto the TxGNN knowledge graph and
score drugs with TxGNN's pretrained embeddings and decoder. TxGNN itself is not retrained: we
use the embeddings (`node_emb.pkl`) and decoder weights (`model.pt`) provided by the lab.

Two sub-goals:
1. **profile → disease**: does a breast disease come out among the top-k diseases of a patient?
2. **profile → drugs**: where do drugs indicated for breast cancer rank, and do the right drugs
   go up for the right patients (anti-HER2 for Her2, hormone therapy for luminal tumours)?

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
  3b. (optional) anchored pseudo-disease                               (anchored_pseudo)
     h = unit(h_anchor) + λ · (pseudo − cohort mean) / mean deviation norm
  ▼
  4. drug score = DistMult  Σ h_drug · w_indication · h_pseudo           (score_drugs)
```

The `w_indication` vector is not labelled in the checkpoint: `relations.py` finds it as the row
of `w_rels` that best separates known indication pairs from random pairs (AUROC).

Drug–disease edges are **not** used in the PageRank, otherwise the evaluation would leak.

### Anchored variant (step 3b)

Averaging embeddings (step 3) loses the disease information: fed to the decoder, the default
`mix` pseudo-disease ranks breast-cancer drugs like a random disease does (`decoder_diagnostic.py`).
Since the diagnosis is known in practice, the anchored variant starts from a **real disease node**
and moves it by the patient-specific deviation:

- `breast` — anchor = the `breast cancer` node for every patient;
- `subtype` — anchor = the node of the patient's true PAM50 subtype when TxGNN has a usable one
  (only `HER2 positive breast carcinoma`; `luminal A` and `luminal B` have identical embeddings),
  otherwise `breast cancer`;
- `subtype_pred` — same, with the subtype predicted out-of-fold from expression (realistic case).

`λ = 0` gives the anchor's ranking for everyone; larger `λ` personalises more. With an anchor,
breast-cancer drugs rank well by construction, so the variant is evaluated on
**personalisation**: rank of anti-HER2 drugs in Her2 patients vs others, and of hormone therapy
in LumA/LumB patients vs others, always against the null controls (where only the signature is
replaced, the anchor stays the patient's).

The default `--anchor none` keeps the original pipeline unchanged.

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

The first run on real data maps Ensembl IDs to gene symbols with `mygene` (needs internet);
the mapping is cached in `results/ensembl2symbol.csv`.

---

## Usage

All scripts are run from `Pipeline/`.

```bash
cd Pipeline
python main.py --synthetic                          # quick check of the whole chain on fake data (~5 s)
python main.py --data-dir ../Data --out ../results  # real data, transcriptomics, default settings
python experiments.py --data-dir ../Data            # grid of settings, real vs null controls

# anchored variant
python main.py --data-dir ../Data --anchor subtype_pred --lam 1 --cv-baseline
python anchor_experiments.py --data-dir ../Data --out ../results   # grid: anchor × λ × emb_mode

# diagnostics and summary figures
python decoder_diagnostic.py --data-dir ../Data --out ../results
python summary_plots.py --results ../results --out ../figures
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
| `--anchor` | `none` `breast` `subtype` `subtype_pred` | anchored variant (default `none` = original pipeline) |
| `--lam` | float (0.5) | weight of the patient-specific deviation |
| `--anchor-node` | text | anchor node name (default `breast cancer`) |
| `--cv-baseline` | – | add reference CVs: raw expression, binary signature |

Outputs (in `--out`, default `results/` relative to where the script is run):
`evaluation_vs_nulls.csv`, `patient_rankings.csv`, `cv_results.csv` and figures. An anchored run
writes to `results/anchor_<anchor>_lam<λ>/` and adds `personalization_vs_nulls.csv`, so the
original results are not overwritten. `experiments.py` and `anchor_experiments.py` write
`experiments.csv` and `anchor_experiments.csv`; `decoder_diagnostic.py` writes
`decoder_diagnostic.csv`.

`summary_plots.py` reads these CSVs (plus `cv_results_with_baselines.csv`, the `cv_results.csv`
of a `--cv-baseline` run) and writes `figures/summary_1…6_*.png`.

---

## Main results (transcriptomics, k = 100, default settings)

| Question | Result |
|---|---|
| Sub-goal 1: breast disease in the top-10 diseases | 0.4 % of patients, not above null controls |
| PAM50 subtype from raw expression / signature / signature → graph / nulls | balanced acc. 0.76 / 0.52 / 0.52 / 0.20 |
| Breast drugs, median rank (of 7,957): most connected breast node (`hereditary breast ovarian cancer syndrome`, 1,156 genes) / `breast cancer` node (1,074 genes) / original `mix` / random disease | 19 / 2,485 / 6,732 / 6,930 |
| Original method 2 (`genes`): real signatures vs random / degree-matched genes | 502 vs 573 / 527: not patient-specific |
| Anti-HER2, median rank in Her2 vs others (anchor `subtype_pred`, λ = 1) | 608 vs 3,290 — driven by the anchor, not above nulls |
| Hormone therapy, gain over nulls (`diseases` / `mix`, λ ≥ 1) | +150 to +230 ranks: small |

In short: the graph keeps the subtype information of the signature, but the top-k signature loses
about a third of it; the TxGNN decoder ranks well from a real disease node, the averaged
pseudo-disease does not; anchoring fixes the base ranking, while patient-level personalisation
beyond the subtype remains weak.

---

## Repository structure

- `Pipeline/`
  - `load_data.py` — loading of the knowledge graph and TCGA omics, gene-symbol mapping, synthetic data
  - `model.py` — signature, Personalized PageRank, pseudo-disease embedding (plain or anchored), drug scoring, `PatientToDrugModel`
  - `relations.py` — finds the `indication` row of TxGNN's `w_rels`
  - `evaluation.py` — sub-goal 1 (hit@k), sub-goal 2 (rank of reference drugs) and personalisation metrics, vs null controls
  - `experiments.py` — grid over k, degree correction, top_n and method 1 / 2
  - `anchor_experiments.py` — grid over anchor, λ and method for the anchored variant
  - `decoder_diagnostic.py` — rank of breast-cancer drugs when the decoder gets real disease nodes (with their degree)
  - `analysis.py` — subtype specificity, permutation test, null signatures, degree bias
  - `cross_validation.py` — stratified CV: predicting PAM50 subtypes from disease scores, reference CVs, out-of-fold subtype prediction
  - `summary_plots.py` — summary figures from the result CSVs
  - `plotting.py`, `tools.py`, `main.py`
- `Exploration/Tester.ipynb` — data exploration
- `results/`, `figures/` — outputs
- `Data/` — local data (not versioned)

---

## Known limitations

- All TCGA samples are primary tumours (PAM50 `Normal` is the normal-like subtype, not healthy
  tissue): z-scores are computed **within the cohort**, so the signature captures what differs
  between patients, not what is shared by all breast cancers.
  `PatientToDrugModel.fit(X, X_ref=...)` accepts an external reference (e.g. normal tissue) if available.
- In TxGNN, 133 of the 158 breast diseases (including the luminal A/B and basal-like subtype
  nodes) have no gene edge, so the PageRank cannot reach them.
- There is no patient-level drug response: personalisation is judged against clinical guidelines
  (anti-HER2 for Her2, hormone therapy for luminal), approximated with PAM50 labels.
- `HER2 positive breast carcinoma` already has indication edges to anti-HER2 drugs in the graph,
  so part of the anti-HER2 result reflects what TxGNN learned, not a discovery.
- The personalisation metrics are computed in-sample (cohort mean and scale fitted on all
  patients, without labels); only the subtype CV and `subtype_pred` are out-of-fold.
- Methylation is not used yet (needs a CpG → gene annotation, Illumina 450K manifest).

---

## Authors

Célia Budelot, Manon Cesbron Darnaud, Lucas Firouzi
