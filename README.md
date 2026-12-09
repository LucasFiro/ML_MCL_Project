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
  │  1. signature : top-k genes by z-score per patient                 (SignatureExtractor)
  │     reference = cohort (original) or healthy tissue; |z| or up-regulated genes only;
  │     optional floor on the reference std (std_floor_q)
  ▼
seed genes ──2. Personalized PageRank on gene–gene + gene–disease edges──► disease scores
  │            degree correction: none / stationary / null_z           (personalized_pagerank)
  │            optional: ignore diseases linked to < n genes (min_disease_genes)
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
     optional: drug scores standardised against null signatures (drug_correct = null_z)
```

The `w_indication` vector is not labelled in the checkpoint: `find_relation_row` (`model.py`)
finds it as the row of `w_rels` that best separates known indication pairs from random pairs (AUROC).

Drug–disease edges are **not** used in the PageRank, otherwise the evaluation would leak.

`PatientToDrugModel` is the original pipeline. `ImprovedPatientToDrugModel` adds the optional
settings above (healthy-tissue reference, std floor, signature mode, `min_disease_genes`,
`drug_correct`); with its default values it behaves exactly like the original.

### Anchored variant (step 3b)

Averaging embeddings (step 3) loses the disease information: fed to the decoder, the default
`mix` pseudo-disease ranks breast-cancer drugs like a random disease does (`main.py bottleneck`).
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

The anchor is only used by `main.py anchor`; every other action keeps the pipeline without anchor.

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
├── TxGNN/       node.csv, edges.csv, kg_directed.csv, node_emb.pkl, model.pt, ...
└── normal_transcriptomics.pkl, ...   healthy breast tissue (113 samples), same format as TCGA_BRCA
```

The first run on real data maps Ensembl IDs to gene symbols with `mygene` (needs internet);
the mapping is cached in `results/ensembl2symbol.csv`.

---

## Usage

All scripts are run from `Pipeline/`. `main.py` takes one action; the settings of every action
are defined in `ACTION_SETTINGS` at the end of `main.py`.

```bash
cd Pipeline
python main.py run              # full pipeline on one configuration (+ PAM50 CV, degree bias)
python main.py specificity      # main question: is the prediction specific to the patient?
python main.py normal-ref       # healthy tissue vs cohort as z-score reference
python main.py signature-diag   # which signature settings bring the marker genes back
python main.py bottleneck       # at which stage the patient's information is lost
python main.py anchor           # anchored variant vs no anchor
python main.py compare          # before / after, one improvement at a time
python main.py signature-size   # signature size (k = 10 ... 5000) vs raw expression
python main.py decoder          # TxGNN decoder on real disease nodes
```

Windows (cmd), every action in a row with one log per action (UTF-8 output is needed when the
output is redirected to a file):

```bat
set PYTHONUTF8=1
for %a in (run specificity compare normal-ref signature-diag bottleneck anchor decoder signature-size) do @(echo === %a === & (python main.py %a > ..\logs\%a.log 2>&1 && echo [ok] %a || echo [FAIL] %a))
```

Main actions of `main.py`:

| Action | Main settings (`ACTION_SETTINGS`) | Question |
|---|---|---|
| `run` | `k`, `top_n`, `degree_correct`, `emb_mode`, `improved` | full pipeline; `improved=True` turns on every improvement |
| `specificity` | `configs` (`original`, `improved`) | AUROC per target (Basal, anti-HER2, hormone therapy) vs null controls |
| `normal-ref` | `configs`, `align_normals` | cohort vs healthy tissue as reference |
| `signature-diag` | `ks`, `floors`, `min_exprs`, `n_best` | signature selection grid, then the best settings in the full pipeline |
| `bottleneck` | `std_floor_q`, `min_disease_genes` | subtype accuracy and patient similarity at every stage, decoder alone |
| `anchor` | `anchors`, `lams`, `top` | anchored variant (`breast`, `subtype_pred`) for several `λ` |
| `compare` | `cv` | cumulative ablation of the improvements |
| `signature-size` | `ks`, `graph` | information kept by the signature depending on `k` |
| `decoder` | `n_random` | rank of breast-cancer drugs from real disease nodes |

Outputs: tables in `results/<action>/` and figures in `figures/<action>/` (`run` writes to
`results/run/` or `results/improved/`), e.g. `evaluation_vs_nulls.csv`, `cv_results.csv`,
`patient_specificity.csv`, `normal_ref_summary.csv`, `bottleneck_stages.csv`,
`anchor_summary.csv`, `compare_versions.csv`, `decoder_diagnostic.csv`.

---

## Main results (transcriptomics, k = 100)

| Question | Result |
|---|---|
| Sub-goal 1: breast disease in the top-10 diseases | original 0.4 % of patients (below null controls, ~1 %); healthy-tissue reference + `min_disease_genes` 13–15 % vs ~1.5 % for nulls |
| PAM50 subtype (balanced acc.) at each stage: expression / signature / diseases / pseudo-disease / drugs; nulls | cohort reference 0.75 / 0.63 / 0.50 / 0.44 / 0.37; healthy reference 0.75 / 0.67 / 0.58 / 0.54 / 0.50; nulls ~0.20 |
| Breast drugs, median rank (of 7,957): `hereditary breast ovarian cancer syndrome` node / `breast cancer` node / pseudo-disease, healthy reference / original `mix` / random disease | 19 / 2,485 / 5,662 / 6,732 / 6,930 |
| Patient specificity (AUROC): Basal disease / anti-HER2 in Her2 / hormone therapy in luminal | original 0.50 / 0.50 / 0.55; healthy reference (up genes) 0.65 / 0.58 / 0.62 |
| Drug correction (`null_z`): breast drugs, median rank, real vs nulls | 2,760 vs ~2,950: the gain is mostly not patient-specific |
| Better signature (`signature-diag`): known breast genes in the signature vs downstream drugs | up to 8× enrichment, but drug ranks stay at the null level (~3,000) |
| Anchor `breast cancer`, λ = 0.25: median rank real vs nulls; hormone therapy / anti-HER2 AUROC | 1,106 vs 1,130; 0.59 (nulls ~0.50) / 0.56 |
| Anchor `subtype_pred`: anti-HER2 AUROC | 0.88–0.90 — driven by the subtype classifier, nulls reach the same |

In short: the healthy-tissue reference makes the signature biologically sounder and clearly
improves the disease side, but the patient's information erodes at every stage and the averaged
pseudo-disease is read by the TxGNN decoder like a random disease, so drugs stay close to the
null controls. Anchoring on a real disease node fixes the base ranking; the patient adds a small
but significant signal for hormone therapy, and little beyond the subtype.

---

## Repository structure

- `Pipeline/`
  - `main.py` — single entry point, one action per experiment (settings in `ACTION_SETTINGS`)
  - `load_data.py` — reading of the knowledge graph, TCGA omics and healthy tissue
  - `clean_data.py` — ids → gene symbols, patients × genes matrix, tumour / normal alignment (`load_inputs`)
  - `model.py` — signature, Personalized PageRank, pseudo-disease embedding (plain or anchored), indication vector, drug scoring, `PatientToDrugModel` and `ImprovedPatientToDrugModel`
  - `analysis.py` — metrics, null controls, cross-validation, specificity (AUROC, bootstrap, permutation), bottleneck and anchor experiments
  - `plotting.py` — all the figures
  - `tools.py` — small computation helpers
  - `signature_denoising.py`, `signature_experiments.py` — signature study (`Exploration/signature_study.ipynb`)
  - `eigen_spectrum.py` — eigenvalue spectrum of the gene covariance vs Marchenko–Pastur
- `Exploration/` — data exploration notebooks
- `results/`, `figures/` — outputs; `figure_archive/` — figures of earlier runs; `logs/` — run logs
- `Data/` — local data (not versioned)

---

## Known limitations

- Only 113 healthy-tissue samples are available, normalised separately from the tumours: a
  global tumour / normal offset is removed (`align_normals`) and a floor is put on the reference
  std, but the healthy reference stays noisier than the cohort one.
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
 
