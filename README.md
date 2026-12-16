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
   go up for the right patients (anti-HER2 for Her2, endocrine therapy for luminal tumours)?

Every result is compared with **null controls** (random genes, degree-matched genes), because
breast-cancer nodes are hubs of the graph and can come out for any input. A prediction is called
patient-specific only if its AUROC has a permutation p < 0.05 **and** the lower bound of its 95 % CI
is above both controls.

---

## Method

```
expression (patients × genes)
  │  1. profile and signature: top-100 genes per patient
  │     reference = cohort or healthy breast tissue; plain z-scores or PCA-shrunk profile
  ▼
seed genes ──2. Personalized PageRank on gene–gene + gene–disease edges──► disease scores
  │            start weights: uniform / |z| / sign / signed z
  │            degree correction: none / stationary / null_z
  │            optional: diseases linked to < n genes never ranked first
  ▼
  3. from diseases to drugs, with TxGNN's DistMult decoder  Σ h_drug · w_indication · h_disease
     pseudo-disease : one averaged embedding per patient, decoded once
     disease vote   : each top disease is decoded separately and ranks the drugs, then they vote
     optional: drug scores standardised against random real diseases (drug_correct = null_z)
```

Drug–disease edges are **not** used in the PageRank, otherwise the evaluation would leak.

The `w_indication` vector is not labelled in the checkpoint: `find_relation_row` (`model.py`)
finds it as the row of `w_rels` that best separates known indication pairs from random pairs (AUROC).

### Original and final pipelines

| Step | Original | Final |
|---|---|---|
| Model class | `PatientToDrugModel` | `OverlapPatientToDrugModel` |
| z-score reference | tumour cohort | healthy breast tissue, std floored at its 10 % quantile |
| Patient profile | z-scores | PCA-shrunk profile, 93 directions |
| Signature | top-100 \|z\| | top-100 \|profile\| |
| PageRank start weights | uniform | signed profile value (`z_signed`) |
| PageRank restart α | 0.15 | 0.5 |
| Degree correction | `stationary` (divide by the degree) | `null_z` (z-score vs degree-matched signatures) |
| Small diseases | all kept | < 3 genes never ranked first |
| Diseases → drugs | `mix` pseudo-disease | rank vote of the top 200 diseases |
| Drug correction | none | `null_z` |
| Ranked drugs | all 7,957 | only those with a known indication |

All three model classes live in `model.py`. `ImprovedPatientToDrugModel` sits in between: it adds the
optional settings to the original class, and behaves exactly like it with its default values.

### PCA-shrunk profile

The patient's deviation from the cohort is projected on the 93 principal directions that stand out
of the noise bulk, each weighted by its theoretical overlap with the true direction (spiked model,
random matrix theory). Only this personal part is denoised; the tumour-vs-healthy part is kept as is:

```
profile = (std_tumour / std_healthy) · z_shrunk + (mean_tumour − mean_healthy) / std_healthy
```

The number of directions comes from `python main.py eigen`, which compares the eigenvalue spectrum
of the gene covariance with the Marchenko–Pastur law and with a permutation null.

### Disease vote

A weighted sum of DistMult scores equals the score of the weighted mean embedding, because the
decoder is linear in the disease. Summing scores would therefore give back the pseudo-disease. The vote
uses **ranks** instead (reciprocal rank fusion), so a drug ranked first by one disease is not diluted:

```
score(drug) = Σ_d  w_d / (60 + rank of the drug for disease d)      w_d ∝ positive part of the PageRank score
```

### Pseudo-disease

The pseudo-disease (512-d) is the mean of the seed-gene embeddings (`genes`), the weighted mean of the
top-10 disease embeddings (`diseases`), or the average of both (`mix`, default).

Averaging loses the disease information: fed to the decoder, the `mix` pseudo-disease ranks
breast-cancer drugs like a random disease does. This is what `python main.py flow` measures, and what
the disease vote replaces.

> `model.py` also contains an **anchored variant**, which starts from a real disease node and moves it
> by the patient-specific deviation. It is off by default (`anchor="none"`), no action uses it, and it
> is not part of the final pipeline. It is kept because it was explored during the project.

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
├── TCGA_BRCA/                  transcriptomics.pkl, proteomics.pkl, methylation.pkl
├── TxGNN/                      node.csv, edges.csv, kg_directed.csv, node_emb.pkl, model.pt, ...
├── normal_transcriptomics.pkl  healthy breast tissue (113 samples), same format as TCGA_BRCA
├── normal_proteomics.pkl
└── normal_methylation.pkl
```

The first run maps Ensembl IDs to gene symbols with `mygene` (needs internet); the mapping is
cached in `results/ensembl2symbol.csv`.

---

## Usage

Everything runs through a single entry point, from `Pipeline/`. `main.py` takes one action and no
other option; the settings of every action are in `ACTION_SETTINGS`, near the end of `main.py`.

```bash
cd Pipeline
python main.py final            # held-out evaluation of the final pipeline
```

### `final` — held-out evaluation of the final pipeline

5-fold cross-validation over the **whole** pipeline: for every fold the cohort statistics, the PCA
basis, the null statistics and the subtype classifier are fitted on the training patients only, then
applied to the held-out patients. Each patient is predicted by a model that never saw her.

<!-- figure: figures/final_indicated/final.png -->
<img src="figures/final_indicated/final.png" width="100%" alt="final">

### `flow` — where the patient's information is lost

Subtype accuracy and between-patient similarity at every stage of the pipeline (expression,
signature, PageRank, pseudo-disease, drugs), for the same three configurations. `flow_compact.png`
is the two-panel version for the report, `flow.png` the detailed one.

<!-- figure: figures/flow_indicated/flow_compact.png -->
<img src="figures/flow_indicated/flow.png" width="100%" alt="flow">

### `healthy` — cohort reference vs healthy tissue reference

The two references compared on the model used at the time of that comparison: no PCA-shrunk profile,
no gene filter, no drug correction. Only the z-score reference and the std floor change.

<!-- figure: figures/healthy_indicated/healthy.png -->
<img src="figures/healthy_indicated/healthy.png" width="100%" alt="healthy">

### `pagerank` — which PageRank settings

Grid over degree correction × restart probability × minimum disease size, scored on sub-goal 1 only
and always against the null controls; then which diseases come out of the PageRank, and finally the
vote compared with the pseudo-disease on the two best settings. Three figures.

<!-- figure: figures/pagerank_indicated/pagerank_1_grid.png -->
<img src="figures/_placeholder.png" width="100%" alt="pagerank grid">

### `versions` — the earlier figures of the project

What the healthy tissue, the PCA-shrunk profile, the signed z weights and then each correction add,
one change at a time. `fig1` runs the ladder with signed and unsigned start weights, `fig2` the
corrections on the last configuration of `fig1`. Set `figure` in `ACTION_SETTINGS` to pick one.

<!-- figure: figures/fig1_signature_indicated/normal_ref_2_summary.png -->
<img src="figures/_placeholder.png" width="100%" alt="versions">

### `eigen` — eigenvalue spectrum of the gene covariance

Spectrum of the gene covariance against the Marchenko–Pastur law of a pure-noise matrix of the same
size and against a permutation null (every gene shuffled independently). The eigenvalues above the
null are the directions that carry real structure: this is what justifies the 93 of the PCA-shrunk
profile.

<!-- figure: figures/eigen/eigen_spectrum.png -->
<img src="figures/_placeholder.png" width="100%" alt="eigen spectrum">

### `signature-size` — how big should the signature be

Cross-validated PAM50 prediction from the signature for k = 10 … 5000, against raw expression. The
regularisation C is chosen by an inner CV in the training fold, for every k: with a fixed C, a small
k and a large k would not be compared fairly. This is what justifies k = 100.

<!-- figure: figures/signature_size/signature_size.png -->
<img src="figures/_placeholder.png" width="100%" alt="signature size">

### `run` — the pipeline once, on one configuration

Full pipeline on one configuration: evaluation against the null controls, PAM50 cross-validation,
degree bias and the ranking of every patient. Uses the original pipeline by default; `improved=True`
in its settings turns on the first set of improvements (`IMPROVED` in `analysis.py`), not the final
pipeline.

<!-- figure: figures/run/degree_bias.png -->
<img src="figures/_placeholder.png" width="100%" alt="run">

### The three configurations of `final` and `flow`

| Name | PageRank | Drug step |
|---|---|---|
| `original` | `stationary`, α = 0.15, no size filter | pseudo-disease |
| `+ corrected PageRank` | `null_z`, α = 0.5, ≥ 3 genes | pseudo-disease |
| `+ disease vote` | same as above | vote of 200 diseases |

> Here `original` is **not** the original pipeline of the table above: it already uses the PCA-shrunk
> profile, the healthy reference, the signed weights and the drug correction. Only the PageRank and
> the drug step change between the three configurations.

### Outputs

Tables go to `results/<action>/` and figures to `figures/<action>/`, with `-` replaced by `_`. The suffix
`_indicated` is added when only the drugs with a known indication are ranked, e.g. `results/final_indicated/`.

| Action | Main files |
|---|---|
| `final` | `final_summary.csv`, `final_specificity.csv`, `final_verdicts.csv`; `final.png` / `.pdf` |
| `flow` | `flow_stages.csv`; `flow.png` and `flow_compact.png` / `.pdf` |
| `healthy` | `healthy_summary.csv`, `healthy_specificity.csv`, `healthy_verdicts.csv`; `healthy.png` / `.pdf` |
| `pagerank` | `pagerank_grid.csv`, `pagerank_choice.csv`, `pagerank_top_diseases.csv`, `pagerank_3_vote_*.csv`; 3 figures |
| `versions` | per figure folder: `normal_ref_summary.csv`, `normal_ref_per_patient.csv`, `normal_ref_specificity.csv`, `normal_ref_verdicts.csv`; 2 figures |
| `eigen` | `eigen_spectrum.csv`; `eigen_spectrum.png` |
| `signature-size` | `signature_size.csv`; `signature_size.png` |
| `run` | `evaluation_vs_nulls.csv`, `cv_results.csv`, `patient_rankings.csv`; `degree_bias.png`, `cv_results.png` |

> **Cached tables.** `pagerank`, `final`, `flow`, `healthy` and `versions` reuse their CSV files when
> they exist. Changing a setting such as `k`, `r` or `vote_n` does **not** trigger a new computation:
> set `force=True` in `ACTION_SETTINGS`.

### Run everything (Windows, cmd)

One log per action; UTF-8 output is needed when the output is redirected to a file.

```bat
set PYTHONUTF8=1
for %a in (run eigen signature-size versions pagerank healthy flow final) do @(echo === %a === & (python main.py %a > ..\logs\%a.log 2>&1 && echo [ok] %a || echo [FAIL] %a))
```

---

## Main results

### Final pipeline (held-out)

`python main.py final` writes the held-out metrics of the three configurations, each against the two
null controls, to `results/final_indicated/final_summary.csv`. The specificity verdicts are in
`final_verdicts.csv` and the figure in `figures/final_indicated/final.png`.

### First pipeline (transcriptomics, k = 100, all 7,957 drugs ranked)

These results come from the pipeline **before** the PCA-shrunk profile, the corrected PageRank and the
disease vote. They are what motivated those changes. Drug ranks are out of all drugs, so they cannot
be compared with the ranks in the `_indicated` folders. Some of the actions that produced them have
since been removed from `main.py`; they are still reachable from the git history.

| Question | Result |
|---|---|
| Sub-goal 1: breast disease in the top-10 diseases | original 0.4 % of patients (below null controls, ~1 %); healthy-tissue reference + `min_disease_genes` 13–15 % vs ~1.5 % for nulls |
| PAM50 subtype (balanced acc.) at each stage: expression / signature / diseases / pseudo-disease / drugs; nulls | cohort reference 0.75 / 0.63 / 0.50 / 0.44 / 0.37; healthy reference 0.75 / 0.67 / 0.58 / 0.54 / 0.50; nulls ~0.20 |
| Breast drugs, median rank: `hereditary breast ovarian cancer syndrome` node / `breast cancer` node / pseudo-disease, healthy reference / original `mix` / random disease | 19 / 2,485 / 5,662 / 6,732 / 6,930 |
| Patient specificity (AUROC): Basal disease / anti-HER2 in Her2 / endocrine therapy in luminal | original 0.50 / 0.50 / 0.55; healthy reference (up genes) 0.65 / 0.58 / 0.62 |
| Drug correction (`null_z`): breast drugs, median rank, real vs nulls | 2,760 vs ~2,950: the gain is mostly not patient-specific |
| Better signature: known breast genes in the signature vs downstream drugs | up to 8× enrichment, but drug ranks stay at the null level (~3,000) |
| Anchor `breast cancer`, λ = 0.25: median rank real vs nulls; endocrine therapy / anti-HER2 AUROC | 1,106 vs 1,130; 0.59 (nulls ~0.50) / 0.56 |
| Anchor `subtype_pred`: anti-HER2 AUROC | 0.88–0.90 — driven by the subtype classifier, nulls reach the same |

In short, for this first pipeline: the healthy-tissue reference makes the signature biologically
sounder and clearly improves the disease side, but the patient's information erodes at every stage and
the averaged pseudo-disease is read by the TxGNN decoder like a random disease, so drugs stay close to
the null controls. Anchoring on a real disease node fixes the base ranking; the patient adds a small
but significant signal for endocrine therapy, and little beyond the subtype.

---

## Repository structure

```
ML_MCL_Project/
├── Pipeline/
│   ├── main.py         entry point, one action per experiment (settings in ACTION_SETTINGS)
│   ├── load_data.py    knowledge graph, TCGA omics, healthy tissue, drug pool (restrict_drugs)
│   ├── clean_data.py   ids → gene symbols, patients × genes matrix, tumour / normal alignment
│   ├── model.py        signature, PageRank, pseudo-disease, disease vote, drug scoring,
│   │                   PCA-shrunk profile (OverlapPatientToDrugModel)
│   ├── analysis.py     metrics, null controls, specificity, ablations, held-out evaluation,
│   │                   eigenvalue spectrum
│   ├── plotting.py     every figure
│   └── tools.py        small computation helpers
├── Exploration/        notebooks (data exploration, signature_study.ipynb)
├── Data/               local data (not versioned)
├── results/            tables, one folder per experiment
├── figures/            figures, one folder per experiment
├── figure_archive/     figures of earlier runs
├── logs/               run logs
└── requirements.txt
```

---

## Known limitations

- Only 113 healthy-tissue samples are available, normalised separately from the tumours: a
  global tumour / normal offset is removed (`align_normals`) and a floor is put on the reference
  std, but the healthy reference stays noisier than the cohort one.
- In TxGNN, 133 of the 158 breast diseases (including the luminal A/B and basal-like subtype
  nodes) have no gene edge, so the PageRank cannot reach them.
- There is no patient-level drug response: personalisation is judged against clinical guidelines
  (anti-HER2 for Her2, endocrine therapy for luminal), approximated with PAM50 labels.
- `HER2 positive breast carcinoma` already has indication edges to anti-HER2 drugs in the graph,
  so part of the anti-HER2 result reflects what TxGNN learned, not a discovery.
- `final` is the only action whose disease and drug metrics are held-out. The others compute them with a
  model fitted on all patients (without labels); only their PAM50 predictions are cross-validated.
- `final` refits the cohort statistics, the PCA and the PageRank null statistics in every fold, but the
  settings themselves (93 directions, PageRank correction, 200 voting diseases) were chosen on the full
  cohort, so its results may be slightly optimistic. The tumour / normal offset is also estimated on all patients.
- The corrected PageRank raises between-patient similarity at the disease stage (`flow`): the model
  becomes very good at answering "breast cancer" for everyone, which improves sub-goal 1 and costs
  per-subtype specificity. The two sub-goals pull in opposite directions.
- All results use transcriptomics. Methylation is not used yet (needs a CpG → gene annotation,
  Illumina 450K manifest).

---

## Authors

Célia Budelot, Manon Cesbron Darnaud, Lucas Firouzi
