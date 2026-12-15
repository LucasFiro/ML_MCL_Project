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
| Model class | `PatientToDrugModel` (`model.py`) | `OverlapPatientToDrugModel` (`signature_denoising.py`) |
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

`ImprovedPatientToDrugModel` (`model.py`) sits in between: it adds the optional settings to the
original class, and behaves exactly like it with its default values.

### PCA-shrunk profile

The patient's deviation from the cohort is projected on the 93 principal directions that stand out
of the noise bulk, each weighted by its theoretical overlap with the true direction (spiked model,
random matrix theory). Only this personal part is denoised; the tumour-vs-healthy part is kept as is:

```
profile = (std_tumour / std_healthy) · z_shrunk + (mean_tumour − mean_healthy) / std_healthy
```

### Disease vote

A weighted sum of DistMult scores equals the score of the weighted mean embedding, because the
decoder is linear in the disease. Summing scores would therefore give back the pseudo-disease. The vote
uses **ranks** instead (reciprocal rank fusion), so a drug ranked first by one disease is not diluted:

```
score(drug) = Σ_d  w_d / (60 + rank of the drug for disease d)      w_d ∝ positive part of the PageRank score
```

### Pseudo-disease and anchored variant

The pseudo-disease (512-d) is the mean of the seed-gene embeddings (`genes`), the weighted mean of the
top-10 disease embeddings (`diseases`), or the average of both (`mix`, default).

Averaging loses the disease information: fed to the decoder, the `mix` pseudo-disease ranks
breast-cancer drugs like a random disease does (`main.py bottleneck`). The anchored variant starts
from a **real disease node** and moves it by the patient-specific deviation:

```
h = unit(h_anchor) + λ · (pseudo − cohort mean) / mean deviation norm
```

- `breast` — anchor = the `breast cancer` node for every patient;
- `subtype_pred` — anchor = `HER2 positive breast carcinoma` for patients predicted Her2 (out-of-fold,
  from expression), `breast cancer` otherwise. The other subtype nodes are not usable: `luminal A` and
  `luminal B` have identical embeddings, and `basal-like` ranks tamoxifen first.

With `λ = 0` everyone gets the anchor's ranking; larger `λ` personalises more. Breast-cancer drugs then
rank well by construction, so this variant is judged on **personalisation** only. It is used by
`main.py anchor` and `overlap_healthy.py fig3`, and is not part of the final pipeline.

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

All scripts are run from `Pipeline/`. `main.py` takes one action and no other option; the settings of
every action are in `ACTION_SETTINGS`, near the end of `main.py`.

```bash
cd Pipeline
python main.py final            # held-out evaluation of the final pipeline
```

### Actions of `main.py`

**Final pipeline** (PCA-shrunk profile, healthy tissue, indicated drugs only)

| Action | Question |
|---|---|
| `final` | 5-fold held-out evaluation: each patient is predicted by a pipeline fitted without her |
| `steps` | what the corrected PageRank, then the disease vote, each add (fitted on all patients) |
| `flow` | subtype accuracy and patient similarity at every stage, for the same three configurations |
| `pagerank` | which degree correction, α and minimum disease size; then vote vs pseudo-disease on the two best |
| `vote` | disease vote vs pseudo-disease, with the original PageRank settings |

`final`, `steps` and `flow` compare the same three configurations:

| Name in the CSV files | Name in the paper figures | PageRank | Drug step |
|---|---|---|---|
| `original` | baseline | `stationary`, α = 0.15, no size filter | pseudo-disease |
| `+ PageRank corrigé` | + corrected PageRank | `null_z`, α = 0.5, ≥ 3 genes | pseudo-disease |
| `+ vote des maladies` | + disease vote | same | vote of 200 diseases |

> Here `original` is **not** the original pipeline of the table above: it already uses the PCA-shrunk
> profile, the healthy reference, the signed weights and the drug correction. Only the PageRank and
> the drug step change between the three configurations.

**Healthy tissue and signature**

| Action | Question |
|---|---|
| `healthy` | cohort vs healthy reference on the original pipeline (report figure, indicated drugs only) |
| `normal-ref` | same question over five configurations, all drugs ranked |
| `signature-diag` | which signature settings bring the marker genes back |
| `signature-size` | information kept by the signature for k = 10 … 5000, vs raw expression |

**First pipeline and diagnostics** (all drugs ranked)

| Action | Question |
|---|---|
| `run` | full pipeline on one configuration: evaluation, PAM50 CV, degree bias, ranking per patient |
| `specificity` | is the prediction specific to the patient? AUROC per target vs null controls |
| `bottleneck` | at which stage is the patient's information lost? |
| `decoder` | TxGNN decoder alone, on real disease nodes |
| `anchor` | anchored variant vs no anchor, for several λ |
| `compare` | before / after, one improvement at a time |

`run` uses the original pipeline by default. `improved=True` in its settings turns on the first set of
improvements (`IMPROVED` in `analysis.py`), not the final pipeline.

### Signature ablations: `overlap_healthy.py`

```bash
python overlap_healthy.py fig1     # healthy tissue, then PCA-shrunk profile, then z weights (signed / unsigned)
python overlap_healthy.py fig2     # disease-size filter and drug correction, one at a time
python overlap_healthy.py fig3     # sensitivity to β (genes vs diseases) and λ (anchor)
python overlap_healthy.py all --drug-pool all --force
```

`--drug-pool` is `indicated` (default) or `all`; `--force` recomputes the tables.

### Outputs

Tables go to `results/<action>/` and figures to `figures/<action>/`, with `-` replaced by `_`. The suffix
`_indicated` is added when only the drugs with a known indication are ranked, e.g. `results/final_indicated/`.

| Action | Main files |
|---|---|
| `final` | `final_summary.csv`, `final_specificity.csv`, `final_verdicts.csv`; `final.png` / `.pdf` |
| `steps` | `steps_summary.csv`, `steps_specificity.csv`, `steps_verdicts.csv`; `steps.png` |
| `flow` | `flow_stages.csv`; `flow.png` / `.pdf` |
| `healthy` | `healthy_summary.csv`, `healthy_specificity.csv`, `healthy_verdicts.csv`; `healthy.png` / `.pdf` |
| `pagerank` | `pagerank_grid.csv`, `pagerank_choice.csv`, `pagerank_top_diseases.csv`, `pagerank_3_vote_*.csv`; 3 figures |
| `vote` | `vote_vs_pseudo_*.csv`; `vote_vs_pseudo.png` |
| `run` | `evaluation_vs_nulls.csv`, `cv_results.csv`, `patient_rankings.csv` (in `results/run/` or `results/improved/`) |

> **Cached tables.** `pagerank`, `steps`, `final`, `flow`, `healthy` and `overlap_healthy.py` reuse their CSV
> files when they exist. Changing a setting such as `k`, `r` or `vote_n` does **not** trigger a new
> computation: set `force=True` in `ACTION_SETTINGS` (or pass `--force` to `overlap_healthy.py`).

### Run everything (Windows, cmd)

One log per action; UTF-8 output is needed when the output is redirected to a file.

```bat
set PYTHONUTF8=1
for %a in (run specificity compare normal-ref signature-diag bottleneck anchor decoder signature-size healthy vote pagerank steps flow final) do @(echo === %a === & (python main.py %a > ..\logs\%a.log 2>&1 && echo [ok] %a || echo [FAIL] %a))
python overlap_healthy.py all > ..\logs\overlap_healthy.log 2>&1
```

---

## Main results

### Final pipeline (held-out)

`python main.py final` writes the held-out metrics of the three configurations, each against the two null
controls, to `results/final_indicated/final_summary.csv`. The specificity verdicts are in
`final_verdicts.csv` and the figure in `figures/final_indicated/final.png`.

### First pipeline (transcriptomics, k = 100, all 7,957 drugs ranked)

These results come from the pipeline **before** the PCA-shrunk profile, the corrected PageRank and the
disease vote. They are what motivated those changes. Drug ranks are out of all drugs, so they cannot
be compared with the ranks in the `_indicated` folders.

| Question | Result |
|---|---|
| Sub-goal 1: breast disease in the top-10 diseases | original 0.4 % of patients (below null controls, ~1 %); healthy-tissue reference + `min_disease_genes` 13–15 % vs ~1.5 % for nulls |
| PAM50 subtype (balanced acc.) at each stage: expression / signature / diseases / pseudo-disease / drugs; nulls | cohort reference 0.75 / 0.63 / 0.50 / 0.44 / 0.37; healthy reference 0.75 / 0.67 / 0.58 / 0.54 / 0.50; nulls ~0.20 |
| Breast drugs, median rank: `hereditary breast ovarian cancer syndrome` node / `breast cancer` node / pseudo-disease, healthy reference / original `mix` / random disease | 19 / 2,485 / 5,662 / 6,732 / 6,930 |
| Patient specificity (AUROC): Basal disease / anti-HER2 in Her2 / hormone therapy in luminal | original 0.50 / 0.50 / 0.55; healthy reference (up genes) 0.65 / 0.58 / 0.62 |
| Drug correction (`null_z`): breast drugs, median rank, real vs nulls | 2,760 vs ~2,950: the gain is mostly not patient-specific |
| Better signature (`signature-diag`): known breast genes in the signature vs downstream drugs | up to 8× enrichment, but drug ranks stay at the null level (~3,000) |
| Anchor `breast cancer`, λ = 0.25: median rank real vs nulls; hormone therapy / anti-HER2 AUROC | 1,106 vs 1,130; 0.59 (nulls ~0.50) / 0.56 |
| Anchor `subtype_pred`: anti-HER2 AUROC | 0.88–0.90 — driven by the subtype classifier, nulls reach the same |

In short, for this first pipeline: the healthy-tissue reference makes the signature biologically
sounder and clearly improves the disease side, but the patient's information erodes at every stage and
the averaged pseudo-disease is read by the TxGNN decoder like a random disease, so drugs stay close to
the null controls. Anchoring on a real disease node fixes the base ranking; the patient adds a small
but significant signal for hormone therapy, and little beyond the subtype.

---

## Repository structure

```
ML_MCL_Project/
├── Pipeline/
│   ├── main.py                   entry point, one action per experiment (settings in ACTION_SETTINGS)
│   ├── overlap_healthy.py        second entry point: signature ablations (fig1, fig2, fig3)
│   ├── load_data.py              knowledge graph, TCGA omics, healthy tissue, drug pool (restrict_drugs)
│   ├── clean_data.py             ids → gene symbols, patients × genes matrix, tumour / normal alignment
│   ├── model.py                  signature, PageRank, pseudo-disease, anchor, disease vote, drug scoring
│   ├── signature_denoising.py    PCA-shrunk profile and OverlapPatientToDrugModel (final model)
│   ├── signature_experiments.py  experiments of the signature study notebook
│   ├── analysis.py               metrics, null controls, specificity, ablations, held-out evaluation
│   ├── plotting.py               figures of main.py
│   ├── eigen_spectrum.py         eigenvalue spectrum of the gene covariance vs Marchenko–Pastur
│   └── tools.py                  small computation helpers
├── Exploration/                  notebooks (data exploration, signature_study.ipynb)
├── Data/                         local data (not versioned)
├── results/                      tables, one folder per experiment
├── figures/                      figures, one folder per experiment
├── figure_archive/               figures of earlier runs
├── logs/                         run logs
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
  (anti-HER2 for Her2, hormone therapy for luminal), approximated with PAM50 labels.
- `HER2 positive breast carcinoma` already has indication edges to anti-HER2 drugs in the graph,
  so part of the anti-HER2 result reflects what TxGNN learned, not a discovery.
- `final` is the only action whose disease and drug metrics are held-out. The others compute them with a
  model fitted on all patients (without labels); only their PAM50 predictions are cross-validated.
- `final` refits the cohort statistics, the PCA and the PageRank null statistics in every fold, but the
  settings themselves (93 directions, PageRank correction, 200 voting diseases) were chosen on the full
  cohort, so its results may be slightly optimistic. The tumour / normal offset is also estimated on all patients.
- All results use transcriptomics. Methylation is not used yet (needs a CpG → gene annotation,
  Illumina 450K manifest).

---

## Authors

Célia Budelot, Manon Cesbron Darnaud, Lucas Firouzi
