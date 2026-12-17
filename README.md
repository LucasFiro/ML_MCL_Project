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

```mermaid
---
config:
  flowchart:
    wrappingWidth: 460
    curve: linear
    nodeSpacing: 40
    rankSpacing: 45
---
flowchart TB
    A["<b>Expression</b><br/>patients × genes"]
    B["<b>1 · Patient profile</b><br/>healthy breast tissue as reference<br/>PCA-shrunk, 81 directions above the noise"]
    C["<b>Signature</b><br/>the 100 genes with the largest |profile|"]
    D["<b>2 · Signed personalized PageRank</b><br/>PPR(over-expressed) − PPR(under-expressed)<br/>gene-gene and gene-disease edges only"]
    E["<b>Disease scores</b><br/>every disease reachable by the diffusion"]
    F["<b>3 · Disease vote</b><br/>each top disease decoded on its own<br/>the rankings vote, not the scores"]
    G["<b>Ranked drugs</b><br/>the 1,801 drugs with a known indication"]

    A --> B --> C
    C -- "signed weights" --> D --> E
    E -- "top 200" --> F --> G

    classDef io fill:#dcece1,stroke:#3f7d5c,stroke-width:1.5px,color:#102a1d
    classDef stage fill:#e7eefb,stroke:#4a6fa5,stroke-width:1.5px,color:#102039
    class A,G io
    class B,C,D,E,F stage
```

| stage | settings |
|---|---|
| **1 · profile** | reference std floored at its 10th percentile (`std_floor_q = 0.1`), `r = 81` directions |
| **2 · PageRank** | `α = 0.5`, 40 iterations, restart weight = the signed profile value, `null_z` degree correction, diseases with ≥ 3 genes |
| **3 · vote** | `n = 200` voting diseases, DistMult `Σ h_drug · w_indication · h_disease`, `null_z` per drug *before* ranking, reciprocal rank fusion with `rrf_k = 60`, weights ∝ positive part of the PageRank score |

The diagram shows the **final pipeline**; the baselines it is compared against are the
uncorrected PageRank and the averaged pseudo-disease, described further down.

Only a third of the disease nodes carry a gene edge, so the PageRank can only ever reach those:
that is the connectivity limit discussed in the results.

Drug-disease edges are **not** used in the PageRank, otherwise the evaluation would leak.

The `w_indication` vector is not labelled in the checkpoint: `find_relation_row` (`model.py`)
finds it as the row of `w_rels` that best separates known indication pairs from random pairs (AUROC).


### Original and final pipelines

| Step | Original | Final |
|---|---|---|
| Model class | `PatientToDrugModel` (`model.py`) | `OverlapPatientToDrugModel` (`model.py`) |
| z-score reference | tumour cohort | healthy breast tissue, std floored at its 10 % quantile |
| Patient profile | z-scores | PCA-shrunk profile, 81 directions |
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

The patient's deviation from the cohort is projected on the 81 principal directions that stand out
of the noise bulk, each weighted by its theoretical overlap with the true direction (spiked model,
random matrix theory). Only this personal part is denoised; the tumour-vs-healthy part is kept as is:

```
profile = (std_tumour / std_healthy) · z_shrunk + (mean_tumour − mean_healthy) / std_healthy
```

The number of directions comes from `python main.py eigen`, which compares the eigenvalue spectrum
of the gene covariance with the Marchenko-Pastur law and with a permutation null.

### Disease vote

A weighted sum of DistMult scores equals the score of the weighted mean embedding, because the
decoder is linear in the disease. Summing scores would therefore give back the pseudo-disease. The vote
uses **ranks** instead (reciprocal rank fusion), so a drug ranked first by one disease is not diluted:

```
score(drug) = Σ_d  w_d / (60 + rank of the drug for disease d)      w_d ∝ positive part of the PageRank score
```

### Pseudo-disease

The pseudo-disease is a vector in the same 512-dimensional space as the graph's node: the mean of the seed-gene embeddings (genes), the weighted mean of the top-10 disease embeddings (diseases), or the average of both (mix).

Averaging loses the disease information: fed to the decoder, the `mix` pseudo-disease ranks
breast-cancer drugs like a random disease does. This is why the final pipeline replaces it by the
**disease vote**, and why the pseudo-disease stage is left out of the `flow` figure
(`show_pseudo=True` puts it back).

The anchor is now a **voter inside the vote**: the `breast cancer` node votes with weight
`vote_anchor_w`, and the patient's PageRank diseases share `1 − vote_anchor_w` in proportion to their
scores. It is set by `vote_anchor` and `vote_anchor_w` in `BEST_MODEL_SETTINGS`, and swept by
`main.py sweep` with `param="vote_anchor_w"` (A6 of the appendix).

With `vote_anchor_w = 1` every patient gets the anchor's own ranking, so breast-cancer drugs then rank
well **by construction**: this variant is judged on personalisation (between-patient similarity) and on
the specificity AUROC, never on the breast-drug rank.

> `model.py` still contains the **earlier anchored variant**, which moved a real disease embedding by
> the patient's deviation (`h = unit(h_anchor) + λ · deviation`). It is off by default
> (`anchor="none"`), no action reaches it, and it is not part of the final pipeline. It is kept
> because it was explored during the project.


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

The first run maps Ensembl IDs to gene symbols with `mygene` (needs internet), the mapping is
cached in `results/ensembl2symbol.csv`.

---

## Usage

Everything runs through a single entry point, from `Pipeline/`. `main.py` takes one action and no
other option; the settings of every action are in `ACTION_SETTINGS`, near the end of `main.py`.

```bash
cd Pipeline
python main.py final            # held-out evaluation of the final pipeline
```

### The six actions

Six actions, one per figure of `plan_rapport.md`: **R** = report, **A** = appendix. They all use the
final pipeline (PCA-shrunk profile, healthy tissue, indicated drugs only), except `eigen`, which
only needs the expression matrix, and `versions`, which is precisely the ablation that removes the
healthy reference and the PCA shrinkage one at a time.

| Action | Figure | Question |
|---|---|---|
| `final` | R1 | held-out evaluation: the pipeline is fitted on the training patients, the test patients are predicted by a model that never saw them |
| `flow` | R2 | subtype accuracy and patient similarity at every stage, for the three configurations |
| `eigen` | A1 | eigenvalue spectrum of the gene covariance, justifies r = 81 |
| `versions` | A2 | ablations of the profile: what the healthy reference and the PCA shrinkage add |
| `pagerank` | A4 | which degree correction, α and minimum disease size, against the null controls |
| `sweep` | A3, A5-A7 | one setting at a time: `k`, `std_floor_q`, `rrf_k`, `vote_n`, `vote_anchor_w`, `vote_agg` |

Every action but `final` works on the **training patients only** (`split="train"`): the test patients are
kept unseen until the final figure. The setting swept by `sweep` is `param`, a key of `SWEEPS`.

`final` and `flow` compare the same three configurations (`analysis.HOLDOUT_CONFIGS`): the
**baseline** (`stationary`, α = 0.15, no size filter, pseudo-disease), **+ corrected PageRank**
(`null_z`, α = 0.5, ≥ 3 genes, pseudo-disease) and **+ disease vote** (same PageRank, rank vote of
200 diseases). Only the propagation and the drug step change between them.

`flow` measures subtype accuracy and between-patient similarity at every stage of the pipeline
(expression, signature, PageRank, pseudo-disease, drugs). `flow_compact.png` is the two-panel
version used in the report, `flow.png` the detailed one.

<!-- figure: figures/flow_indicated/flow_compact.png -->
<img src="figures/flow_indicated/flow_compact.png" width="100%" alt="flow">

### Train / test split

The patients are split **once**, stratified by PAM50 subtype, by `analysis.patient_split` (75 % train,
25 % test, fixed seed). Every option of the model was chosen on the training patients only; `final` is
the only action that touches the test patients. The split is controlled by `split`, `test_size` and
`split_seed` in `BEST_MODEL_SETTINGS`.

### Outputs

Tables go to `results/<action>/` and figures to `figures/<action>/`, with `-` replaced by `_`. The suffix
`_indicated` is added when only the drugs with a known indication are ranked, e.g. `results/final_indicated/`.

| Action | Main files |
|---|---|
| `final` | `final_summary.csv`, `final_specificity.csv`, `final_verdicts.csv`, `final_ceiling.csv`; `final.png` and `final_compact.png` / `.pdf` |
| `flow` | `flow_stages.csv`; `flow.png` and `flow_compact.png` / `.pdf` |
| `eigen` | `eigen_spectrum.csv`; `eigen_spectrum.png` |
| `versions` | in `results/fig1_signature_indicated/`: `normal_ref_summary.csv`, `normal_ref_per_patient.csv`, `normal_ref_specificity.csv`, `normal_ref_verdicts.csv`; 2 figures |
| `pagerank` | `pagerank_grid.csv`, `pagerank_grid_specificity.csv`, `pagerank_choice.csv`, `pagerank_grid_verdicts.csv`; `pagerank_1_grid.png` |
| `sweep` | `sweep_<param>_summary.csv`, `sweep_<param>_specificity.csv`, `sweep_<param>_verdicts.csv`, `sweep_<param>_ceiling.csv`; `sweep_<param>.png` / `.pdf` (in `results/sweep_<param>/`) |

> **Cached tables.** Every action but `eigen` reuses its CSV files when they exist. Changing a setting such as `k`,
> `r` or `vote_n` does **not** trigger a new computation: set `force=True` in `ACTION_SETTINGS`.

> **Partial saves.** `final`, `flow` and `sweep` write one file per unit of work (a fold, a
> configuration, a swept value) in `results/<action>/partial/`, as soon as that unit is done. If the
> run stops in the middle — the machine reboots, the terminal is closed — the **same command** picks it
> up where it stopped: the units on disk are read back, only the missing ones are computed. This is why
> those actions keep `force=False`: `force` only decides whether the final CSV tables are rebuilt, and
> it must not throw away finished units. To recompute from scratch, delete `results/<action>/`.

### Run everything (Windows, PowerShell)

Set these once per terminal. The thread cap keeps the machine cool enough to finish a long run;
UTF-8 is needed because the tables print greek letters and arrows.

```powershell
$env:OMP_NUM_THREADS = '2'; $env:OPENBLAS_NUM_THREADS = '2'; $env:PYTHONUTF8 = '1'
```

One command per figure. The sweep takes the setting to sweep as a second word, so nothing has to be
edited in the file (without it, the `param` of `ACTION_SETTINGS["sweep"]` is used):

| Figure | Command | Cost |
|---|---|---|
| A1 | `python main.py eigen` | short |
| A2 | `python main.py versions` | one fit per version |
| A4 | `python main.py pagerank` | 12 settings, 2 PageRanks replayed (the longest action) |
| R2 | `python main.py flow` | 3 configurations |
| R1 | `python main.py final` | 3 configurations, held-out patients |
| A5 | `python main.py sweep vote_agg` | shares one PageRank |
| A5 | `python main.py sweep vote_n` | shares one PageRank |
| A6 | `python main.py sweep vote_anchor_w` | shares one PageRank |
| A7 | `python main.py sweep rrf_k` | shares one PageRank |
| A7 | `python main.py sweep std_floor_q` | **one full refit per value** |
| A3 | `python main.py sweep k` | **one full refit per value** |

The four `vote_*` / `rrf_k` sweeps share **one** PageRank in total: the first of them writes
`results/shared_vote_pagerank_<settings>.npz` and the others read it back. `k` and `std_floor_q`
change the signature itself, so they refit the whole pipeline for every value — run those last.

> **`results/` is not versioned.** A fresh clone starts with no cached table: every action above has
> to be run once, even those whose figure is already committed in `figures/`.

---

## Main results

### Final pipeline (held-out)

`python main.py final` writes the held-out metrics of the three configurations, each against the two
null controls, to `results/final_indicated/final_summary.csv`. The specificity verdicts are in
`final_verdicts.csv` and the figure in `figures/final_indicated/final.png`.

### First pipeline (transcriptomics, k = 100, all 7,957 drugs ranked)

These results come from the pipeline **before** the PCA-shrunk profile, the corrected PageRank and the
disease vote. They are what motivated those changes. Drug ranks are out of all drugs, so they cannot
be compared with the ranks in the `_indicated` folders. The action names quoted below
(`signature-diag`, `compare`, `decoder`, ...) belonged to that pipeline and are **no longer in the
code**: only the six actions of the table above exist. The numbers are kept as a record of what was
measured, not as something that can be re-run.

| Question | Result |
|---|---|
| Sub-goal 1: breast disease in the top-10 diseases | original 0.4 % of patients (below null controls, ~1 %); healthy-tissue reference + `min_disease_genes` 13-15 % vs ~1.5 % for nulls |
| PAM50 subtype (balanced acc.) at each stage: expression / signature / diseases / pseudo-disease / drugs; nulls | cohort reference 0.75 / 0.63 / 0.50 / 0.44 / 0.37; healthy reference 0.75 / 0.67 / 0.58 / 0.54 / 0.50; nulls ~0.20 |
| Breast drugs, median rank: `hereditary breast ovarian cancer syndrome` node / `breast cancer` node / pseudo-disease, healthy reference / original `mix` / random disease | 19 / 2,485 / 5,662 / 6,732 / 6,930 |
| Patient specificity (AUROC): Basal disease / anti-HER2 in Her2 / endocrine therapy in luminal | original 0.50 / 0.50 / 0.55; healthy reference (up genes) 0.65 / 0.58 / 0.62 |
| Drug correction (`null_z`): breast drugs, median rank, real vs nulls | 2,760 vs ~2,950: the gain is mostly not patient-specific |
| Better signature: known breast genes in the signature vs downstream drugs | up to 8× enrichment, but drug ranks stay at the null level (~3,000) |
| Anchor `breast cancer`, λ = 0.25: median rank real vs nulls; endocrine therapy / anti-HER2 AUROC | 1,106 vs 1,130; 0.59 (nulls ~0.50) / 0.56 |
| Anchor `subtype_pred`: anti-HER2 AUROC | 0.88-0.90 — driven by the subtype classifier, nulls reach the same |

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
│   ├── main.py                   entry point
│   ├── load_data.py              load the data
│   ├── clean_data.py             ids → gene symbols, patients × genes matrix, tumour / normal alignment
│   ├── model.py                  signature, PCA-shrunk profile, PageRank, disease vote, drug scoring
│   ├── analysis.py               metrics, null controls, specificity, train / test split, held-out evaluation
│   ├── plotting.py               figures of main.py
│   └── tools.py                  small computation helpers
├── Data/                         local data (not versioned)
├── results/                      tables, one folder per experiment (not versioned)
├── figures/                      figures, one folder per experiment
├── README.md
├── plan_rapport.md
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
- `final` is the only action whose disease and drug metrics are held-out. The others compute them on
  the training patients, with a model fitted on those same patients (without labels); only their PAM50
  predictions are cross-validated.
- `final` fits the cohort statistics, the PCA and the PageRank null statistics on the training
  patients only, and the settings themselves (81 directions, PageRank correction, 200 voting diseases)
  were chosen there too, so the test patients play no part in any choice. Two things are still shared
  by both sides of the split: the tumour / normal offset, estimated on all patients, and the healthy
  reference. The evaluation rests on a single train / test split, not on repeated folds.
- The corrected PageRank raises between-patient similarity at the disease stage (`flow`): the model
  becomes very good at answering "breast cancer" for everyone, which improves sub-goal 1 and costs
  per-subtype specificity. The two sub-goals pull in opposite directions.
- All results use transcriptomics. Methylation is not used yet (needs a CpG → gene annotation,
  Illumina 450K manifest).

---

## Authors

Célia Budelot, Manon Cesbron Darnaud, Lucas Firouzi
