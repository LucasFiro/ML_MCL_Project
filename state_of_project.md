# State of the project

**Objective:** predict a personalized treatment from the omics of the patient.

## Pipeline

| step | input → output |
|---|---|
| 0. Profile | omics of the patient → one value per gene |
| 1. Signal | profile → `s = signature_breast_cancer + signature_patient` |
| 2. Disease prediction | `s` → ranked list of diseases (most → least likely) |
| 3. Treatment prediction | personalized embedding of the patient → ranked list of drugs |

- `signature_breast_cancer`: typical signature of breast cancer compared to healthy patients
- `signature_patient`: what differs from the other patients with breast cancer

## Evaluation

Every evaluation compares: `signature_breast_cancer` (ground truth), `signature_patient`, `s`, random genes.

| step | what is measured |
|---|---|
| 1 | subtype prediction (classification) |
| 2 | loss of information: subtype classification before / after PageRank |
| 2 | disease prediction: rank of known breast diseases (global recovery) |
| 2 | disease prediction: rank of known subtype diseases (personalized recovery) |
| 3 | to define: recovery of general breast cancer treatments (global) and of subtype treatments (personalized) |

## Elements of the model and options

**Profile** (then keep the k genes with the highest |z|)

| option | construction |
|---|---|
| z-scores | z-scores of the genes |
| PCA classic | PCA → keep r directions → gene space |
| PCA double selection | PCA → keep r directions → keep the m directions with the highest z-scores → gene space |
| PCA shrinkage | PCA → keep r directions → weight by the theoretical recovery overlap → gene space |

**Signature** (signed or not): `abs`, `abs_w`, `up`, `down`, `abs_minexpr`

**`signature_breast_cancer` (ground truth)**
- from the data: the 100 most expressed genes of the cohort
- with a healthy control: difference between the group and the control
- from the literature: known signature

**Disease prediction model**
- PageRank (positive input only)
- Random walk with restart (positive and negative input)

**Embedding** = weighted sum: anchor (global) + personalized
- anchor: pseudo-disease of the ground truth (mean embedding of the predictions for the breast signature), or the existing node "breast cancer"
- personalized: weighted pseudo-disease + signature, where pseudo-disease = mean embedding of the predictions for the patient signature

