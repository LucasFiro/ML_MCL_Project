# Plan du rapport — options du modèle et études à mener

**En gras : la valeur retenue pour le pipeline final.**

Budget : **4 pages**. Le corps du rapport ne contient que les **figures finales** ; toutes les
études de paramètres partent en **annexe**.

| Statut | Signification |
|---|---|
| **R** | figure du corps du rapport (résultat final) |
| **A*n*** | étude de paramètre, figure *n* en annexe (section 8) |
| **#** | justifié par un chiffre dans une phrase, sans figure |
| **constr.** | justifié par construction — une phrase de raisonnement, pas une étude |

---

## 1. Profil de la patiente

| Option | Valeurs | Retenu | Statut |
|---|---|---|---|
| Référence du z-score | cohorte / tissu sain | **tissu sain** | A2 |
| Débruitage PCA (overlap shrinkage) | avec / sans | **avec** | A2 |
| Nombre de directions `r` | — | **81** (spikes hors du bulk, patientes d'entraînement) | A1 |
| Plancher de l'écart-type `std_floor_q` | 0 … 0.3 | **0.1** | A7 |

## 2. Signature

| Option | Valeurs | Retenu | Statut |
|---|---|---|---|
| Taille `k` | 10 … 5000 | **100** | A3 |
| Critère de sélection | — | **\|z\| le plus grand** | constr. |
| Poids de départ du PageRank | — | **z signé** | constr. |

> **Justification par construction, à écrire en une phrase :** la signature est *par définition*
> l'ensemble des gènes les plus sur- ou sous-exprimés, donc la sélection se fait sur **\|z\|** ;
> et comme le sens de l'écart (sur- ou sous-expression) porte de l'information biologique, les
> poids de départ du PageRank gardent le **signe** du z.

## 3. PageRank

> La configuration « PageRank corrigé » change trois choses. **Une étude par changement**, sinon on
> ne peut pas dire laquelle agit.

| Option | Valeurs | Retenu | Statut |
|---|---|---|---|
| Correction de degré | aucune (`stationary`) / `null_z` | **`null_z`** | A4 |
| Probabilité de redémarrage α | 0.15 / 0.5 | **0.5** | A4 |
| Taille minimale d'une maladie | 0 / 3 gènes | **3** | A4 |

## 4. Passage aux médicaments (décodeur)

Le décodeur DistMult de TxGNN est **le même** partout. Ce qui change, c'est ce qu'on lui envoie et
comment on agrège ses sorties.

**Le vote des maladies est la seule route retenue.** Les vraies maladies sont décodées une par une,
puis fusionnées par rangs (RRF).

> **Pourquoi pas la pseudo-maladie (une moyenne d'embeddings envoyée au décodeur)** — argument
> théorique, une phrase : DistMult est **linéaire** en la maladie, donc une somme pondérée de scores
> *est* le décodeur appliqué à la moyenne des embeddings. Moyenner ne peut donc pas garder les
> maladies distinctes ; il faut une agrégation **non linéaire**, d'où les rangs.
> Chiffre à citer : rang médian **549** (pseudo-maladie) contre **114** (vote), sur 1801.

| Option du vote | Valeurs | Retenu | Statut |
|---|---|---|---|
| Nombre de maladies votantes | 10 / 50 / 100 / 200 | **200** | A5 |
| Agrégation | `rrf` / `percentile` / `linear` | **`rrf`** | A5 |
| Poids des votantes | score / rang / uniforme | **score** | # |
| Lissage `rrf_k` | 1 … 200 | **60** | A7 |
| Correction des médicaments « hubs » | aucune / `null_z` | **`null_z`** | # |
| Ancre dans le vote `vote_anchor_w` | 0 … 1 | **0** | A6 |

> ⚠️ Le `null_z` des **médicaments** (avant le classement, par maladie) n'est pas celui du
> **PageRank** (section 3). Deux corrections différentes, à ne pas confondre dans le texte.

## 5. Pool de médicaments classés

| Option | Valeurs | Retenu | Statut |
|---|---|---|---|
| Médicaments classables | tous (7 957) / indiqués (1 801) | **indiqués** | # |

> Les rangs obtenus avec les deux pools **ne sont pas comparables**. À annoncer une fois.

---

## 6. Protocole d'évaluation

**Contrôles nuls.** Chaque figure compare la vraie signature à deux contrôles, qui refont tourner
tout le pipeline avec d'autres gènes :
- `random` — *k* gènes au hasard ;
- `degree_matched` — *k* gènes au hasard **de même degré** dans le graphe (teste la topologie).

Les poids de départ du PageRank sont lus sur les gènes **réellement tirés** : la seule différence
entre le vrai modèle et un contrôle est donc le **choix** des gènes.

**Cibles de spécificité.** HER2 → anti-HER2, Luminal → endocrinien.
⚠️ `Luminal → endocrinien` ne repose que sur **1 médicament trouvé sur 5** : AUROC très instable,
à présenter avec son intervalle de confiance ou à abandonner.

**Plafond.** Rang médian obtenu en envoyant le vrai nœud `breast cancer` au décodeur.

**Découpage des données.**
1. Un **test set** (25 %) mis de côté une fois pour toutes, stratifié par sous-type, graine fixée.
2. **Toutes** les études d'annexe sur le train, avec validation croisée interne.
3. Le test set servant **une seule fois**, pour la figure finale du corps du rapport.

> Sans ça, les réglages sont choisis sur les mêmes patientes que celles qui donnent le chiffre
> final : une validation croisée simple est honnête sur l'**ajustement**, pas sur la **sélection**.

### Métrique de décision

**Déclarée à l'avance : l'AUROC de spécificité (HER2 → anti-HER2).** C'est elle qui tranche la
valeur retenue dans **toutes** les études d'annexe. Les autres métriques sont montrées à titre
d'information.

> Sans cette règle, on choisit pour chaque paramètre la métrique qui l'arrange — un réglage sur le
> rang du sein, le suivant sur la spécificité. C'est le choix de la métrique qui devient le
> degré de liberté caché. Une seule métrique décide, et on le dit.

---

## 7. Figures du corps du rapport

| # | Figure | Type | Panneaux | Montre |
|---|---|---|---|---|
| **R1** | **Évaluation finale sur le test set** | barres groupées | 6 panneaux, réel vs 2 contrôles nuls | la performance annoncée |
| **R2** | Information à chaque étape (`flow`) | courbes par étape | sous-type et similarité | où l'information se perd |

> R2 : l'étape « pseudo-maladie » est **retirée** (réglage `show_pseudo=False`). La figure montre
> expression → signature → PageRank → médicaments.

### Chiffres à citer dans le texte (sans figure)

- pseudo-maladie **549** vs vote **114** (rang médian sur 1801) ;
- correction `null_z` des médicaments « hubs » : avec / sans ;
- poids des votantes : score / rang / uniforme ;
- pool `indiqué` (1 801) vs `all` (7 957) ;
- plafond : rang médian avec le vrai nœud `breast cancer` ;
- hasard : rang médian 900, accuracy équilibrée 1/5.

---

## 8. Annexe — études de paramètres

Toutes sur le **train** uniquement.

### Format commun

Les figures d'annexe ne sont **ni des `flow`** (qui ont les étapes du pipeline en abscisse), **ni
les barres de R1** (qui ont les configurations en abscisse). Elles ont **la valeur du paramètre**
en abscisse, parce qu'elles répondent à une autre question : *quelle valeur choisir ?*

Trois panneaux, les mêmes partout, une courbe par condition (réel, `random`, `degree_matched`) :

| Panneau | Métrique | Sens | Repères à tracer |
|---|---|---|---|
| **A** | rang médian des médicaments du sein (sur 1801) | plus bas = mieux | hasard ≈ 900, plafond ≈ 30 |
| **B** | **AUROC HER2 → anti-HER2** — *métrique de décision* | plus haut = mieux | 0.5 |
| **C** | similarité entre patientes | 1 = toutes la même ordonnance | — |

> Le panneau C ne sert pas partout, mais il est **indispensable pour A6** : quand l'ancre monte, le
> rang du sein s'améliore (A) pendant que la similarité s'envole (C) — les patientes reçoivent
> toutes la même liste. C'est tout le propos de cette figure.

### Les figures

| # | Étude | Type | Balayage | Justifie |
|---|---|---|---|---|
| **A1** | Spectre des valeurs propres | histogramme + bulk de Marchenko-Pastur | — | `r` = 81 |
| **A2** | Ablations du profil | barres groupées | cohorte vs tissu sain · avec/sans PCA | section 1 |
| **A3** | Taille de la signature | courbes | `k` ∈ {10, 50, 100, 500, 1000} | section 2 |
| **A4** | Corrections du PageRank | barres groupées | correction · α · taille minimale | section 3 |
| **A5** | Réglages du vote | courbes + barres | votantes ∈ {10, 50, 100, 200} · agrégation | section 4 |
| **A6** | Ancre dans le vote | courbes (panneau C essentiel) | `vote_anchor_w` ∈ {0, 0.25, 0.5, 0.75, 1} | section 4 |
| **A7** | Réglages de second ordre | courbes, deux colonnes | `std_floor_q` ∈ {0, 0.05, 0.1, 0.2, 0.3} · `rrf_k` ∈ {1, 10, 30, 60, 120, 200} | sections 1 et 4 |

**A1, A2 et A4 ne sont pas des balayages** : leurs valeurs sont discrètes et non ordonnées, donc
barres groupées (ou histogramme pour A1) et non courbes. A5 est mixte : courbe pour le nombre de
votantes, barres pour l'agrégation.

> **À implémenter : A3, A6 et A7 n'existent pas dans le code.** Ce sont tous des balayages à un
> paramètre avec les mêmes métriques : **une seule action générique** les couvre. Deux chemins
> selon le coût — `k` et `std_floor_q` changent la signature, donc un réajustement complet par
> valeur ; `rrf_k` et `vote_anchor_w` ne changent que la fusion des votes, donc **un seul PageRank**
> réutilisé pour toutes les valeurs.

---

## 9. Limites à écrire dans le rapport

- **Graphe de diffusion.** Il ne contient que `protein_protein` et `disease_protein` : aucune arête
  `indication`. Le PageRank ne peut donc pas atteindre les médicaments par le lien même sur lequel
  il est évalué. **C'est un point fort, à dire.**
- **Embeddings pré-entraînés.** TxGNN a été entraîné sur le graphe entier, arêtes `indication`
  comprises, et les médicaments de référence sont définis par ces mêmes arêtes. Un découpage
  train/test des *patientes* ne corrige pas ça. Identique pour toutes les configurations, donc les
  comparaisons restent valides — mais à nommer.
- **Effectifs des cibles de spécificité.** Voir le point sur `Luminal → endocrinien`. La métrique de
  décision repose donc sur **4 médicaments sur 5 trouvés** pour HER2 : à dire aussi.
- **Ancre.** Écartée du pipeline final : elle fait remonter les médicaments du sein par
  construction, ce qui invalide les panneaux « sein dans le top 10 » et « rang du médicament du
  sein ». Conservée comme étude de personnalisation (A6).
- **Balayages à un paramètre.** Les études d'annexe font varier un réglage à la fois, les autres
  restant à leur valeur finale. On ne teste donc pas les interactions entre réglages.
