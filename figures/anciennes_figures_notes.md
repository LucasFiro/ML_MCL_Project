# Notes des anciennes figures

Ces notes accompagnaient des figures produites par des actions qui ne sont plus dans le code
(voir le tag git `avant-refonte` pour les images elles-memes). Le raisonnement est conserve ici.

## anchor

Figure "anchor.png": Figure montrant que le décodeur marche bien sur un vrai noeuds maladie du sein, mais pas sur nos pseudo-maladies. L'idée est donc de partir d'un vrai noeud maladie puis d'ajouter la déviation propre à la patiente de poids lambda.

On test deux ancres:
- ligne du haut: le noeud "breast cancer", le même pour toutes
- ligne du bas: le noeud du sous-type prédit par un classifieur sur l'expression, en validation croisée. Seul Her2 a un noeud propre dans le graphe. Les autres sous-types utilisent "breast cancer".

## bottleneck

Figure "bottleneck.png": Ce que test la figure: À quelle étape du pipeline, l'information sur la patiente se perd. Elle suit les 5 étapes, de l'expression jusqu'aux médicaments, et pose deux questions à chaque étape. Elle teste aussi le décodeur TxGNN tout seul.

Panneaux A et D: que sait-on encore de la patiente?
À chaque étape, un classifieur essaie de retrouver le sous-type PAM50. Les étapes pour rappels sont: Expression, Signature, Maladies (PageRank), Pseudo-maladie et médicaments.

Panneaux B et E: Les patientes ont-elles des sorties différentes?
Pour chaque étape, on calcule la ressemblance moyenne entre les sorties de deux patientes.

Panneau C: Le décodeur TxGNN seul. On donne au décodeur soit de vrais nœuds maladie du graphe, soit nos pseudo-maladies. On regarde ensuite le rang médian des médicaments du sein sur 7957. Plus c'est bas, mieux c'est.

## compare

Les deux: Étude d'ablation: contribution de chaque modification. En partant du pipeline original, on ajoute une à une les modifications: référence tissu sain, plancher sur l'écart-type, gènes sur-exprimés uniquement, alpha = 0.5, maladies d'au moin 5 gènes, correction des scores de médicaments. À chaque étape, la vraie signature est comparée à des signatures aléatoires.

Petits mots:
Maladies : la référence saine et le filtre ≥ 5 gènes améliorent les résultats, et l'original était pire que le hasard.
Médicaments : presque aucun gain propre à la patiente. La correction fait progresser tout le monde de la même façon, gènes au hasard compris.

## normal_ref

Figure "normal_ref_0_controle.png": Contrôle du tissu sain comme référence. Avant d'utiliser les 113 échantillons de tissu mammaire sain comme référence, on vérifie qu'ils sont comparables aux tumeurs. Chaque gène est placé selon sa médiane dans le tissu sain et dans les tumeurs. Les deux jeux de données sont sur la même échelle, ce qui permet de calculer les z-scores des tumeurs par rapport au tissu sain. 

Figure "normal_ref_1_marqueurs.png":  Gènes marqueurs du cancer du sein dans la signature. On examine 12 gènes marqueurs connus, d'abord par leur z-score médian dans chaque sous-type, puis par la fraction de patientes chez qui ils entrent dans la signature. Avec la cohorte comme référence, les écarts sont faibles. Avec le tissu sain, la biologie attendue ressort.

Figure "normal_ref_2_resume.png":  Effet de la référence saine sur l'ensemble du pipeline. Cinq configurations comparées, chacune contre des signatures de gènes au hasard et de gènes de même degré:
- la référence cohorte, sans puis avec corrections
- la référence saine en |z|, puis en gènes sur-exprimés, sans puis avec corrections

Figure "normal_ref_3_specificite.png": Spécificité de la prédiction par cible. Pour chaque cible l'AUROC mesure si les patientes du sous-type concerné recoivent un score plus élevé que les autres. On le compare aux contrôles nuls.

## run

Figure "cv_results.png": Prédiction du sous-type PAM50 (validation croisée). On test si les scores de maladies obtenues après la diffusion dans le graphe contiennent encore l'information propre à chaque patiente. Un classifieur est entraîné en validation croisée à 5 plis pour retrouver le sous-type PAM50 à partir de ces scores. On compare ca a deux controles nuls: signatures tirés de gene au hasard et signature de gene au hasard mais de meme degré dans le graphe.

Figure "degree_bias.png": Comme le PageRank favorise les nœuds très connectés qui ressortiraient du coups chez toutes les patientes quel que soit leur profil. C'est pour ca qu'ici, pour chaque maladie, on trace la fraction de patientes chez qui elle apparait dans le top-10, en fonction de son nombre de voisins dans le graphe.

## signature_diag

Figure "signature_diag_1_grille.png":

Figure "signature_diag_2_resume.png":

Figure "signature_diag_3_specificite.png":

## specificity

Figure "patient_specificity": ATTENTION FIGURE FAITE AVANT AJOUT DES PATIENTS SAINS. Ce que la figure test: La prédiction est-elle propre à chaque patiente? Si le modèle a compris quelque chose, une patiente Her2 devrait avoir un meilleur score pour les médicaments anti-HER2 qu'une patiente d'un autre sous-type.

Panneau 1 et 2, AUROC: On classe toutes les patientes selon le score qu'elles reçoivent pour la maladie ou les médicaments ciblés, et on regarde si les patientes du bon sous-type sont en haut du classement. 0.5 signifie que le classement n'est pas mieux que le hasard et 1 qu'il est parfait.

Panneau 3: Il donne le pourcentage de patientes qui ont au moins une maladie "breast" dans leur top-10.


