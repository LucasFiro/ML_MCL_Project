Figure "normal_ref_0_controle.png": Contrôle du tissu sain comme référence. Avant d'utiliser les 113 échantillons de tissu mammaire sain comme référence, on vérifie qu'ils sont comparables aux tumeurs. Chaque gène est placé selon sa médiane dans le tissu sain et dans les tumeurs. Les deux jeux de données sont sur la même échelle, ce qui permet de calculer les z-scores des tumeurs par rapport au tissu sain. 

Figure "normal_ref_1_marqueurs.png":  Gènes marqueurs du cancer du sein dans la signature. On examine 12 gènes marqueurs connus, d'abord par leur z-score médian dans chaque sous-type, puis par la fraction de patientes chez qui ils entrent dans la signature. Avec la cohorte comme référence, les écarts sont faibles. Avec le tissu sain, la biologie attendue ressort.

Figure "normal_ref_2_resume.png":  Effet de la référence saine sur l'ensemble du pipeline. Cinq configurations comparées, chacune contre des signatures de gènes au hasard et de gènes de même degré:
- la référence cohorte, sans puis avec corrections
- la référence saine en |z|, puis en gènes sur-exprimés, sans puis avec corrections

Figure "normal_ref_3_specificite.png": Spécificité de la prédiction par cible. Pour chaque cible l'AUROC mesure si les patientes du sous-type concerné recoivent un score plus élevé que les autres. On le compare aux contrôles nuls.