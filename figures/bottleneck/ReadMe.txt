Figure "bottleneck.png": Ce que test la figure: À quelle étape du pipeline, l'information sur la patiente se perd. Elle suit les 5 étapes, de l'expression jusqu'aux médicaments, et pose deux questions à chaque étape. Elle teste aussi le décodeur TxGNN tout seul.

Panneaux A et D: que sait-on encore de la patiente?
À chaque étape, un classifieur essaie de retrouver le sous-type PAM50. Les étapes pour rappels sont: Expression, Signature, Maladies (PageRank), Pseudo-maladie et médicaments.

Panneaux B et E: Les patientes ont-elles des sorties différentes?
Pour chaque étape, on calcule la ressemblance moyenne entre les sorties de deux patientes.

Panneau C: Le décodeur TxGNN seul. On donne au décodeur soit de vrais nœuds maladie du graphe, soit nos pseudo-maladies. On regarde ensuite le rang médian des médicaments du sein sur 7957. Plus c'est bas, mieux c'est.