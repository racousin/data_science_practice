# Lab 2 — Un agent à règles

Vous construisez un agent qui réfléchit : gagner quand c'est possible, sinon
bloquer l'adversaire, sinon éviter le coup qui lui offre la victoire, de
préférence au centre. Il repose sur de petites fonctions sur une grille 6 × 7,
chacune vérifiée sur des positions dessinées en texte. Comptez environ 60
minutes ; le livrable est le notebook au vert et un `AgentRegles` qui bat
l'agent aléatoire au moins 90 fois sur 100.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/racousin/ai_for_medicine/blob/main/python-medecine/notebooks/pym-s8-lab-2.ipynb)

La [correction](https://colab.research.google.com/github/racousin/ai_for_medicine/blob/main/python-medecine/notebooks/pym-s8-lab-2-correction.ipynb)
est à ouvrir après avoir cherché.

**Les exercices**

1. `vers_grille` : de l'observation `(6, 7, 2)` à une grille d'entiers 0 / 1 / 2.
2. `coups_valides` : les colonnes dont la case du haut est vide.
3. `ligne_libre` : où tombe le pion.
   — *Lire du code 1* : `b = a` contre `a.copy()`.
4. `simuler_coup` : jouer sur une copie.
5. Les 69 fenêtres de quatre cases (quatre directions).
6. `est_gagnant` : quatre pions alignés.
   — *Trouvez l'erreur* : une recherche de coup gagnant qui abîme la grille.
7. `coup_gagnant`, la version correcte.
8. `coups_surs` : ne pas jouer sous la case qui manque à l'adversaire.
9. `AgentRegles` : les quatre règles, testées sur des positions, puis 100 parties.
   — *Lire du code 2* : gagner ou bloquer, que joue l'agent ?
10. Pour aller plus loin (facultatif) : la double menace.

Hors de Colab, téléchargez le fichier `.ipynb` et installez
`pip install "pettingzoo[classic]" matplotlib`.

## Vérifier les fonctions de la grille en ligne

Les exercices 1, 2, 3 et 6 du notebook sont aussi vérifiés ici, dans la
page : écrivez la fonction sous l'énoncé, cliquez sur **Vérifier**. Chaque
exercice vaut 1 point ; vérifiez autant de fois que vous voulez, la séance
est validée à **70 %** des points, soit 3 fonctions sur 4.

La grille est un tableau NumPy de 6 lignes × 7 colonnes d'entiers :
`0` = vide (`VIDE`), `1` = un de mes pions (`MOI`), `2` = un pion de
l'adversaire (`ADV`). La ligne `0` est **en haut**, la ligne `5` en bas.
Chaque squelette définit déjà `LIGNES, COLONNES = 6, 7` et ces trois
constantes.

### 1. `vers_grille`

L'agent reçoit une observation de forme `(6, 7, 2)` : le canal 0 vaut 1 là
où j'ai un pion, le canal 1 là où l'adversaire en a un. Écrivez
`vers_grille(observation)`, qui renvoie la grille 6 × 7 d'entiers 0 / 1 / 2
en une opération NumPy (pensez à `.astype(int)`). L'observation peut arriver
en liste de listes : commencez par `np.asarray`.

```mlarena:exercise id={{pym-s8-exercices}} key=vers-grille
```

### 2. `coups_valides`

Écrivez `coups_valides(grille)`, qui renvoie la **liste des indices** des
colonnes jouables, dans l'ordre : celles dont la case du haut (ligne 0) est
vide. Sur une grille vide : `[0, 1, 2, 3, 4, 5, 6]`.

```mlarena:exercise id={{pym-s8-exercices}} key=coups-valides
```

### 3. `ligne_libre` : où tombe le pion

Écrivez `ligne_libre(grille, col)`, qui renvoie la ligne où tombe un pion
lâché dans la colonne `col` : la case vide la plus **basse**. Parcourez les
lignes de 5 à 0 avec `range(LIGNES - 1, -1, -1)` ; renvoyez `None` si la
colonne est pleine. Sur une grille vide, `ligne_libre(grille, 3)` vaut `5`.

```mlarena:exercise id={{pym-s8-exercices}} key=ligne-de-chute
```

### 4. `est_gagnant` (1 point)

Écrivez `est_gagnant(grille, joueur)`, qui renvoie `True` si `joueur`
(`MOI` ou `ADV`) a quatre pions alignés quelque part sur la grille,
horizontalement, verticalement ou dans l'une des **deux** diagonales, et
`False` sinon. Méthode du notebook : construire une fois la liste des 69
fenêtres de quatre cases alignées (chaque case de départ, quatre directions,
en gardant les fenêtres qui restent dans la grille), puis chercher une
fenêtre dont toutes les cases valent `joueur`. Les alignements au bord de la
grille comptent ; quatre pions qui « continuent » d'une ligne à la suivante
ne sont pas alignés.

```mlarena:exercise id={{pym-s8-exercices}} key=est-gagnant
```

<!-- notes: Le notebook reprend en tête la correction du lab 1 : un binôme en
retard peut commencer ici. Points de blocage attendus : l'ordre des lignes
(0 en haut, 5 en bas) dans ligne_libre, et l'aliasing — le « Trouvez
l'erreur » qui suit l'exercice 6 est le même piège que le Lire du code 1
(avant l'exercice 4), le faire remarquer. Demander pourquoi « gagner » passe
avant « bloquer » (Lire du code 2, après l'exercice 9) avant d'exécuter. Les exercices 1, 2, 3 et 6
sont aussi vérifiés dans la page (section « Vérifier les fonctions de la
grille en ligne », 4 points, validée à 70 %, soit 3 fonctions sur 4) :
faire vérifier chaque fonction
avant de l'utiliser dans AgentRegles. Erreurs que le retour signale : la
ligne 5 au lieu de la ligne 0 dans coups_valides, range(LIGNES - 1, 0, -1)
qui oublie la ligne du haut, une seule diagonale, la grille aplatie. -->
