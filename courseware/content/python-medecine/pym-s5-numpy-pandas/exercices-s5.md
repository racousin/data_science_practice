# Exercices — Un export hospitalier

Huit exercices notés sur la séance : calculer sur des tableaux NumPy sans
boucle (hypertension, scores z), lire un CSV avec les bonnes options,
résumer par classe d'âge, nettoyer un export de séjours, convertir des dates
saisies dans deux formats et joindre les séjours à la biologie. Chaque
exercice vaut 1 point, sauf mention « 2 points ». Vérifiez autant de fois
que vous voulez, sans pénalité ; la séance est validée à **70 %** des points.

Chaque exercice est une fonction qui reçoit ses données en argument : la
vérification construit de petits tableaux de patients et les passe à votre
fonction. Il n'y a pas de fichier à lire, et une fonction ne doit pas
dépendre des exemples de l'énoncé.

Les seuils cliniques utilisés sont des exemples pédagogiques, pas des outils
d'aide à la décision clinique.

<!-- notes: 75 minutes. Les exercices 1 à 3 (NumPy) vont vite : 15 min.
Le cœur de la séance est l'exercice 6 (2 points), le nettoyage : faire
lister les défauts de l'export au tableau avant de coder. Blocages
attendus : exercice 1, combiner deux conditions avec `and` (ValueError) au
lieu de `&` ; exercice 4, `right=False` oublié (le message cite 60 ans) ;
exercice 5, `dep` lu comme un nombre, le filtre sur "01" ne trouve rien ;
exercice 6, la taille corrigée par affectation en chaîne, sans effet (le
message le dit) ; exercice 8, `how="inner"` ou une jointure sur le format
long. Le notebook Colab reste l'exercice complet sur les vrais fichiers
(299 patients, 612 séjours) : à proposer en travail personnel. -->

## 1. Masques booléens : hypertension

Classification ESC/ESH 2018 de la pression systolique (PAS) : normale haute
de 130 à 139 mmHg, hypertension (HTA) à partir de 140 mmHg. Écrivez
`bilan_hta(pas)`, qui reçoit un tableau NumPy de PAS et renvoie un
dictionnaire à quatre clés, **sans boucle** :

- `"n_hta"` : le nombre de patients hypertendus ;
- `"part_hta"` : leur proportion, entre 0 et 1 ;
- `"n_normale_haute"` : le nombre de PAS dans [130, 140[ (deux conditions,
  combinées avec `&`) ;
- `"statut"` : un tableau de chaînes, `"HTA"` ou `"non HTA"`, construit avec
  `np.where`.

Exemple : pour `np.array([128, 151, 135])`, `n_hta` vaut 1, `part_hta`
1/3, `n_normale_haute` 1 et `statut` `["non HTA", "HTA", "non HTA"]`.

```mlarena:exercise id={{pym-s5-exercices}} key=bilan-hta
```

## 2. Scores z par broadcasting

La matrice `mesures` a une ligne par patient et une colonne par variable
(PAS, fréquence cardiaque, glycémie). Pour comparer des variables d'unités
différentes, on les centre-réduit colonne par colonne :
$z = (x - \bar{x}) / s$. Écrivez, sans boucle :

- `scores_z(mesures)` : le tableau des scores z, de même forme que
  `mesures` (moyennes et écarts types avec `axis=0`, `.std()` sans autre
  argument) ;
- `plus_atypique(mesures, colonne)` : l'indice de la ligne du patient dont
  la **valeur absolue** du score z de cette colonne est la plus grande
  (`np.abs`, puis `np.argmax`), en `int`. Un patient très en dessous de la moyenne est aussi
  atypique qu'un patient très au-dessus.

```mlarena:exercise id={{pym-s5-exercices}} key=scores-z
```

## 3. Lire du code : une vue NumPy

Qu'affiche ce code ? Répondez avant de l'exécuter, en recopiant exactement
ce que `print` afficherait.

```python
a = np.array([120, 130, 140])
b = a[:2]
b[0] = 0
print(a)
```

```mlarena:exercise id={{pym-s5-exercices}} key=vue-numpy
```

## 4. Mortalité par classe d'âge

Écrivez `mortalite_par_age(ic)`. Le DataFrame `ic` a une ligne par patient
et les colonnes `age` et `deces` (1 si le patient est décédé pendant le
suivi, 0 sinon). La fonction :

1. ajoute à `ic` une colonne `classe_age` avec `pd.cut` : bornes
   `[0, 60, 75, 120]`, étiquettes `"<60"`, `"60-74"`, `"75+"`, intervalles
   fermés à gauche (`right=False` : 60 ans est dans `"60-74"`) ;
2. renvoie le taux de décès par classe, une Series indexée par les
   étiquettes (`groupby("classe_age", observed=True)`).

```mlarena:exercise id={{pym-s5-exercices}} key=mortalite-age
```

## 5. Options de `read_csv` : le pic de réanimation

Un export de Santé publique France donne, par département (`dep`) et par
jour (`jour`), le nombre de patients COVID-19 hospitalisés (`hosp`) et en
réanimation (`rea`). Écrivez `pic_reanimation(texte_csv, dep)` : elle reçoit
le **contenu** du fichier, une chaîne, et un code de département comme
`"01"` ou `"75"`. Lisez le texte avec `pd.read_csv(io.StringIO(texte_csv),
...)` de sorte que :

- `dep` reste du texte (sinon `"01"` devient `1` ; option `dtype`) ;
- `jour` soit lu comme une date (option `parse_dates`).

Renvoyez le dictionnaire `{"pic": ..., "jour": ...}` : le maximum de `rea`
pour ce département et le jour de ce maximum (`idxmax` donne l'étiquette de
la ligne du maximum).

```mlarena:exercise id={{pym-s5-exercices}} key=pic-reanimation
```

## 6. Nettoyer un export de séjours (2 points)

Un export de séjours hospitaliers (`id_sejour`, `sexe`, `age`, `taille_cm`,
`glycemie`) a les défauts habituels. Écrivez `nettoyer_sejours(brut)`, qui
renvoie le DataFrame corrigé, en cinq étapes :

1. retirer les lignes en double, puis renuméroter l'index de 0 à n − 1
   (`reset_index(drop=True)`) ;
2. ramener `sexe` à `"F"` ou `"M"` : `"F"`, `"f"`, `"Femme"` donnent `"F"` ;
   `"M"`, `"Homme"` donnent `"M"` (un dictionnaire et `.map`) ;
3. `taille_cm` : une valeur inférieure à 3 a été saisie en mètres ; la
   multiplier par 100, avec un masque et `.loc` ;
4. `glycemie` : une valeur supérieure à 4 est en mmol/L ; la convertir en g/L
   (diviser par 5,551) avec `np.where` ;
5. `age` : 999 veut dire « inconnu » ; le remplacer par `np.nan`.

Les valeurs manquantes (taille, glycémie) doivent le rester.

```mlarena:exercise id={{pym-s5-exercices}} key=nettoyer-sejours
```

## 7. Deux formats de date et la durée de séjour

Dans l'export, `date_entree` mélange deux formats, `AAAA-MM-JJ` et
`JJ/MM/AAAA` ; `date_sortie` est toujours en `AAAA-MM-JJ`. Écrivez
`durees_sejour(sejours)`, qui renvoie la Series des durées de séjour en
jours. Convertissez `date_entree` en deux passes de `pd.to_datetime`, une par
format, avec `errors="coerce"`, combinées par `fillna` ; puis
`(sortie - entree).dt.days`. Exemple : entrée `"03/02/2025"` (le 3 février),
sortie `"2025-02-10"` : 7 jours.

```mlarena:exercise id={{pym-s5-exercices}} key=durees-sejour
```

## 8. Biologie : pivot, merge et agg (2 points)

Les résultats de biologie arrivent au format long : une ligne par mesure,
avec les colonnes `id_patient`, `examen` (`"crp"`, `"hemoglobine"`…) et
`valeur`. Les séjours ont les colonnes `id_sejour`, `id_patient`, `service`,
`duree_sejour` et `deces`. Écrivez deux fonctions :

- `joindre_biologie(sejours, examens)` : passez `examens` au format large
  (une ligne par patient, une colonne par examen, `pivot`), puis joignez-le
  à `sejours` sur `id_patient` en gardant **chaque séjour, et seulement les
  séjours** : un patient sans biologie garde son séjour, avec `NaN` ; un
  patient hospitalisé deux fois a ses résultats sur ses deux séjours ;
- `resume_par_service(sejours)` : un DataFrame indexé par service, avec trois
  colonnes nommées dans cet ordre, `n` (nombre de séjours), `duree_moy`
  (durée moyenne) et `mortalite` (taux de décès), construit avec `agg`.

```mlarena:exercise id={{pym-s5-exercices}} key=biologie-jointure
```

## Pour aller plus loin, hors ligne

Le notebook de la séance reprend ces exercices sur les vrais fichiers : les
299 patients du jeu *Heart failure clinical records*, les hospitalisations
COVID-19 de Santé publique France, et le nettoyage pas à pas d'un export de
612 séjours hospitaliers, joint ensuite à des résultats de biologie. Il
ajoute des cellules « Lire du code » (`loc` contre `iloc` après un tri,
filtres enchaînés) et une partie facultative (`pivot_table`, `melt`). Comptez
environ 1 h 15.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/racousin/ai_for_medicine/blob/main/python-medecine/notebooks/pym-s5-exercices.ipynb)

La [correction](https://colab.research.google.com/github/racousin/ai_for_medicine/blob/main/python-medecine/notebooks/pym-s5-exercices-correction.ipynb)
est à ouvrir après avoir cherché.

Pour travailler hors de Colab : téléchargez le fichier `.ipynb` (Fichier →
Télécharger), installez les bibliothèques avec `pip install numpy pandas`,
et ouvrez-le avec `jupyter lab` ou VS Code. Les données sont lues depuis
GitHub : une connexion Internet est nécessaire.
