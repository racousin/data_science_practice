# Exercices — Insuffisance cardiaque et COVID-19

Huit exercices notés, directement dans la page : écrivez votre code, puis
cliquez sur **Vérifier**, autant de fois que vous le souhaitez. Chaque exercice
vaut 1 point, sauf la grille des quatre constantes (2 points). La séance est
**validée à 70 %** des points. Les données sont de petits tableaux construits
par la vérification et passés en argument à vos fonctions : constantes
vitales de réanimation (`vitaux`), hospitalisations COVID-19 par département
(`covid`) et 12 patients en insuffisance cardiaque (`ic`), avec les mêmes
colonnes que les fichiers du cours.

Pour les graphiques, la fonction **renvoie l'Axes** (`ax`) : la vérification
lit ses courbes, ses étiquettes et son titre.

<!-- notes: 90 minutes avec la partie hors ligne. Exercices notés : 1 à 4
(constantes de réanimation : Matplotlib pour 1, 2 et 4, pandas pour 3), 5 et 6
(séries temporelles COVID-19), 7 et 8 (analyse exploratoire). Points de blocage attendus :
exercice 2 (zip sur axes.flat et un dictionnaire, fig.suptitle), exercice 3
(strictement sous le seuil : 92 pile ne compte pas), exercice 6 (diff puis
rolling, et les valeurs manquantes du début), exercice 7 (retirer id_patient
avant corr, la valeur absolue, Spearman). Faire formuler l'interprétation de
l'exercice 8 à l'oral et corriger "l'anémie n'a pas d'effet". Le notebook
Colab garde les graphiques complets (axe de dates, heatmap, pairplot), les
tests scipy et les deux figures trompeuses. -->

---

## 1. La fréquence cardiaque d'un patient

`vitaux` est au format long : une ligne par patient et par heure, colonnes
`id_patient`, `heure`, `frequence_cardiaque` (bpm), `pression_systolique`
(mmHg), `spo2` (%) et `temperature` (°C).

Écrivez `tracer_fc(vitaux, patient)` : gardez les lignes du patient
`patient`, tracez sa fréquence cardiaque en fonction de l'heure (une seule
courbe), nommez l'axe x `"Heure"`, l'axe y avec son unité (il doit contenir
`bpm`), donnez un titre qui contient l'identifiant du patient, et renvoyez
`ax`. Exemple : `tracer_fc(vitaux, "R01").get_title()` contient `"R01"`.

```mlarena:exercise id={{pym-s6-exercices}} key=courbe-fc
```

---

## 2. Les quatre constantes d'un patient (2 points)

Le dictionnaire `CONSTANTES` (donné) associe chaque colonne à son nom affiché :
fréquence cardiaque, pression systolique, SpO₂, température, dans cet ordre.

Écrivez `tracer_constantes(vitaux, patient)` : une grille 2 × 2
(`plt.subplots(2, 2, sharex=True)`), une constante par case dans l'ordre de
`CONSTANTES` (en parcourant `axes.flat`), chaque case titrée par le nom de sa
constante, et un titre général qui contient l'identifiant du patient
(`fig.suptitle`). La fonction renvoie `fig, axes`.

```mlarena:exercise id={{pym-s6-exercices}} key=constantes-grille
```

---

## 3. Les patients qui se dégradent

Écrivez `patients_deteriores(vitaux, seuil=92)`, qui renvoie la **liste
triée** des identifiants des patients dont la SpO₂ est descendue
**strictement sous** `seuil` au moins une fois (le minimum par patient :
`groupby` puis `min`). Un patient dont la SpO₂ touche 92 % pile n'est pas sous
92 %. Si aucun patient ne passe sous le seuil, la liste est vide.

Le seuil de 92 % est un repère pédagogique, pas une règle de décision.

```mlarena:exercise id={{pym-s6-exercices}} key=spo2-deteriores
```

---

## 4. Trouvez l'erreur : un tableau d'Axes

`fc_et_temperature(p)` reçoit les lignes d'un seul patient et doit tracer,
côte à côte, sa fréquence cardiaque (case de gauche) et sa température (case
de droite), l'axe x `"Heure"` nommé dans les deux cases, puis renvoyer le
tableau `ax` des deux Axes. Le code fourni plante : lisez le message
d'erreur, puis corrigez-le en gardant `plt.subplots(1, 2)`.

```mlarena:exercise id={{pym-s6-exercices}} key=erreur-subplots
```

---

## 5. COVID-19 : la courbe nationale et son pic

`covid` a une ligne par département (`dep`) et par jour (`jour`, une date) ;
`hosp` et `rea` comptent les patients présents ce jour-là à l'hôpital et en
réanimation.

- `national_par_jour(covid)` renvoie un DataFrame indexé par `jour`, avec les
  colonnes `hosp` et `rea` : leur somme sur tous les départements.
- `jour_du_pic(national)` renvoie le **jour** où `hosp` est maximal (pas la
  valeur du maximum : pensez à `idxmax`).

```mlarena:exercise id={{pym-s6-exercices}} key=covid-national
```

---

## 6. Décès quotidiens et moyenne glissante

Dans `covid`, `dc` est un **cumul** de décès à l'hôpital. Écrivez
`deces_glissants(covid, fenetre=7)`, qui renvoie une Series indexée par jour :

1. la somme nationale de `dc` pour chaque jour ;
2. les décès du jour, différence avec la veille (`.diff()`) ;
3. leur moyenne glissante sur `fenetre` jours (`.rolling(fenetre).mean()`).

Les premières valeurs manquent : une pour `diff`, `fenetre - 1` pour
`rolling`.

```mlarena:exercise id={{pym-s6-exercices}} key=deces-glissants
```

---

## 7. La variable la plus corrélée au décès

`ic` a une ligne par patient : `id_patient` (texte), puis des colonnes
numériques (`age`, `anemie`, `creatinine`, `fraction_ejection`, ...) et
`deces` (0 ou 1). Écrivez `variable_la_plus_correlee(ic)`, qui renvoie le
**nom** de la variable dont la corrélation de **Spearman** avec `deces` est la
plus forte **en valeur absolue**, `deces` lui-même exclu. Retirez
`id_patient` avant de calculer la matrice de corrélation.

```mlarena:exercise id={{pym-s6-exercices}} key=correlation-deces
```

---

## 8. Lire une p-valeur

Sur les 299 patients du cours, 36 % des patients anémiques sont décédés
pendant le suivi, contre 29 % des autres. Le test du χ² d'indépendance entre
`anemie` et `deces` donne $p \approx 0{,}31$. Choisissez l'interprétation
correcte.

```mlarena:exercise id={{pym-s6-exercices}} key=p-valeur-anemie
```

---

## Pour aller plus loin, hors ligne

Le notebook de la séance reprend ces exercices sur les fichiers complets
(48 heures de réanimation pour 12 patients, toutes les hospitalisations
COVID-19 depuis 2020, les 299 patients) et ajoute ce qu'une vérification en
ligne ne peut pas noter : l'axe de dates (`ConciseDateFormatter`), la
comparaison de trois départements, les histogrammes et la heatmap seaborn, le
`pairplot`, les tests de Mann-Whitney et du χ² avec scipy, deux figures
volontairement trompeuses (un axe tronqué, un double axe y) et un exercice sur
les tests multiples.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/racousin/ai_for_medicine/blob/main/python-medecine/notebooks/pym-s6-exercices.ipynb)

La correction, à ouvrir après avoir cherché :
[pym-s6-exercices-correction.ipynb](https://colab.research.google.com/github/racousin/ai_for_medicine/blob/main/python-medecine/notebooks/pym-s6-exercices-correction.ipynb).

**Hors de Colab.** Téléchargez le fichier `.ipynb` (menu *Fichier →
Télécharger*), installez les bibliothèques avec
`pip install pandas matplotlib seaborn scipy jupyter`, puis ouvrez-le avec
`jupyter notebook`. Une connexion internet est nécessaire : les données sont
lues depuis GitHub.
