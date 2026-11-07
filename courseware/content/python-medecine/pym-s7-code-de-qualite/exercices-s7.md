# Exercices — Le package medcalc

Huit exercices notés sur le package `medcalc` de la séance : ses modules
`conversions` et `scores`, des tests qui doivent attraper des bugs, un bug à
trouver, un fichier à remettre aux normes PEP 8 et deux questions de lecture.
Chaque exercice vaut 1 point, sauf mention « 2 points ». Vérifiez autant de fois
que vous voulez, sans pénalité ; la séance est validée à **70 %** des points.

Ici, chaque module tient dans une seule cellule de code : pas de dossier, pas de
`pip install`. `pytest` n'est pas disponible dans la vérification : vos tests
sont des fonctions `test_...` écrites avec `assert`, `math.isclose` à la place de
`pytest.approx`, et une fonction `leve` (donnée) à la place de `pytest.raises`.
`math.isclose(a, b)` tolère par défaut un écart relatif de 10⁻⁹ seulement : pour
une valeur arrondie calculée à la main, donnez la tolérance,
`math.isclose(imc(70, 1.75), 22.86, abs_tol=0.01)`.

Les formules et seuils médicaux sont des exemples pédagogiques, pas des outils
d'aide à la décision clinique.

<!-- notes: 90 minutes. Ordre conseillé : 1 et 2 (écrire), puis 3 et 4
(tester), puis 5 à 8. Les étudiants bloquent surtout sur trois points :
(1) l'exercice 4, où un test qSOFA sans valeur seuil (FR = 22, PAS = 100)
laisse passer les bugs "> 22" et "< 100" : c'est le message à faire passer ;
le retour nomme le bug non détecté ; (2) l'exercice 3, où une comparaison
exacte de flottants fait échouer le test sur le bon code : le retour dit
"vos tests échouent sur le code CORRECT" ; (3) l'exercice 5, où il faut
partir des cas qui échouent (180 mmHg, puis 150/70) plutôt que relire le code
au hasard. L'exercice 6 vérifie ce que pylint signalerait (noms, docstrings,
imports inutiles, == None, indentation, une instruction par ligne, deux
lignes vides entre fonctions). Le notebook Colab reste l'exercice complet
hors ligne : vrai package, pytest, pylint, couverture. -->

## 1. Le module `conversions`

Le laboratoire rend la glycémie en g/L, une publication internationale en
mmol/L ; la créatininémie en µmol/L, la formule de Cockcroft-Gault l'attend en
mg/dL. Écrivez :

- les constantes `FACTEUR_GLUCOSE = 5.551` (1 g/L de glucose = 5,551 mmol/L) et
  `FACTEUR_CREATININE = 88.4` (1 mg/dL de créatinine = 88,4 µmol/L) ;
- `glycemie_g_vers_mmol`, `glycemie_mmol_vers_g`, `creatinine_umol_vers_mgdl`
  et `creatinine_mgdl_vers_umol`, qui prennent une valeur et renvoient sa
  conversion ;
- chacune lève `ValueError` si la valeur est **négative** (zéro est accepté).
  Écrivez la vérification une seule fois, dans une petite fonction appelée par
  les quatre.

Exemple : `creatinine_umol_vers_mgdl(88.4)` renvoie `1.0`.

```mlarena:exercise id={{pym-s7-exercices}} key=conversions
```

## 2. Le module `scores` (2 points)

La fonction `creatinine_umol_vers_mgdl` est donnée en tête de la cellule.
Écrivez :

- `imc(poids_kg, taille_m)` : le poids divisé par le carré de la taille ;
  `ValueError` si le poids ou la taille est nul ou négatif ;
- `clairance_cockcroft_gault(age, poids_kg, creatinine_umol, femme)`, en mL/min :

$$\mathrm{Cl}_{cr} = \frac{(140 - \mathrm{age}) \times \mathrm{poids}}
{72 \times \mathrm{creat}_{mg/dL}} \quad (\times 0{,}85 \ \mathrm{chez\ la\ femme})$$

  La créatinine arrive en µmol/L : convertissez-la avec
  `creatinine_umol_vers_mgdl`. `ValueError` si elle est nulle ou négative ;
- `qsofa(frequence_respiratoire, pression_systolique, glasgow)` : un point par
  critère du quick SOFA (Sepsis-3) : fréquence respiratoire ≥ 22/min, pression
  systolique ≤ 100 mmHg, score de Glasgow < 15.

Exemple : un homme de 60 ans, 70 kg, créatinine 88,4 µmol/L (1 mg/dL) a une
clairance de 80 × 70 / 72 ≈ 77,8 mL/min.

```mlarena:exercise id={{pym-s7-exercices}} key=scores
```

## 3. Tester les conversions

Les quatre fonctions de conversion de l'exercice 1 sont fournies par la
vérification : ne les définissez pas, **testez-les**. Écrivez cinq fonctions :

- `test_glycemie_g_vers_mmol`, `test_glycemie_mmol_vers_g`,
  `test_creatinine_umol_vers_mgdl`, `test_creatinine_mgdl_vers_umol` : une valeur
  connue chacune, comparée avec `math.isclose` ; ajoutez un aller-retour
  (g/L → mmol/L → g/L redonne la valeur de départ) ;
- `test_valeur_negative_refusee` : **chaque** conversion lève `ValueError` sur
  `-1`. La fonction donnée `leve(ValueError, f, -1)` vaut `True` si `f(-1)` lève
  `ValueError`.

Vos tests doivent passer sur le code correct, puis échouer sur trois versions
boguées : un mauvais facteur de glucose, une conversion mmol/L → g/L qui
multiplie au lieu de diviser, une conversion qui accepte une valeur négative.

```mlarena:exercise id={{pym-s7-exercices}} key=tests-conversions
```

## 4. Tester les scores, valeurs seuils comprises (2 points)

`imc`, `clairance_cockcroft_gault` et `qsofa` (exercice 2) sont fournies.
Écrivez :

- `test_imc` (deux valeurs connues) et `test_imc_invalide` (`ValueError` pour
  une taille nulle, une taille négative, un poids nul) ;
- `test_clairance_cockcroft_gault`, pour un homme **et** une femme ;
- `test_qsofa` : une table de cas `(fr, pas, glasgow, attendu)` parcourue avec
  une boucle `for` (au moins 5 cas, dont les **valeurs seuils** FR = 22 et
  PAS = 100).

La vérification injecte cinq bugs : un IMC divisé par la taille au lieu de son
carré, un IMC qui accepte une taille nulle, une clairance sans le facteur 0,85,
un qSOFA écrit avec `> 22` au lieu de `>= 22`, puis avec `< 100` au lieu de
`<= 100`. Chacun doit faire échouer au moins un de vos tests.

```mlarena:exercise id={{pym-s7-exercices}} key=tests-scores
```

## 5. Trouvez les deux bugs

Un collègue a écrit `classer_tension(systolique, diastolique)`, qui classe une
mesure selon les recommandations ESC/ESH 2018 :

| Catégorie | Systolique (mmHg) | | Diastolique (mmHg) |
|---|---|---|---|
| optimale | < 120 | et | < 80 |
| normale | 120–129 | et/ou | 80–84 |
| normale haute | 130–139 | et/ou | 85–89 |
| HTA grade 1 | 140–159 | et/ou | 90–99 |
| HTA grade 2 | 160–179 | et/ou | 100–109 |
| HTA grade 3 | ≥ 180 | et/ou | ≥ 110 |

Une mesure est classée dans la plus haute des deux catégories. Son code contient
deux erreurs : lisez le retour de la vérification (la mesure en cause, le
résultat attendu et obtenu), trouvez-les et corrigez-les.

```mlarena:exercise id={{pym-s7-exercices}} key=tension
```

## 6. Remettre un fichier aux normes PEP 8

Le code de départ **fonctionne**, mais pylint lui donne une note proche de
0/10. Réécrivez-le :

- deux fonctions `calculer_imc(poids_kg, taille_m)` et `categorie_imc(imc)`
  (catégories de l'OMS : < 18,5 insuffisance pondérale, < 25 corpulence
  normale, < 30 surpoids, sinon obésité) ; gardez **exactement** les chaînes
  renvoyées par le code d'origine ;
- une docstring de module et une par fonction ;
- aucun import inutile, des noms en `snake_case` (et jamais `l`, `O` ou `I`,
  qui se confondent avec 1 et 0), 4 espaces d'indentation, une instruction par
  ligne (`else:` compris), deux lignes vides entre les fonctions, pas de
  `== None`, des lignes de 79 caractères au plus.

```mlarena:exercise id={{pym-s7-exercices}} key=imc-propre
```

## 7. Nommer une fonction

Selon la PEP 8, quel nom donner à une fonction qui calcule la clairance de la
créatinine ?

```mlarena:exercise id={{pym-s7-exercices}} key=nom-pep8
```

## 8. Lire un rapport pytest

Le fichier `test_lecture.py` contient :

```python
def test_addition():
    assert 2 + 2 == 4


def verifier_soustraction():
    assert 2 - 2 == 1


def test_flottants():
    assert 0.1 + 0.2 == 0.3
```

On lance `python -m pytest -q test_lecture.py`. Combien de tests pytest
collecte-t-il, combien réussissent, combien échouent ? Répondez par trois
nombres dans cet ordre, séparés par des espaces.

```mlarena:exercise id={{pym-s7-exercices}} key=rapport-pytest
```

## Pour aller plus loin, hors ligne

Le notebook de la séance construit le vrai package `medcalc` (dossiers,
`pyproject.toml`, `pip install -e .`), le teste avec pytest (`parametrize`,
`approx`, `raises`), le relit avec pylint jusqu'à 9/10 et mesure sa couverture
avec `pytest-cov`. Comptez environ 1 h 30.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/racousin/ai_for_medicine/blob/main/python-medecine/notebooks/pym-s7-exercices.ipynb)

Correction, à ouvrir après avoir cherché :
[pym-s7-exercices-correction.ipynb](https://colab.research.google.com/github/racousin/ai_for_medicine/blob/main/python-medecine/notebooks/pym-s7-exercices-correction.ipynb)

Hors de Colab : téléchargez le `.ipynb`, installez
`pip install jupyter pytest pylint pytest-cov`, puis ouvrez-le avec Jupyter. Le
notebook travaille dans un dossier `medcalc_projet` du répertoire temporaire du
système ; vous pouvez aussi reproduire le projet dans un vrai dossier et lancer
`pytest` et `pylint` depuis un terminal.
