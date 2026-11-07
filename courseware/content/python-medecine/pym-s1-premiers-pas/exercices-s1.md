# Exercices — Calculs cliniques

Vous programmez ici les calculs que l'on fait chaque jour à la main dans un
service : IMC, conversions d'unités de biologie, clairance de la créatinine,
surface corporelle et dose, lecture d'une tension saisie en texte, et un court
compte rendu mis en forme. Chaque exercice se fait dans la page : écrivez le
code, puis cliquez sur **Vérifier** ; un message dit ce qui ne va pas.

Chaque exercice vaut 1 point, sauf le dernier (2 points). Vous pouvez vérifier
autant de fois que vous le souhaitez. La séance est **validée à 70 %** des
points.

Sauf l'exercice 7, chaque exercice donne la ligne `def` d'une fonction ; vous
complétez la ligne `return` (les fonctions elles-mêmes sont l'objet de la
séance 2). Ce sont des
exemples pédagogiques, pas des outils d'aide à la décision clinique.

<!-- notes: Faire les exercices 1 et 2 ensemble au tableau si la salle est
débutante (20 min), puis laisser travailler. Points de blocage attendus :
ex. 3, le sens de la conversion ; ex. 4, l'astuce `1 - 0.15 * femme` (rappeler
que True vaut 1) ; ex. 6, enchaîner deux split ; ex. 7, la priorité des
opérateurs (le bogue silencieux) — c'est le message principal de la séance :
un résultat sans erreur n'est pas forcément juste. L'exercice 8 est la
synthèse (2 points). Le notebook Colab garde les exercices de lecture de code
et le DFG CKD-EPI pour les rapides. -->

## 1. Indice de masse corporelle

L'IMC est le poids (kg) divisé par le carré de la taille (m). Écrivez
`calculer_imc(poids_kg, taille_m)`, qui renvoie l'IMC **arrondi à une
décimale** (fonction `round`). Exemple : `calculer_imc(70, 1.75)` vaut `22.9`.

```mlarena:exercise id={{pym-s1-exercices}} key=imc
```

## 2. Booléens : corpulence et tension

L'OMS classe l'IMC de l'adulte en : maigreur (< 18,5), normal (18,5 à < 25),
surpoids (25 à < 30), obésité (≥ 30). L'hypertension artérielle (ESC/ESH 2018)
est définie par une systolique ≥ 140 mmHg **et/ou** une diastolique ≥ 90 mmHg.

Écrivez trois fonctions qui renvoient un booléen, sans `if` (une comparaison
suffit) : `est_en_surpoids(imc)`, `est_obese(imc)` et
`est_hypertendu(pas, pad)`. Exemples : `est_en_surpoids(30)` vaut `False`
(c'est déjà l'obésité), `est_hypertendu(130, 92)` vaut `True`.

```mlarena:exercise id={{pym-s1-exercices}} key=corpulence-tension
```

## 3. Conversions d'unités

Les laboratoires rendent les mêmes analyses dans des unités différentes :
1 g/L de glucose = 5,551 mmol/L ; 1 mg/dL de créatinine = 88,4 µmol/L.

Écrivez les quatre conversions, **sans arrondir** :
`glycemie_g_vers_mmol(glycemie_g_l)`, `glycemie_mmol_vers_g(glycemie_mmol_l)`,
`creatinine_umol_vers_mgdl(creatinine_umol_l)` et
`creatinine_mgdl_vers_umol(creatinine_mg_dl)`. Attention au sens : multiplier
ou diviser ? Exemple : `glycemie_g_vers_mmol(1.26)` vaut environ `6.99`.

```mlarena:exercise id={{pym-s1-exercices}} key=conversions
```

## 4. Clairance de la créatinine (Cockcroft-Gault)

La formule de Cockcroft et Gault estime la clairance de la créatinine en
mL/min, avec la créatininémie en mg/dL :
(140 − âge) × poids / (72 × créatinine), multiplié par 0,85 pour une femme.

Écrivez `clairance_cockcroft(age, poids_kg, creatinine_umol_l, femme)` : la
créatininémie est donnée en µmol/L (la conversion de l'exercice 3 est fournie),
`femme` est un booléen. Appelez `creatinine_umol_vers_mgdl(creatinine_umol_l)`
pour obtenir la créatininémie en mg/dL. Sans `if`, le facteur `1 - 0.15 * femme` vaut 0,85
pour une femme et 1 pour un homme. Arrondissez à une décimale. Exemple :
`clairance_cockcroft(60, 72, 88.4, False)` vaut `80.0`.

```mlarena:exercise id={{pym-s1-exercices}} key=cockcroft
```

## 5. Surface corporelle et dose de chimiothérapie

La surface corporelle (SC) de Mosteller, en m², est la racine carrée de
taille (cm) × poids (kg) / 3600. La racine carrée s'écrit `x ** 0.5`.

1. `surface_corporelle(taille_cm, poids_kg)` renvoie la SC arrondie à
   2 décimales : `surface_corporelle(165, 62)` vaut `1.69`.
2. `dose_mg(dose_mg_par_m2, taille_cm, poids_kg)` renvoie la dose en mg,
   arrondie à l'entier (`round(x)`), calculée à partir de la SC **arrondie**
   (appelez `surface_corporelle(taille_cm, poids_kg)`) :
   `dose_mg(75, 165, 62)` vaut `127` (75 × 1,69 = 126,75).

```mlarena:exercise id={{pym-s1-exercices}} key=surface-dose
```

## 6. Extraire des valeurs d'une saisie texte

Un export du dossier patient contient des valeurs saisies à la main.

1. `lire_systolique(texte)` et `lire_diastolique(texte)` reçoivent une chaîne
   de la forme `"TA: 142/91 mmHg"` et renvoient l'entier (`142`, `91`) ; le
   nombre de chiffres peut varier (`"TA: 98/61 mmHg"`).
2. `lire_decimal(texte)` reçoit un nombre écrit à la française, entouré ou non
   d'espaces (`" 1,26 "`), et renvoie le `float` `1.26`.
3. `normaliser_code_cim(texte)` renvoie le code en majuscules, sans espaces
   autour : `" i21.4"` donne `"I21.4"`.

```mlarena:exercise id={{pym-s1-exercices}} key=saisie-texte
```

## 7. Trouvez l'erreur

Ce code devait calculer la clairance d'un homme de 67 ans, 70 kg, avec une
créatininémie de 106 µmol/L, et l'IMC du même patient (1,72 m). Il contient
**quatre** erreurs : trois font planter le programme, la quatrième donne un
résultat faux sans message d'erreur.

```python
age = "67"
poids_kg = 70
taille_m = 1.72
creatinine_umol_l = "106"
clairance = (140 - age) * poids_kg / (72 * creatinine_umol_l / 88.4)
imc = poids_kg / taille_m * taille_m
message = "Clairance : " + clairance + " mL/min, IMC : " + imc
```

Corrigez-le en gardant les noms `clairance`, `imc` et `message`. Le message
attendu est exactement `Clairance : 59.2 mL/min, IMC : 23.7`.

```mlarena:exercise id={{pym-s1-exercices}} key=trouvez-erreur
```

## 8. Un compte rendu avec des f-strings (2 points)

Écrivez `compte_rendu(nom, age, poids_kg, taille_m, creatinine_umol_l, femme)`,
qui renvoie **une** chaîne de trois lignes séparées par `\n`. Les fonctions
`calculer_imc`, `surface_corporelle` (taille en cm) et `clairance_cockcroft`
sont fournies. Pour Mme Durand, 74 ans, 61 kg, 1,58 m, 97 µmol/L :

```text
Patiente : Mme Durand, 74 ans
IMC : 24.4 kg/m² | SC : 1.64 m²
Clairance (Cockcroft-Gault) : 43.3 mL/min
```

La première ligne dit « Patient » pour un homme ; sans `if`,
`"Patiente"[:7 + femme]` vaut `"Patient"` ou `"Patiente"`. L'IMC et la SC,
déjà arrondis par leurs fonctions, s'insèrent tels quels (`{imc}`, `{sc}`) ;
la clairance s'affiche avec une décimale (`:.1f`). Pour M. Leroy, 60 ans,
72 kg, 1,80 m, 88,4 µmol/L, la deuxième ligne est donc
`IMC : 22.2 kg/m² | SC : 1.9 m²` (et non `1.90`).

```mlarena:exercise id={{pym-s1-exercices}} key=compte-rendu
```

## Pour aller plus loin, hors ligne

Le notebook Colab de la séance reprend ces exercices avec ses cellules de
vérification, et ajoute deux exercices de lecture de code et le DFG estimé
par CKD-EPI 2021 (facultatif). Fichier → *Enregistrer une copie dans Drive*
avant de commencer.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/racousin/ai_for_medicine/blob/main/python-medecine/notebooks/pym-s1-exercices.ipynb)

La [correction](https://colab.research.google.com/github/racousin/ai_for_medicine/blob/main/python-medecine/notebooks/pym-s1-exercices-correction.ipynb)
est à ouvrir après avoir cherché.

Hors de Colab : ouvrez le `.ipynb` téléchargé avec `jupyter lab` ou VS Code
(bibliothèque standard seule, rien à installer).
