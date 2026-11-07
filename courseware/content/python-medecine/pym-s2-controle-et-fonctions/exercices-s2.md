# Exercices — Scores cliniques

Vous programmez des règles cliniques réelles avec des conditions, des boucles
et des fonctions. Chaque exercice se fait dans la page : écrivez le code, puis
cliquez sur **Vérifier** ; un message dit quel cas échoue et ce qui était
attendu.

Chaque exercice vaut 1 point, sauf les épisodes de fièvre (2 points). Vous
pouvez vérifier autant de fois que vous le souhaitez. La séance est
**validée à 70 %** des points.

Les seuils utilisés (OMS, ESC/ESH 2018, Sepsis-3, CHA₂DS₂-VASc) sont ceux des
recommandations publiées, mais ces fonctions sont des exemples pédagogiques,
pas des outils d'aide à la décision clinique.

<!-- notes: Les exercices 1 à 6 sont le cœur de la séance ; 7 et 8 se font en
fin de séance ou à la maison. Les deux « Lire du code » du notebook sont
devenus des exercices d'entraînement dans les leçons Conditions et Fonctions :
demander les prédictions à main levée. Points de blocage attendus : la règle
« catégorie la plus élevée » de l'exercice 2 (orienter vers deux fonctions de
rang puis max), des elif au lieu de if indépendants dans qSOFA (la
vérification le signale), et l'état « en fièvre » de l'exercice 6. Le
notebook Colab garde la surveillance heure par heure pour les plus rapides. -->

## 1. IMC et classes de l'OMS

L'IMC vaut poids (kg) / taille (m)². L'OMS classe l'adulte en : maigreur
(IMC < 18,5), normal (18,5 ≤ IMC < 25), surpoids (25 ≤ IMC < 30), obésité
(IMC ≥ 30).

1. Écrivez `calculer_imc(poids_kg, taille_m)`, qui renvoie l'IMC (sans
   arrondi).
2. Écrivez `classe_imc(imc)`, qui renvoie `"maigreur"`, `"normal"`,
   `"surpoids"` ou `"obésité"`. Attention aux bornes : `classe_imc(25)` vaut
   `"surpoids"`.

```mlarena:exercise id={{pym-s2-exercices}} key=classe-imc
```

## 2. Classer une pression artérielle (ESC/ESH 2018)

Les recommandations ESC/ESH 2018 classent une pression artérielle (mmHg) selon
la systolique (PAS) **et** la diastolique (PAD) :

| Rang | Catégorie | PAS | | PAD |
|---|---|---|---|---|
| 0 | optimale | < 120 | et | < 80 |
| 1 | normale | 120–129 | et/ou | 80–84 |
| 2 | normale haute | 130–139 | et/ou | 85–89 |
| 3 | HTA grade 1 | 140–159 | et/ou | 90–99 |
| 4 | HTA grade 2 | 160–179 | et/ou | 100–109 |
| 5 | HTA grade 3 | ≥ 180 | et/ou | ≥ 110 |

Quand PAS et PAD tombent dans deux catégories différentes, on retient la
**plus élevée** : 150/80 est une HTA grade 1. Écrivez `rang_pas(pas)` et
`rang_pad(pad)`, qui renvoient le rang (0 à 5), puis
`classer_tension(pas, pad)`, qui renvoie le nom de la catégorie (la liste
`CATEGORIES` des six noms, dans l'ordre des rangs, est fournie). Indice :
`max(a, b)` renvoie le plus grand de deux nombres.

```mlarena:exercise id={{pym-s2-exercices}} key=classer-tension
```

## 3. Le score qSOFA (Sepsis-3)

Le *quick SOFA* compte un point par critère présent chez un patient infecté :
fréquence respiratoire ≥ 22 /min ; pression systolique ≤ 100 mmHg ; score de
Glasgow < 15. Un score ≥ 2 identifie un patient à risque élevé.

1. `qsofa(fr, pas, glasgow)` renvoie le score (0 à 3) : `qsofa(24, 95, 15)`
   vaut `2`.
2. `qsofa_positif(fr, pas, glasgow)` renvoie `True` si le score est ≥ 2, **en
   appelant** `qsofa`.

```mlarena:exercise id={{pym-s2-exercices}} key=qsofa
```

## 4. Le score CHA₂DS₂-VASc

Dans la fibrillation atriale, le score CHA₂DS₂-VASc estime le risque d'AVC
(0 à 9) : insuffisance cardiaque 1, hypertension 1, âge ≥ 75 ans 2, diabète 1,
antécédent d'AVC / AIT / thrombo-embolie 2, maladie vasculaire 1, âge de 65 à
74 ans 1, sexe féminin 1.

Écrivez `cha2ds2_vasc(age, femme, insuffisance_cardiaque=False,
hypertension=False, diabete=False, avc_ait=False, maladie_vasculaire=False)`.
L'âge et le sexe sont obligatoires ; les antécédents sont des paramètres
**nommés** qui valent `False` par défaut. Exemple :
`cha2ds2_vasc(80, femme=True, diabete=True)` vaut `4`.

```mlarena:exercise id={{pym-s2-exercices}} key=cha2ds2-vasc
```

## 5. Posologie pédiatrique : valeurs par défaut

Le paracétamol se prescrit chez l'enfant à 15 mg/kg par prise, sans dépasser
1 000 mg par prise.

1. `dose_paracetamol(poids_kg, mg_par_kg=15, dose_max_mg=1000)` renvoie la dose
   d'une prise en mg, plafonnée à `dose_max_mg` : `dose_paracetamol(12)` vaut
   `180`, `dose_paracetamol(80)` vaut `1000`. Un poids nul ou négatif est une
   erreur de saisie : la fonction lève `ValueError`.
2. La suspension buvable est dosée à 2,4 %, soit 24 mg/mL. Écrivez, avec
   `lambda`, `volume_ml`, qui convertit une dose en mg en volume en mL :
   `volume_ml(180)` vaut `7.5`.

```mlarena:exercise id={{pym-s2-exercices}} key=dose-paracetamol
```

## 6. Compter les épisodes de fièvre (2 points)

Un patient a sa température mesurée toutes les 4 heures ; la fièvre commence
à 38,0 °C : une mesure est fébrile si elle est **supérieure ou égale** à
`seuil`.

1. `compter_mesures_fievre(temperatures, seuil=38.0)` renvoie le nombre de
   mesures fébriles.
2. `compter_episodes(temperatures, seuil=38.0)` renvoie le nombre
   d'**épisodes** : des mesures fébriles consécutives forment un seul épisode.
   Dans `[37.0, 38.2, 38.5, 37.4, 38.1]`, il y a 3 mesures fébriles mais
   2 épisodes.

Indice : gardez l'état de la mesure précédente dans une variable
(`en_fievre = False` avant la boucle) ; un épisode commence quand on passe de
« pas en fièvre » à « en fièvre ».

```mlarena:exercise id={{pym-s2-exercices}} key=episodes-fievre
```

## 7. Boucle while : élimination d'un médicament

Après une prise unique, la concentration plasmatique d'un médicament est
divisée par deux à chaque demi-vie ; il est considéré comme éliminé quand sa
concentration passe **sous** un seuil.

Écrivez `temps_elimination(c0_mg_l, demi_vie_h, seuil_mg_l)`, qui simule la
décroissance demi-vie par demi-vie avec une boucle `while` et renvoie **deux
valeurs** : le nombre d'heures écoulées et la concentration finale. Si la
concentration de départ est déjà sous le seuil, elle renvoie `(0, c0_mg_l)`.
Exemple : `temps_elimination(80, 6, 5)` renvoie `(30, 2.5)`
(80 → 40 → 20 → 10 → 5 → 2,5 ; 5 n'est pas sous 5).

```mlarena:exercise id={{pym-s2-exercices}} key=temps-elimination
```

## 8. Trouvez l'erreur

Chacune des trois fonctions ci-dessous s'exécute **sans message d'erreur**,
mais renvoie un résultat faux. Trouvez le bogue de chacune (un seul par
fonction) et corrigez-le.

```python
def moyenne(valeurs):
    somme = 0
    for i in range(1, len(valeurs)):
        somme += valeurs[i]
    return somme / len(valeurs)


def est_hypoglycemie(glycemie_g_l):      # vrai sous 0,70 g/L
    resultat = False
    if glycemie_g_l < 0.70:
        resultat == True
    return resultat


def surface_corporelle(poids_kg, taille_cm):     # Mosteller, en m²
    sc = (taille_cm * poids_kg / 3600) ** 0.5
```

```mlarena:exercise id={{pym-s2-exercices}} key=trouvez-erreur
```

## Pour aller plus loin, hors ligne

Le notebook Colab de la séance reprend ces exercices avec leurs cellules de
vérification, les deux exercices « Lire du code » et un exercice facultatif :
surveiller un patient heure par heure. Fichier → *Enregistrer une copie dans
Drive* avant de commencer.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/racousin/ai_for_medicine/blob/main/python-medecine/notebooks/pym-s2-exercices.ipynb)

La [correction](https://colab.research.google.com/github/racousin/ai_for_medicine/blob/main/python-medecine/notebooks/pym-s2-exercices-correction.ipynb)
est à ouvrir après avoir cherché.

Hors de Colab, téléchargez le `.ipynb` (Fichier → Télécharger) et ouvrez-le
dans Jupyter ou VS Code : aucune bibliothèque à installer.
