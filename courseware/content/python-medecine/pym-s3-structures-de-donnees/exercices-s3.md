# Exercices — Dossiers patients

Vous allez manipuler des données cliniques avec les structures de la séance :
séries de glycémies et de tensions, dossier patient imbriqué, codes CIM-10,
interactions médicamenteuses, puis un fichier de constantes vitales de
réanimation que vous lirez et résumerez sans pandas. Chaque exercice se fait
dans la page : écrivez le code, puis cliquez sur **Vérifier** ; un message dit
ce qui ne va pas.

Chaque exercice vaut 1 point, sauf la lecture du fichier de constantes (2
points). Vous pouvez vérifier autant de fois que vous le souhaitez. La séance
est **validée à 70 %** des points. Les seuils cliniques cités sont des
exemples pédagogiques, pas des outils d'aide à la décision.

<!-- notes: 75 minutes. Les exercices 1 et 2 prennent ~20 min ; faire une mise
en commun sur l'alias de listes (exercice d'entraînement de la leçon
Mutabilité) : c'est le point de la séance qui reste. Points de blocage
attendus : exercice 3 (les doubles crochets dossier["traitements"]["ramipril"]),
exercice 6 (faire expliquer le décalage d'indice au tableau avec la liste
dessinée), exercice 7 (oubli de float() : la comparaison de chaînes donne un
résultat faux sans erreur). Les fichiers des exercices 7 et 8 sont écrits dans
un dossier privé à chaque vérification : pas de téléchargement. Le notebook
Colab garde les « Lire du code » et l'exercice 10 (évolution sur 48 h) pour
les rapides. -->

## 1. Statistiques d'une série de glycémies

Une patiente a mesuré sa glycémie à jeun pendant une semaine (en g/L). Écrivez
`statistiques(valeurs)`, qui renvoie le **tuple** `(moyenne, minimum, maximum)`
d'une liste non vide, **sans** utiliser `sum`, `min`, `max` ni aucune
bibliothèque : une seule boucle `for` suffit. Attention, la série peut ne
contenir que des valeurs négatives (des variations de poids, par exemple).
Exemple : `statistiques([5])` vaut `(5.0, 5, 5)`.

```mlarena:exercise id={{pym-s3-exercices}} key=statistiques
```

## 2. Tension artérielle : tuples et unpacking

Chaque mesure de tension est un tuple `(systolique, diastolique)` en mmHg. Une
mesure est dans la zone hypertensive si la systolique est ≥ 140 **ou** la
diastolique ≥ 90 (ESC/ESH 2018).

1. `est_hypertendue(mesure)` déballe le tuple (`pas, pad = mesure`) et renvoie
   un booléen : `est_hypertendue((135, 92))` vaut `True`.
2. `indices_hypertendus(mesures)` renvoie la liste des **positions** des
   mesures hypertensives, avec `enumerate` ; une même mesure peut apparaître
   deux fois.
3. `separer(mesures)` renvoie le tuple `(liste_des_pas, liste_des_pad)` :
   `separer([(142, 91), (118, 76)])` vaut `([142, 118], [91, 76])`.

```mlarena:exercise id={{pym-s3-exercices}} key=tensions-tuples
```

## 3. Un dossier patient

Le code de départ définit le dossier suivant :

```python
dossier = {
    "id": "P001",
    "age": 67,
    "poids_kg": 72.0,
    "antecedents": ["HTA", "diabète de type 2"],
    "traitements": {"metformine": 2000, "atorvastatine": 20},
}
```

1. Ajoutez le traitement `"ramipril"` à 5 mg/j (la dose est un nombre, comme
   les autres : `5`), l'antécédent `"maladie rénale chronique"` à la fin de la
   liste, et corrigez le poids : `70.5` kg.
2. Écrivez `dose(dossier, medicament)`, qui renvoie la dose quotidienne, ou
   `0` si le patient ne prend pas ce médicament.
3. Écrivez `resume(dossier)`, qui renvoie la chaîne
   `"P001 — 67 ans — 3 traitements — 3 antécédents"`, calculée à partir des
   valeurs de n'importe quel dossier. Les séparateurs sont des tirets longs
   « — » entourés d'espaces : copiez-les depuis cet énoncé.

```mlarena:exercise id={{pym-s3-exercices}} key=dossier-patient
```

## 4. Compter des codes diagnostiques CIM-10

Le code de départ donne la liste `codes` des diagnostics principaux d'un
service (I10 hypertension, E11 diabète de type 2, J18 pneumopathie, I50
insuffisance cardiaque, N18 maladie rénale chronique, I48 fibrillation
atriale) et le dictionnaire `CHAPITRES` `{lettre: libellé du chapitre}`.

1. `compter(codes)` renvoie un dictionnaire `{code: nombre}` construit avec
   une boucle (sans `Counter`) : `compter(["I10", "E11", "I10"])` vaut
   `{"I10": 2, "E11": 1}`.
2. `par_chapitre(codes)` renvoie `{libellé du chapitre: nombre}`, d'après la
   première lettre de chaque code et `CHAPITRES`.
3. `plus_frequent` est le code le plus fréquent de `codes` (le code seul),
   obtenu avec `collections.Counter` et sa méthode `most_common`.

```mlarena:exercise id={{pym-s3-exercices}} key=codes-cim
```

## 5. Ensembles : symptômes et interactions

Le code de départ donne deux ensembles de symptômes, `symptomes_grippe` et
`symptomes_covid`, une table `INTERACTIONS` `{médicament: ensemble des
médicaments avec lesquels il interagit}` (extrait illustratif, la référence
reste le thésaurus de l'ANSM) et une liste `passages` d'identifiants de
patients, avec répétitions.

1. Calculez `communs` (dans les deux ensembles), `propres_covid` (COVID-19
   mais pas grippe) et `tous` (l'un ou l'autre).
2. Écrivez `interactions(traitement, nouveau)`, qui renvoie l'ensemble des
   médicaments du `traitement` en cours qui interagissent avec `nouveau` ; un
   médicament absent de la table donne l'ensemble vide.
3. `nb_patients_distincts` est le nombre de patients différents de
   `passages`.

```mlarena:exercise id={{pym-s3-exercices}} key=ensembles-interactions
```

## 6. Trouvez l'erreur

Une collègue veut retirer d'une série les glycémies ≥ 1,26 g/L. Son code ne
lève aucune erreur, mais le résultat est faux :

```python
serie = [0.95, 1.40, 1.52, 1.10, 1.30]
for v in serie:
    if v >= 1.26:
        serie.remove(v)
print(serie)   # attendu : [0.95, 1.1]
```

Écrivez `retirer_hyper(valeurs, seuil=1.26)`, qui renvoie une **nouvelle**
liste sans les valeurs ≥ seuil, et **ne modifie pas** la liste reçue. Les deux
dernières lignes du code de départ l'appellent sur `serie` : ne les modifiez
pas, la vérification relit `serie` et `resultat`.

```mlarena:exercise id={{pym-s3-exercices}} key=retirer-hyper
```

## 7. Température maximale par patient (2 points)

Un fichier de constantes vitales a l'en-tête
`id_patient,heure,frequence_cardiaque,pression_systolique,spo2,temperature`,
une ligne par patient et par heure. Le code de départ écrit un petit exemple,
`constantes_vitales.csv`, avec la fonction fournie `ecrire_fichier` ; la
vérification s'en sert pour écrire d'autres fichiers : ne la supprimez pas.

1. `temperatures_max(chemin)` lit le fichier avec `csv.DictReader` et renvoie
   `{id_patient: température maximale}`, en `float`. Tout ce que lit `csv` est
   du texte.
2. `febriles(temp_max)` renvoie la liste **triée** des patients dont la
   température maximale atteint 38,0 °C ou plus.

Sur l'exemple, `temperatures_max("constantes_vitales.csv")` vaut
`{"R01": 37.4, "R02": 38.0, "R03": 38.8}`.

```mlarena:exercise id={{pym-s3-exercices}} key=temperatures-max
```

## 8. Écrire un résumé

Écrivez `ecrire_resume(temp_max, chemin)`, qui écrit avec `csv.writer` un
fichier CSV : l'en-tête `id_patient,temp_max,febrile`, puis une ligne par
patient, **dans l'ordre des identifiants**, où `febrile` vaut `oui` si la
température maximale est ≥ 38,0 °C et `non` sinon. Pour
`{"R03": 38.8, "R01": 37.4}`, le fichier contient :

```text
id_patient,temp_max,febrile
R01,37.4,non
R03,38.8,oui
```

```mlarena:exercise id={{pym-s3-exercices}} key=ecrire-resume
```

## Pour aller plus loin, hors ligne

Le notebook Colab de la séance reprend ces exercices sur le vrai fichier de
réanimation (12 patients, 48 heures), avec trois items « Lire du code » (alias
de listes, unpacking étoilé, parcours d'un dictionnaire) et un exercice 10
facultatif : séries par patient et évolution de la température sur 48 h.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/racousin/ai_for_medicine/blob/main/python-medecine/notebooks/pym-s3-exercices.ipynb)

Correction : [pym-s3-exercices-correction.ipynb](https://colab.research.google.com/github/racousin/ai_for_medicine/blob/main/python-medecine/notebooks/pym-s3-exercices-correction.ipynb) — à ouvrir après avoir cherché.

Hors de Colab : téléchargez le `.ipynb` (menu *File → Download* dans Colab, ou
depuis GitHub) et ouvrez-le dans Jupyter ou VS Code. Aucune installation n'est
nécessaire : le notebook n'utilise que la bibliothèque standard de Python ; le
fichier de données est téléchargé par le notebook lui-même.
