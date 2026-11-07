# Exercices — Modéliser un patient

Vous écrivez ici les classes d'un petit dossier médical : un patient avec un âge
calculé et un poids contrôlé, des mesures avec leur unité, une file d'attente des
urgences triée par priorité, une ordonnance, des examens organisés par héritage,
puis un module de calculs cliniques. Chaque exercice se fait dans la page :
écrivez le code, puis cliquez sur **Vérifier** ; un message dit ce qui ne va pas.

Chaque exercice vaut 1 point, sauf les exercices 3 et 6 (2 points). Vous pouvez
vérifier autant de fois que vous le souhaitez. La séance est **validée à 70 %**
des points. Les seuils et formules sont des exemples pédagogiques, pas des outils
de décision clinique.

<!-- notes: Les exercices 1 à 6 sont le cœur de la séance ; viser au moins le 7 en
séance, le 8 peut se finir à la maison. Points de blocage observés : oublier self
(exercice 2 exprès), contourner le setter dans __init__ en écrivant
self._poids_kg (exercice 3), afficher avec print dans __str__ au lieu de renvoyer
la chaîne (exercice 4), oublier super() dans l'exercice 7. Le vérificateur passe par les méthodes spéciales (str, repr, ==, <,
len, in) : un étudiant bloqué peut tester lui-même avec print(objet). Le notebook
Colab garde les deux items « Lire du code » (déjà dans les leçons) et les 299
dossiers d'insuffisance cardiaque pour les rapides. -->

## 1. La classe `Patient`

Écrivez une classe `Patient` dont le constructeur reçoit `nom` (str),
`date_naissance` (un objet `date` du module `datetime`), `poids_kg` et
`taille_m`, et les range dans des attributs du même nom. Ajoutez une méthode
`imc()` qui renvoie l'indice de masse corporelle, poids / taille² (kg/m²),
arrondi à 1 décimale. Exemple :
`Patient("Durand", date(1958, 3, 14), 72, 1.80).imc()` vaut `22.2`.

```mlarena:exercise id={{pym-s4-exercices}} key=classe-patient
```

## 2. Trouvez l'erreur

Une perfusion de `volume_ml` passée en `duree_h` heures a un débit de
volume / durée (mL/h). La classe ci-dessous s'exécute sans erreur, mais
`Perfusion(1000, 8).debit()` échoue. Trouvez les **deux** erreurs et
corrigez-les : `Perfusion(1000, 8).duree_h` doit valoir `8` et
`Perfusion(1000, 8).debit()` doit valoir `125.0`.

```python
class Perfusion:
    def __init__(self, volume_ml, duree_h):
        self.volume_ml = volume_ml
        duree_h = duree_h

    def debit(volume_ml, duree_h):
        return volume_ml / duree_h
```

```mlarena:exercise id={{pym-s4-exercices}} key=perfusion-self
```

## 3. Un âge calculé et un poids protégé (2 points)

Reprenez `Patient` (constructeur et `imc()` de l'exercice 1) et ajoutez :

1. une méthode `age_au(date_ref)` qui renvoie l'âge en années révolues à la
   date `date_ref` : l'anniversaire doit être passé pour compter l'année ;
2. une **propriété** `age`, en lecture seule, qui renvoie
   `age_au(date.today())` ;
3. une propriété `poids_kg` avec un **setter** qui lève `ValueError` si le poids
   est `<= 0`. Le poids est stocké dans l'attribut interne `_poids_kg`, et le
   constructeur passe lui aussi par le setter.

Exemple : un patient né le 20/05/1980 a 45 ans le 19/05/2026 et 46 ans le
20/05/2026. Indice : `(ref.month, ref.day) < (naissance.month, naissance.day)`
vaut `True` si l'anniversaire n'est pas encore passé, et `True` compte comme 1.

```mlarena:exercise id={{pym-s4-exercices}} key=age-et-poids
```

## 4. Une `Mesure` qui s'affiche et s'additionne

Un résultat de laboratoire n'a de sens qu'avec son unité. Écrivez une classe
`Mesure(valeur, unite)` avec :

- `__str__` → `"5.4 mmol/L"` (valeur, espace, unité) ;
- `__repr__` → `"Mesure(5.4, 'mmol/L')"` (`{self.unite!r}` met les guillemets) ;
- `__eq__` → vrai si même valeur **et** même unité ;
- `__add__` → une **nouvelle** `Mesure` de même unité, ou `ValueError` si les
  unités diffèrent (on n'additionne pas des g/L et des mmol/L) ;
- une méthode statique `glycemie_g_vers_mmol(g_par_l)` qui multiplie par 5,551
  et arrondit à 2 décimales : `Mesure.glycemie_g_vers_mmol(1.26)` vaut `6.99`.

```mlarena:exercise id={{pym-s4-exercices}} key=mesure-unite
```

## 5. Trier la file des urgences

Aux urgences, l'infirmier·ère d'accueil attribue un niveau de tri de 1 (le plus
urgent) à 5 (échelle FRENCH, SFMU 2018, ici sans la subdivision 3A/3B). On examine d'abord le niveau le plus
urgent, et à niveau égal le patient arrivé le premier. Écrivez
`PatientUrgence(nom, tri, arrivee)`, où `arrivee` est un `datetime` :

- le constructeur lève `ValueError` si `tri` n'est pas l'un des entiers 1, 2,
  3, 4 ou 5 (la chaîne `"2"` est refusée elle aussi) ;
- `__lt__(self, autre)` : vrai si `self` doit passer **avant** `autre` ;
- `__eq__` : vrai si même niveau et même heure d'arrivée ;
- `__repr__` → `"PatientUrgence('Durand', tri=2)"`.

Écrivez aussi la fonction `ordre_de_passage(patients)`, qui renvoie la liste des
noms dans l'ordre de passage (avec `sorted`). Indice : les tuples se comparent
élément par élément.

```mlarena:exercise id={{pym-s4-exercices}} key=file-urgences
```

## 6. Une ordonnance qui contient des médicaments (2 points)

1. `Medicament(nom, dose_mg, prises_par_jour)` avec :
   - une propriété `dose_journaliere_mg` (dose × prises) ;
   - une **méthode de classe** `depuis_ligne(ligne)`, constructeur alternatif
     qui lit une ligne `"paracetamol;1000;3"` (les nombres convertis avec `int`) ;
   - une **méthode statique** `dose_pediatrique(mg_par_kg, poids_kg)` qui
     renvoie la dose d'une prise en mg, `mg_par_kg × poids_kg` (paracétamol :
     15 mg/kg par prise, soit 180 mg pour un enfant de 12 kg).
2. `Ordonnance(nom_patient)`, qui contient une liste de `Medicament` (une liste
   propre à chaque ordonnance) :
   - `ajouter(medicament)` ;
   - `__len__` → le nombre de médicaments ;
   - `__contains__(nom)` → permet d'écrire `"paracetamol" in ordonnance` ;
   - `__str__` → `"Ordonnance de <nom>"`, puis une ligne par médicament :
     `"- paracetamol : 1000 mg x 3/j"`, séparées par `\n`.

```mlarena:exercise id={{pym-s4-exercices}} key=ordonnance
```

## 7. Héritage : les examens d'un dossier

Un examen biologique et un examen d'imagerie **sont des** examens.

- `Examen(id_patient, libelle)` avec `resume()` → `"P0002 — potassium"` (un
  tiret long « — » entouré d'espaces : copiez-le depuis cet énoncé).
- `ExamenBiologique(Examen)` ajoute `valeur`, `unite`, `borne_basse`,
  `borne_haute` ; son constructeur appelle celui de la mère avec `super()`.
  `est_normal()` → valeur dans `[borne_basse, borne_haute]`, bornes comprises.
  `resume()` est redéfinie et réutilise celle de la mère :
  `"P0002 — potassium : 4.1 mmol/L (normal)"` (ou `(anormal)`).
- `ExamenImagerie(Examen)` se construit avec
  `ExamenImagerie(id_patient, libelle, modalite, conclusion)` ; son constructeur
  appelle lui aussi celui de la mère avec `super()`. `resume()` →
  `"P0002 — radiographie thoracique [RX] : pas d'opacité"`.

```mlarena:exercise id={{pym-s4-exercices}} key=examens-heritage
```

## 8. Un module de calculs cliniques

Écrivez le contenu du module `calculs_medicaux.py` :

- `imc(poids_kg, taille_m)` → arrondi à 1 décimale ;
- `clairance_cockcroft_gault(age, poids_kg, creatinine_mg_dl, femme)` →
  (140 − âge) × poids / (72 × créatinine), multipliée par 0,85 chez la femme,
  arrondie à 1 décimale : `clairance_cockcroft_gault(60, 70, 1.0, False)` vaut
  `77.8` ;
- `duree_sejour_jours(entree, sortie)` : deux dates au format `"JJ/MM/AAAA"` →
  le nombre de jours entre les deux (`datetime.strptime(texte, "%d/%m/%Y")`, puis
  `.days` sur la différence) : `duree_sejour_jours("09/10/2026", "15/10/2026")`
  vaut `6` ;
- un bloc `if __name__ == "__main__":` qui affiche un exemple. Le vérificateur
  importe votre module : rien ne doit s'afficher à l'import.

```mlarena:exercise id={{pym-s4-exercices}} key=module-calculs
```

## Pour aller plus loin, hors ligne

Le notebook Colab de la séance reprend ces exercices avec ses cellules de
vérification, charge les examens du fichier `examens_biologiques.csv` dans des
objets, fait écrire le module avec `%%writefile` puis l'importer, et propose en
dernier exercice (facultatif) 299 dossiers réels d'insuffisance cardiaque
classés par fraction d'éjection. Il lit deux CSV sur GitHub : il faut une
connexion internet.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/racousin/ai_for_medicine/blob/main/python-medecine/notebooks/pym-s4-exercices.ipynb)

Correction (à ouvrir après avoir cherché) :
[pym-s4-exercices-correction.ipynb](https://colab.research.google.com/github/racousin/ai_for_medicine/blob/main/python-medecine/notebooks/pym-s4-exercices-correction.ipynb)

Hors de Colab : téléchargez le fichier `.ipynb` (menu *Fichier* de Colab ou lien
GitHub) et ouvrez-le dans Jupyter.
