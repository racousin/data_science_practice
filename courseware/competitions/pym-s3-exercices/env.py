"""« Python pour la médecine », séance 3 — Structures de données : l'ensemble d'exercices (exercise_v1).

Source : le notebook de la séance (`courseware/tools/notebooks/pym_s3.py`).
Chaque paire « squelette / solution » du notebook devient un `Exercise` : le
squelette est `starter`, la solution `solution`, la cellule d'assertions
`check`, et des erreurs de débutant réalistes `wrong` (l'auto-test de
l'ExercisePod exige que chaque `solution` passe et que chaque `wrong` échoue).

Ordre : d'abord les exercices d'entraînement (points=0) dans l'ordre où les
leçons les intègrent, puis les exercices notés de la page « Exercices —
Dossiers patients » (`exercices-s3.md`).

Les vérifications tournent dans le grader : `student.function(...)` renvoie un
proxy dont les appels sont des RPC vers le code de l'étudiant. Les arguments
passent par valeur (copie) : pour vérifier qu'une fonction ne modifie pas la
liste reçue, le starter contient des lignes « données » qui l'appellent dans le
processus de l'étudiant, et la vérification relit les variables. Les fichiers :
pas de dossier de données, la vérification écrit ses fichiers d'entrée avec une
fonction `ecrire_fichier` fournie dans le starter, et relit les fichiers écrits
par l'étudiant avec `student.read_file`.
"""
from __future__ import annotations

import ast
import csv
import io
import math

from exercisekit import Exercise


def _nombre(valeur, appel):
    """Le résultat d'un appel doit être un nombre (pas None, pas une chaîne)."""
    assert valeur is not None, f"{appel} ne renvoie rien : manque-t-il `return` ?"
    assert isinstance(valeur, (int, float)) and not isinstance(valeur, bool), \
        f"{appel} doit renvoyer un nombre, obtenu {valeur!r}"
    return valeur


def _liste(valeur, appel):
    assert valeur is not None, f"{appel} ne renvoie rien : manque-t-il `return` ?"
    assert isinstance(valeur, list), f"{appel} doit renvoyer une liste, obtenu {valeur!r}"
    return valeur


def _sans_appels(code, noms, pourquoi):
    """Échoue si le code appelle l'une des fonctions `noms` (sum, min, ...)."""
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in noms:
            raise AssertionError(f"ligne {node.lineno} : {node.func.id}() est interdit ici ({pourquoi})")


def _sans_espaces(texte):
    return "".join(texte.split()).replace("'", '"')


# =========================================================================== #
# Entraînement (points=0), dans l'ordre des leçons
# =========================================================================== #

# --------------------------------------------------------------------------- #
# P1. Indices et tranches (leçon « Listes et tuples ») — kind text
# --------------------------------------------------------------------------- #

def check_tranche(answer: str):
    texte = _sans_espaces(answer)
    assert texte == "[1.05,1.31]0.92", (
        "glycemies[1:3] prend les indices 1 et 2 (la borne 3 est exclue) : "
        "[1.05, 1.31] ; glycemies[0] est la première mesure : 0.92. "
        "print affiche « [1.05, 1.31] 0.92 »"
    )


# --------------------------------------------------------------------------- #
# P2. Une compréhension qui filtre (leçon « Listes et tuples », notebook ex. 2)
# --------------------------------------------------------------------------- #

HYPER_STARTER = """\
def hyperglycemies(valeurs, seuil=1.26):
    # les valeurs >= seuil, dans l'ordre d'origine, en une ligne
    return ...
"""

HYPER_SOLUTION = """\
def hyperglycemies(valeurs, seuil=1.26):
    return [v for v in valeurs if v >= seuil]
"""

HYPER_WRONG = [
    # > au lieu de >= : 1,26 g/L est déjà au seuil
    "def hyperglycemies(valeurs, seuil=1.26):\n    return [v for v in valeurs if v > seuil]\n",
    # le seuil ignoré
    "def hyperglycemies(valeurs, seuil=1.26):\n    return [v for v in valeurs if v >= 1.26]\n",
]


def check_hyper(student):
    hyperglycemies = student.function("hyperglycemies")
    glycemies = [0.92, 1.05, 1.31, 0.88, 2.10, 1.12, 0.97]
    obtenu = _liste(hyperglycemies(glycemies), "hyperglycemies(glycemies)")
    assert obtenu == [1.31, 2.10], f"hyperglycemies({glycemies}) : attendu [1.31, 2.1], obtenu {obtenu!r}"
    obtenu = hyperglycemies([1.26, 1.0, 1.4])
    assert obtenu == [1.26, 1.4], \
        f"hyperglycemies([1.26, 1.0, 1.4]) : attendu [1.26, 1.4] (1,26 compte), obtenu {obtenu!r}"
    obtenu = hyperglycemies(glycemies, seuil=1.0)
    assert obtenu == [1.05, 1.31, 2.10, 1.12], \
        f"hyperglycemies(glycemies, seuil=1.0) : attendu [1.05, 1.31, 2.1, 1.12], obtenu {obtenu!r}"
    assert hyperglycemies([]) == [], "hyperglycemies([]) : une liste vide"


# --------------------------------------------------------------------------- #
# P3. get et sa valeur par défaut (leçon « Dictionnaires et ensembles »)
# --------------------------------------------------------------------------- #

DOSE_GET_STARTER = """\
def dose_quotidienne(traitements, medicament):
    # traitements : {médicament: dose en mg/j} ; 0 si le médicament est absent
    return ...
"""

DOSE_GET_SOLUTION = """\
def dose_quotidienne(traitements, medicament):
    return traitements.get(medicament, 0)
"""

DOSE_GET_WRONG = [
    # [] plante sur un médicament absent
    "def dose_quotidienne(traitements, medicament):\n    return traitements[medicament]\n",
    # get sans valeur par défaut : None
    "def dose_quotidienne(traitements, medicament):\n    return traitements.get(medicament)\n",
]


def check_dose_get(student):
    dose = student.function("dose_quotidienne")
    traitements = {"metformine": 2000, "atorvastatine": 20, "ramipril": 5}
    for medicament, attendu in [("metformine", 2000), ("ramipril", 5), ("insuline", 0)]:
        appel = f"dose_quotidienne(traitements, {medicament!r})"
        obtenu = dose(traitements, medicament)
        assert obtenu is not None, \
            f"{appel} renvoie None : manque-t-il `return`, ou la valeur par défaut de get ?"
        _nombre(obtenu, appel)
        assert obtenu == attendu, \
            f"dose_quotidienne(traitements, {medicament!r}) : attendu {attendu}, obtenu {obtenu!r}"
    obtenu = dose({}, "paracétamol")
    assert obtenu == 0, f"dose_quotidienne({{}}, 'paracétamol') : attendu 0, obtenu {obtenu!r}"


# --------------------------------------------------------------------------- #
# P4. Union et intersection (leçon « Dictionnaires et ensembles ») — kind text
# --------------------------------------------------------------------------- #

def check_ensembles_lire(answer: str):
    mots = answer.replace(",", " ").split()
    assert mots == ["4", "2"], (
        "l'union contient fièvre, toux, myalgies, anosmie (4 éléments, sans doublon) "
        "et l'intersection fièvre, toux (2) : print affiche « 4 2 »"
    )


# --------------------------------------------------------------------------- #
# P5. Deux noms, une liste (leçon « Mutabilité et références ») — kind text
# --------------------------------------------------------------------------- #

def check_alias(answer: str):
    texte = _sans_espaces(answer)
    assert texte == "[120,135,128]", (
        "b = a ne copie pas : b.append(128) modifie la liste que a désigne aussi ; "
        "c est une copie, c.append(150) ne touche pas a. print affiche [120, 135, 128]"
    )


# --------------------------------------------------------------------------- #
# P6. Ajouter sans modifier (leçon « Mutabilité et références »)
# --------------------------------------------------------------------------- #

AVEC_MESURE_STARTER = """\
def avec_mesure(serie, valeur):
    # une NOUVELLE liste : serie suivie de valeur ; serie ne doit pas changer
    ...


# Donné, ne pas modifier : la vérification relit ces deux variables
tensions = [120, 135]
nouvelle = avec_mesure(tensions, 128)
"""

AVEC_MESURE_SOLUTION = """\
def avec_mesure(serie, valeur):
    copie = serie.copy()
    copie.append(valeur)
    return copie


tensions = [120, 135]
nouvelle = avec_mesure(tensions, 128)
"""

AVEC_MESURE_WRONG = [
    # modifie la liste reçue
    "def avec_mesure(serie, valeur):\n    serie.append(valeur)\n    return serie\n\n\n"
    "tensions = [120, 135]\nnouvelle = avec_mesure(tensions, 128)\n",
    # un alias n'est pas une copie
    "def avec_mesure(serie, valeur):\n    copie = serie\n    copie.append(valeur)\n    return copie\n\n\n"
    "tensions = [120, 135]\nnouvelle = avec_mesure(tensions, 128)\n",
    # append renvoie None
    "def avec_mesure(serie, valeur):\n    return serie.copy().append(valeur)\n\n\n"
    "tensions = [120, 135]\nnouvelle = avec_mesure(tensions, 128)\n",
]


def check_avec_mesure(student):
    avec_mesure = student.function("avec_mesure")
    for args, attendu in [(([120, 135], 128), [120, 135, 128]), (([], 5), [5]),
                          (([142, 118, 165], 130), [142, 118, 165, 130])]:
        obtenu = _liste(avec_mesure(*args), f"avec_mesure{args}")
        assert obtenu == attendu, f"avec_mesure{args} : attendu {attendu}, obtenu {obtenu!r}"
    nouvelle = student.value("nouvelle")
    assert nouvelle == [120, 135, 128], \
        f"nouvelle = avec_mesure(tensions, 128) : attendu [120, 135, 128], obtenu {nouvelle!r}"
    tensions = student.value("tensions")
    assert tensions == [120, 135], (
        f"après avec_mesure(tensions, 128), tensions vaut {tensions!r} : la liste reçue "
        "a été modifiée ; travaillez sur une copie (serie.copy())"
    )


# --------------------------------------------------------------------------- #
# P7. Lire une ligne de CSV à la main (leçon « Lire et écrire des fichiers »)
# --------------------------------------------------------------------------- #

LIGNE_STARTER = """\
def temperature_ligne(ligne):
    # ligne : "id_patient,heure,frequence_cardiaque,pression_systolique,spo2,temperature"
    # renvoie la température (6e champ) en float
    return ...
"""

LIGNE_SOLUTION = """\
def temperature_ligne(ligne):
    champs = ligne.strip().split(",")
    return float(champs[5])
"""

LIGNE_WRONG = [
    # du texte, pas un nombre
    "def temperature_ligne(ligne):\n    return ligne.strip().split(\",\")[5]\n",
    # le mauvais champ : la SpO2
    "def temperature_ligne(ligne):\n    return float(ligne.strip().split(\",\")[4])\n",
]


def check_ligne(student):
    temperature_ligne = student.function("temperature_ligne")
    for ligne, attendu in [("R03,12,96,118,95,38.4\n", 38.4), ("R01,0,82,124,97,36.7", 36.7),
                           ("R11,47,110,95,91,39.0\n", 39.0)]:
        obtenu = temperature_ligne(ligne)
        assert isinstance(obtenu, float), \
            f"temperature_ligne({ligne!r}) doit renvoyer un float, obtenu {obtenu!r}"
        assert obtenu == attendu, f"temperature_ligne({ligne!r}) : attendu {attendu}, obtenu {obtenu!r}"


# --------------------------------------------------------------------------- #
# P8. Écrire un fichier texte (leçon « Lire et écrire des fichiers »)
# --------------------------------------------------------------------------- #

FEBRILES_TXT_STARTER = """\
def ecrire_febriles(patients, chemin):
    # écrit "Patients fébriles" puis une ligne "- <id>" par patient
    ...
"""

FEBRILES_TXT_SOLUTION = """\
def ecrire_febriles(patients, chemin):
    with open(chemin, "w", encoding="utf-8") as f:
        f.write("Patients fébriles\\n")
        for p in patients:
            f.write(f"- {p}\\n")
"""

FEBRILES_TXT_WRONG = [
    # les retours à la ligne oubliés
    FEBRILES_TXT_SOLUTION.replace('"Patients fébriles\\n"', '"Patients fébriles"')
                         .replace('f"- {p}\\n"', 'f"- {p}"'),
    # mode "a" : le fichier s'allonge à chaque appel
    FEBRILES_TXT_SOLUTION.replace('open(chemin, "w"', 'open(chemin, "a"'),
]


def check_febriles_txt(student):
    ecrire_febriles = student.function("ecrire_febriles")
    ecrire_febriles(["R01"], "essai.txt")
    for patients, attendu in [
        (["R03", "R07"], "Patients fébriles\n- R03\n- R07\n"),
        ([], "Patients fébriles\n"),
        (["R11"], "Patients fébriles\n- R11\n"),
    ]:
        ecrire_febriles(patients, "essai.txt")
        texte = student.read_file("essai.txt")
        assert texte == attendu, (
            f"après ecrire_febriles({patients!r}, 'essai.txt'), le fichier contient {texte!r}, "
            f"attendu {attendu!r} (mode \"w\" pour écraser, \\n en fin de ligne)"
        )


# =========================================================================== #
# Exercices notés (page « Exercices — Dossiers patients »)
# =========================================================================== #

# --------------------------------------------------------------------------- #
# 1. Statistiques d'une série, sans bibliothèque (notebook, exercice 1)
# --------------------------------------------------------------------------- #

STATS_STARTER = """\
def statistiques(valeurs):
    \"\"\"Renvoie le tuple (moyenne, minimum, maximum) d'une liste non vide,
    sans sum, min ni max : une seule boucle for.\"\"\"
    ...
"""

STATS_SOLUTION = """\
def statistiques(valeurs):
    total = 0
    mini = maxi = valeurs[0]
    for v in valeurs:
        total += v
        if v < mini:
            mini = v
        if v > maxi:
            maxi = v
    return total / len(valeurs), mini, maxi
"""

STATS_WRONG = [
    # minimum et maximum initialisés à 0 : faux pour une série négative
    STATS_SOLUTION.replace("mini = maxi = valeurs[0]", "mini = maxi = 0"),
    # les fonctions interdites
    "def statistiques(valeurs):\n    return sum(valeurs) / len(valeurs), min(valeurs), max(valeurs)\n",
    # le total renvoyé au lieu de la moyenne
    STATS_SOLUTION.replace("return total / len(valeurs), mini, maxi", "return total, mini, maxi"),
]


def check_stats(student):
    _sans_appels(student.code, {"sum", "min", "max", "mean"}, "calculez avec une boucle for")
    statistiques = student.function("statistiques")
    cas = [
        ([0.92, 1.05, 1.31, 0.88, 2.10, 1.12, 0.97], (1.192857, 0.88, 2.10)),
        ([5], (5.0, 5, 5)),
        ([-1.5, -0.4, -2.0], (-1.3, -2.0, -0.4)),
        ([36.8, 38.6, 37.2, 39.1], (37.925, 36.8, 39.1)),
    ]
    for valeurs, (moy, mini, maxi) in cas:
        appel = f"statistiques({valeurs})"
        res = statistiques(valeurs)
        assert res is not None, f"{appel} ne renvoie rien : manque-t-il `return` ?"
        assert isinstance(res, (tuple, list)) and len(res) == 3, \
            f"{appel} doit renvoyer un tuple de 3 valeurs, obtenu {res!r}"
        _nombre(res[0], f"{appel}, la moyenne")
        assert math.isclose(res[0], moy, abs_tol=1e-4), \
            f"{appel} : moyenne attendue ≈ {moy}, obtenu {res[0]!r}"
        assert (res[1], res[2]) == (mini, maxi), \
            f"{appel} : minimum et maximum attendus {mini} et {maxi}, obtenu {res[1]!r} et {res[2]!r}"


# --------------------------------------------------------------------------- #
# 2. Tensions : tuples, unpacking, enumerate (notebook, exercice 3)
# --------------------------------------------------------------------------- #

TENSIONS_STARTER = """\
def est_hypertendue(mesure):
    # mesure : un tuple (systolique, diastolique) ; True si PAS >= 140 ou PAD >= 90
    ...


def indices_hypertendus(mesures):
    # les positions des mesures hypertensives (enumerate)
    ...


def separer(mesures):
    # le tuple (liste_des_pas, liste_des_pad)
    ...
"""

TENSIONS_SOLUTION = """\
def est_hypertendue(mesure):
    pas, pad = mesure
    return pas >= 140 or pad >= 90


def indices_hypertendus(mesures):
    return [i for i, m in enumerate(mesures) if est_hypertendue(m)]


def separer(mesures):
    liste_pas, liste_pad = [], []
    for pas, pad in mesures:
        liste_pas.append(pas)
        liste_pad.append(pad)
    return liste_pas, liste_pad
"""

TENSIONS_WRONG = [
    # and au lieu de or : la diastolique seule ne suffit plus
    TENSIONS_SOLUTION.replace("pas >= 140 or pad >= 90", "pas >= 140 and pad >= 90"),
    # index() renvoie la première position : faux si une mesure se répète
    TENSIONS_SOLUTION.replace("[i for i, m in enumerate(mesures) if est_hypertendue(m)]",
                              "[mesures.index(m) for m in mesures if est_hypertendue(m)]"),
    # les deux listes inversées
    TENSIONS_SOLUTION.replace("return liste_pas, liste_pad", "return liste_pad, liste_pas"),
]


def check_tensions(student):
    est_hypertendue = student.function("est_hypertendue")
    indices = student.function("indices_hypertendus")
    separer = student.function("separer")
    for mesure, attendu in [((142, 91), True), ((128, 84), False), ((135, 92), True),
                            ((140, 70), True), ((139, 89), False)]:
        obtenu = est_hypertendue(mesure)
        assert obtenu is not None, "est_hypertendue ne renvoie rien : manque-t-il `return` ?"
        assert obtenu is attendu, f"est_hypertendue({mesure}) : attendu {attendu}, obtenu {obtenu!r}"
    mesures = [(142, 91), (118, 76), (165, 102), (128, 84), (135, 92)]
    obtenu = indices(mesures)
    assert obtenu == [0, 2, 4], f"indices_hypertendus({mesures}) : attendu [0, 2, 4], obtenu {obtenu!r}"
    repetees = [(150, 95), (120, 80), (150, 95)]
    obtenu = indices(repetees)
    assert obtenu == [0, 2], (
        f"indices_hypertendus({repetees}) : attendu [0, 2], obtenu {obtenu!r} "
        "(une mesure peut se répéter : utilisez enumerate)"
    )
    assert indices([]) == [], "indices_hypertendus([]) : une liste vide"
    res = separer(mesures)
    assert isinstance(res, (tuple, list)) and len(res) == 2, \
        f"separer(mesures) doit renvoyer un tuple de deux listes, obtenu {res!r}"
    assert list(res[0]) == [142, 118, 165, 128, 135] and list(res[1]) == [91, 76, 102, 84, 92], \
        f"separer({mesures}) : attendu ([142, 118, 165, 128, 135], [91, 76, 102, 84, 92]), obtenu {res!r}"
    res = separer([(110, 70)])
    assert isinstance(res, (tuple, list)) and len(res) == 2 and list(res[0]) == [110] \
        and list(res[1]) == [70], f"separer([(110, 70)]) : attendu ([110], [70]), obtenu {res!r}"


# --------------------------------------------------------------------------- #
# 3. Un dossier patient imbriqué (notebook, exercice 4)
# --------------------------------------------------------------------------- #

_DOSSIER = """\
dossier = {
    "id": "P001",
    "age": 67,
    "poids_kg": 72.0,
    "antecedents": ["HTA", "diabète de type 2"],
    "traitements": {"metformine": 2000, "atorvastatine": 20},
}
"""

DOSSIER_STARTER = _DOSSIER + """
# 1. ajoutez le traitement "ramipril" à 5 mg/j
# 2. ajoutez l'antécédent "maladie rénale chronique" à la fin de la liste
# 3. corrigez le poids : 70.5 kg
...


def dose(dossier, medicament):
    # la dose quotidienne, ou 0 si le patient ne prend pas ce médicament
    ...


def resume(dossier):
    # "P001 — 67 ans — 3 traitements — 3 antécédents"
    ...
"""

DOSSIER_SOLUTION = _DOSSIER + """
dossier["traitements"]["ramipril"] = 5
dossier["antecedents"].append("maladie rénale chronique")
dossier["poids_kg"] = 70.5


def dose(dossier, medicament):
    return dossier["traitements"].get(medicament, 0)


def resume(dossier):
    return (f"{dossier['id']} — {dossier['age']} ans — "
            f"{len(dossier['traitements'])} traitements — "
            f"{len(dossier['antecedents'])} antécédents")
"""

DOSSIER_WRONG = [
    # le traitement ajouté au premier niveau du dossier
    DOSSIER_SOLUTION.replace('dossier["traitements"]["ramipril"] = 5', 'dossier["ramipril"] = 5'),
    # l'antécédent remplace la liste
    DOSSIER_SOLUTION.replace('dossier["antecedents"].append("maladie rénale chronique")',
                             'dossier["antecedents"] = ["maladie rénale chronique"]'),
    # [] plante sur un médicament absent
    DOSSIER_SOLUTION.replace('dossier["traitements"].get(medicament, 0)',
                             'dossier["traitements"][medicament]'),
    # un résumé recopié au lieu d'être calculé
    DOSSIER_SOLUTION.replace(
        "return (f\"{dossier['id']} — {dossier['age']} ans — \"",
        "return \"P001 — 67 ans — 3 traitements — 3 antécédents\"\n    return (f\"{dossier['id']}\""),
]


def check_dossier(student):
    dossier = student.value("dossier")
    assert isinstance(dossier, dict), f"dossier doit rester un dictionnaire, obtenu {dossier!r}"
    traitements = dossier.get("traitements")
    attendu = {"metformine": 2000, "atorvastatine": 20, "ramipril": 5}
    assert traitements == attendu, (
        f"dossier['traitements'] : attendu {attendu}, obtenu {traitements!r} "
        "(le ramipril va dans le dictionnaire des traitements)"
    )
    attendu = ["HTA", "diabète de type 2", "maladie rénale chronique"]
    assert dossier.get("antecedents") == attendu, \
        f"dossier['antecedents'] : attendu {attendu}, obtenu {dossier.get('antecedents')!r}"
    assert dossier.get("poids_kg") == 70.5, \
        f"dossier['poids_kg'] : attendu 70.5, obtenu {dossier.get('poids_kg')!r}"

    dose = student.function("dose")
    for medicament, attendu in [("metformine", 2000), ("ramipril", 5), ("insuline", 0)]:
        obtenu = dose(dossier, medicament)
        assert obtenu == attendu, f"dose(dossier, {medicament!r}) : attendu {attendu}, obtenu {obtenu!r}"

    resume = student.function("resume")
    obtenu = resume(dossier)
    attendu = "P001 — 67 ans — 3 traitements — 3 antécédents"
    assert obtenu == attendu, f"resume(dossier) : attendu {attendu!r}, obtenu {obtenu!r}"
    autre = {"id": "P002", "age": 45, "poids_kg": 58.0, "antecedents": [],
             "traitements": {"lévothyroxine": 0.1, "fer": 80}}
    obtenu = resume(autre)
    attendu = "P002 — 45 ans — 2 traitements — 0 antécédents"
    assert obtenu == attendu, (
        f"resume d'un autre dossier (P002, 45 ans, 2 traitements, aucun antécédent) : "
        f"attendu {attendu!r}, obtenu {obtenu!r}"
    )


# --------------------------------------------------------------------------- #
# 4. Compter des codes CIM-10 (notebook, exercice 5)
# --------------------------------------------------------------------------- #

_CODES = """\
from collections import Counter

codes = ["I10", "E11", "I10", "J18", "I50", "I10", "E11", "N18",
         "I48", "J18", "I50", "I10", "E11", "I48", "I10"]
CHAPITRES = {
    "E": "Maladies endocriniennes, nutritionnelles et métaboliques",
    "I": "Maladies de l'appareil circulatoire",
    "J": "Maladies de l'appareil respiratoire",
    "N": "Maladies de l'appareil génito-urinaire",
}
"""

CODES_STARTER = "# Données : ne pas modifier\n" + _CODES + """

def compter(codes):
    # {code: nombre}, avec une boucle (sans Counter)
    ...


def par_chapitre(codes):
    # {libellé du chapitre: nombre}, d'après la première lettre et CHAPITRES
    ...


# le code le plus fréquent de la liste codes, avec Counter(...).most_common
plus_frequent = ...
"""

CODES_SOLUTION = _CODES + """

def compter(codes):
    compte = {}
    for c in codes:
        compte[c] = compte.get(c, 0) + 1
    return compte


def par_chapitre(codes):
    compte = {}
    for c in codes:
        libelle = CHAPITRES[c[0]]
        compte[libelle] = compte.get(libelle, 0) + 1
    return compte


plus_frequent = Counter(codes).most_common(1)[0][0]
"""

CODES_WRONG = [
    # le compte écrasé au lieu d'être incrémenté
    CODES_SOLUTION.replace("compte[c] = compte.get(c, 0) + 1", "compte[c] = 1"),
    # most_common(1)[0] est le tuple (code, nombre)
    CODES_SOLUTION.replace("most_common(1)[0][0]", "most_common(1)[0]"),
    # compté par lettre et non par libellé
    CODES_SOLUTION.replace("compte[libelle] = compte.get(libelle, 0) + 1",
                           "compte[c[0]] = compte.get(c[0], 0) + 1"),
]

CODES = ["I10", "E11", "I10", "J18", "I50", "I10", "E11", "N18",
         "I48", "J18", "I50", "I10", "E11", "I48", "I10"]
CIRCULATOIRE = "Maladies de l'appareil circulatoire"
RESPIRATOIRE = "Maladies de l'appareil respiratoire"
METABOLIQUE = "Maladies endocriniennes, nutritionnelles et métaboliques"


def check_codes(student):
    compter = student.function("compter")
    obtenu = compter(CODES)
    attendu = {"I10": 5, "E11": 3, "J18": 2, "I50": 2, "N18": 1, "I48": 2}
    assert obtenu == attendu, f"compter(codes) : attendu {attendu}, obtenu {obtenu!r}"
    assert compter([]) == {}, "compter([]) : un dictionnaire vide"
    obtenu = compter(["J18", "J18", "J18"])
    assert obtenu == {"J18": 3}, f"compter(['J18', 'J18', 'J18']) : attendu {{'J18': 3}}, obtenu {obtenu!r}"

    par_chapitre = student.function("par_chapitre")
    obtenu = par_chapitre(CODES)
    assert isinstance(obtenu, dict), f"par_chapitre doit renvoyer un dictionnaire, obtenu {obtenu!r}"
    assert obtenu.get(CIRCULATOIRE) == 9, \
        f"par_chapitre(codes)[{CIRCULATOIRE!r}] : attendu 9 (I10, I50, I48), obtenu {obtenu!r}"
    assert obtenu.get(METABOLIQUE) == 3 and obtenu.get(RESPIRATOIRE) == 2, \
        f"par_chapitre(codes) : les clés sont les libellés de CHAPITRES, obtenu {obtenu!r}"
    obtenu = par_chapitre(["E11", "J18"])
    attendu = {METABOLIQUE: 1, RESPIRATOIRE: 1}
    assert obtenu == attendu, f"par_chapitre(['E11', 'J18']) : attendu {attendu}, obtenu {obtenu!r}"

    plus_frequent = student.value("plus_frequent")
    assert plus_frequent == "I10", \
        f"plus_frequent : attendu 'I10' (le code seul, pas le tuple), obtenu {plus_frequent!r}"


# --------------------------------------------------------------------------- #
# 5. Ensembles : symptômes et interactions (notebook, exercice 6)
# --------------------------------------------------------------------------- #

_ENSEMBLES = """\
symptomes_grippe = {"fièvre", "toux", "myalgies", "céphalées", "asthénie"}
symptomes_covid = {"fièvre", "toux", "anosmie", "agueusie", "asthénie", "dyspnée"}

INTERACTIONS = {
    "aspirine": {"warfarine", "ibuprofène", "méthotrexate"},
    "clarithromycine": {"simvastatine", "colchicine"},
    "ibuprofène": {"aspirine", "warfarine", "méthotrexate", "lithium"},
}

passages = ["R03", "R07", "R03", "R11", "R01", "R07", "R03"]
"""

ENSEMBLES_STARTER = "# Données : ne pas modifier\n" + _ENSEMBLES + """
communs = ...          # dans les deux ensembles
propres_covid = ...    # COVID-19 mais pas grippe
tous = ...             # l'un ou l'autre


def interactions(traitement, nouveau):
    # les médicaments du traitement qui interagissent avec nouveau
    # (ensemble vide si nouveau n'est pas dans la table)
    ...


nb_patients_distincts = ...
"""

ENSEMBLES_SOLUTION = _ENSEMBLES + """
communs = symptomes_grippe & symptomes_covid
propres_covid = symptomes_covid - symptomes_grippe
tous = symptomes_grippe | symptomes_covid


def interactions(traitement, nouveau):
    return traitement & INTERACTIONS.get(nouveau, set())


nb_patients_distincts = len(set(passages))
"""

ENSEMBLES_WRONG = [
    # l'union au lieu de l'intersection
    ENSEMBLES_SOLUTION.replace("communs = symptomes_grippe & symptomes_covid",
                               "communs = symptomes_grippe | symptomes_covid"),
    # un médicament absent de la table fait planter
    ENSEMBLES_SOLUTION.replace("INTERACTIONS.get(nouveau, set())", "INTERACTIONS[nouveau]"),
    # les passages, pas les patients
    ENSEMBLES_SOLUTION.replace("len(set(passages))", "len(passages)"),
    # la différence dans le mauvais sens
    ENSEMBLES_SOLUTION.replace("symptomes_covid - symptomes_grippe",
                               "symptomes_grippe - symptomes_covid"),
]


def _ensemble(valeur, nom, attendu):
    assert isinstance(valeur, (set, frozenset)), \
        f"{nom} doit être un ensemble (set), obtenu {valeur!r}"
    assert valeur == attendu, f"{nom} : attendu {sorted(attendu)}, obtenu {sorted(valeur)}"


def check_ensembles(student):
    _ensemble(student.value("communs"), "communs", {"fièvre", "toux", "asthénie"})
    _ensemble(student.value("propres_covid"), "propres_covid", {"anosmie", "agueusie", "dyspnée"})
    _ensemble(student.value("tous"), "tous",
              {"fièvre", "toux", "myalgies", "céphalées", "asthénie", "anosmie", "agueusie", "dyspnée"})
    interactions = student.function("interactions")
    traitement = {"warfarine", "simvastatine", "oméprazole"}
    for nouveau, attendu in [("aspirine", {"warfarine"}), ("clarithromycine", {"simvastatine"}),
                             ("paracétamol", set())]:
        _ensemble(interactions(traitement, nouveau), f"interactions(traitement, {nouveau!r})", attendu)
    _ensemble(interactions({"lithium", "méthotrexate", "fer"}, "ibuprofène"),
              "interactions({'lithium', 'méthotrexate', 'fer'}, 'ibuprofène')",
              {"lithium", "méthotrexate"})
    nb = student.value("nb_patients_distincts")
    assert nb == 4, f"nb_patients_distincts : attendu 4 (R01, R03, R07, R11), obtenu {nb!r}"


# --------------------------------------------------------------------------- #
# 6. Trouvez l'erreur : retirer pendant qu'on parcourt (notebook, exercice 7)
# --------------------------------------------------------------------------- #

RETIRER_STARTER = """\
# Le code d'une collègue : aucune erreur, mais un résultat faux
#     serie = [0.95, 1.40, 1.52, 1.10, 1.30]
#     for v in serie:
#         if v >= 1.26:
#             serie.remove(v)
#     print(serie)   # attendu : [0.95, 1.1]

def retirer_hyper(valeurs, seuil=1.26):
    # une NOUVELLE liste sans les valeurs >= seuil ; valeurs ne change pas
    ...


# Donné, ne pas modifier : la vérification relit ces deux variables
serie = [0.95, 1.40, 1.52, 1.10, 1.30]
resultat = retirer_hyper(serie)
"""

_RETIRER_FIN = """

serie = [0.95, 1.40, 1.52, 1.10, 1.30]
resultat = retirer_hyper(serie)
"""

RETIRER_SOLUTION = """\
def retirer_hyper(valeurs, seuil=1.26):
    return [v for v in valeurs if v < seuil]
""" + _RETIRER_FIN

RETIRER_WRONG = [
    # le code de la collègue dans une fonction : saute des éléments
    "def retirer_hyper(valeurs, seuil=1.26):\n    for v in valeurs:\n        if v >= seuil:\n"
    "            valeurs.remove(v)\n    return valeurs\n" + _RETIRER_FIN,
    # juste, mais la liste reçue est modifiée
    "def retirer_hyper(valeurs, seuil=1.26):\n    for v in list(valeurs):\n        if v >= seuil:\n"
    "            valeurs.remove(v)\n    return valeurs\n" + _RETIRER_FIN,
    # <= : une valeur au seuil est gardée
    "def retirer_hyper(valeurs, seuil=1.26):\n    return [v for v in valeurs if v <= seuil]\n"
    + _RETIRER_FIN,
]


def check_retirer(student):
    retirer_hyper = student.function("retirer_hyper")
    for args, attendu in [
        (([0.95, 1.40, 1.52, 1.10, 1.30],), [0.95, 1.10]),
        (([1.5, 1.6, 1.7],), []),
        (([1.26, 1.25, 0.9],), [1.25, 0.9]),
        (([0.9, 1.1, 1.2], 1.0), [0.9]),
    ]:
        appel = f"retirer_hyper({', '.join(repr(a) for a in args)})"
        obtenu = _liste(retirer_hyper(*args), appel)
        assert obtenu == attendu, f"{appel} : attendu {attendu}, obtenu {obtenu!r}"
    resultat = student.value("resultat")
    assert resultat == [0.95, 1.10], \
        f"resultat = retirer_hyper(serie) : attendu [0.95, 1.1], obtenu {resultat!r}"
    serie = student.value("serie")
    assert serie == [0.95, 1.40, 1.52, 1.10, 1.30], (
        f"après retirer_hyper(serie), serie vaut {serie!r} : la liste reçue ne doit pas "
        "être modifiée ; construisez une nouvelle liste"
    )


# --------------------------------------------------------------------------- #
# 7. Lire un CSV : température maximale par patient (notebook, exercice 8) — 2 points
# --------------------------------------------------------------------------- #

_ENTETE = "id_patient,heure,frequence_cardiaque,pression_systolique,spo2,temperature\n"

_ECRIRE_FICHIER = '''\
# Donné, ne pas modifier : écrit un fichier texte (la vérification s'en sert
# pour créer ses propres fichiers de test)
def ecrire_fichier(chemin, texte):
    with open(chemin, "w", encoding="utf-8") as f:
        f.write(texte)


ecrire_fichier("constantes_vitales.csv", """\\
id_patient,heure,frequence_cardiaque,pression_systolique,spo2,temperature
R01,0,82,124,97,36.7
R01,1,85,121,97,37.4
R02,0,98,110,94,38.0
R02,1,101,105,93,37.6
R03,0,110,98,91,38.8
R03,1,104,102,92,38.1
""")
'''

TEMP_MAX_STARTER = _ECRIRE_FICHIER + """

import csv


def temperatures_max(chemin):
    # {id_patient: température maximale (float)}, avec csv.DictReader
    with open(chemin, encoding="utf-8", newline="") as f:
        ...


def febriles(temp_max):
    # la liste triée des patients dont la température maximale est >= 38.0
    ...
"""

TEMP_MAX_SOLUTION = _ECRIRE_FICHIER + """

import csv


def temperatures_max(chemin):
    maxima = {}
    with open(chemin, encoding="utf-8", newline="") as f:
        for ligne in csv.DictReader(f):
            patient = ligne["id_patient"]
            t = float(ligne["temperature"])
            if patient not in maxima or t > maxima[patient]:
                maxima[patient] = t
    return maxima


def febriles(temp_max):
    return sorted(p for p, t in temp_max.items() if t >= 38.0)
"""

TEMP_MAX_WRONG = [
    # la dernière valeur lue, pas la plus grande
    TEMP_MAX_SOLUTION.replace("if patient not in maxima or t > maxima[patient]:\n"
                              "                maxima[patient] = t",
                              "maxima[patient] = t"),
    # pas de conversion : des chaînes
    TEMP_MAX_SOLUTION.replace('t = float(ligne["temperature"])', 't = ligne["temperature"]'),
    # > au lieu de >= : 38,0 °C est déjà de la fièvre
    TEMP_MAX_SOLUTION.replace("if t >= 38.0)", "if t > 38.0)"),
    # la liste non triée
    TEMP_MAX_SOLUTION.replace("return sorted(p for p, t in temp_max.items() if t >= 38.0)",
                              "return [p for p, t in temp_max.items() if t >= 38.0]"),
]

FICHIERS_TEST = [
    ("test_exemple.csv",
     _ENTETE + "R01,0,82,124,97,36.7\nR01,1,85,121,97,37.4\nR02,0,98,110,94,38.0\n"
     "R02,1,101,105,93,37.6\nR03,0,110,98,91,38.8\nR03,1,104,102,92,38.1\n",
     {"R01": 37.4, "R02": 38.0, "R03": 38.8}),
    ("test_nuit.csv",
     _ENTETE + "R07,0,96,118,95,37.9\nR07,1,104,112,94,38.6\nR07,2,92,120,96,37.2\n"
     "R04,0,72,131,98,36.5\nR04,1,75,128,98,36.9\nR11,0,118,92,90,38.0\n",
     {"R07": 38.6, "R04": 36.9, "R11": 38.0}),
    ("test_vide.csv", _ENTETE, {}),
]


def check_temp_max(student):
    ecrire_fichier = student.function("ecrire_fichier")
    temperatures_max = student.function("temperatures_max")
    for chemin, texte, attendu in FICHIERS_TEST:
        ecrire_fichier(chemin, texte)
        obtenu = temperatures_max(chemin)
        assert isinstance(obtenu, dict), \
            f"temperatures_max({chemin!r}) doit renvoyer un dictionnaire, obtenu {obtenu!r}"
        for valeur in obtenu.values():
            assert isinstance(valeur, float), (
                f"temperatures_max({chemin!r}) : les températures doivent être des float, "
                f"obtenu {valeur!r} (csv lit du texte : convertissez avec float)"
            )
        assert obtenu == attendu, (
            f"temperatures_max sur un fichier de test ({len(attendu)} patients) : "
            f"attendu {attendu}, obtenu {obtenu!r}"
        )
    febriles = student.function("febriles")
    for temp_max, attendu in [
        ({"R01": 37.4, "R02": 38.0, "R03": 38.8}, ["R02", "R03"]),
        ({"R11": 39.2, "R04": 36.9, "R07": 38.6}, ["R07", "R11"]),
        ({"R09": 37.99}, []),
    ]:
        obtenu = _liste(febriles(temp_max), f"febriles({temp_max})")
        assert obtenu == attendu, (
            f"febriles({temp_max}) : attendu {attendu}, obtenu {obtenu!r} "
            "(triée, et 38,0 °C compte)"
        )


# --------------------------------------------------------------------------- #
# 8. Écrire un CSV de résumé (notebook, exercice 9)
# --------------------------------------------------------------------------- #

RESUME_STARTER = """\
import csv


def ecrire_resume(temp_max, chemin):
    # en-tête id_patient,temp_max,febrile puis une ligne par patient,
    # dans l'ordre des identifiants ; febrile vaut "oui" si >= 38.0, "non" sinon
    ...
"""

RESUME_SOLUTION = """\
import csv


def ecrire_resume(temp_max, chemin):
    with open(chemin, "w", encoding="utf-8", newline="") as f:
        ecrivain = csv.writer(f)
        ecrivain.writerow(["id_patient", "temp_max", "febrile"])
        for patient in sorted(temp_max):
            t = temp_max[patient]
            ecrivain.writerow([patient, t, "oui" if t >= 38.0 else "non"])
"""

RESUME_WRONG = [
    # l'ordre du dictionnaire, pas celui des identifiants
    RESUME_SOLUTION.replace("for patient in sorted(temp_max):", "for patient in temp_max:"),
    # pas d'en-tête
    RESUME_SOLUTION.replace('        ecrivain.writerow(["id_patient", "temp_max", "febrile"])\n', ""),
    # > au lieu de >=
    RESUME_SOLUTION.replace('"oui" if t >= 38.0', '"oui" if t > 38.0'),
]


def check_resume(student):
    ecrire_resume = student.function("ecrire_resume")
    for temp_max, attendu in [
        ({"R03": 38.8, "R01": 37.4, "R07": 38.6},
         [("R01", 37.4, "non"), ("R03", 38.8, "oui"), ("R07", 38.6, "oui")]),
        ({"R12": 38.0, "R05": 36.6}, [("R05", 36.6, "non"), ("R12", 38.0, "oui")]),
        ({}, []),
    ]:
        chemin = "resume_test.csv"
        ecrire_resume(temp_max, chemin)
        texte = student.read_file(chemin)
        lignes = list(csv.reader(io.StringIO(texte)))
        assert lignes, f"ecrire_resume({temp_max}, {chemin!r}) : le fichier est vide"
        assert lignes[0] == ["id_patient", "temp_max", "febrile"], \
            f"la première ligne doit être l'en-tête id_patient,temp_max,febrile, obtenu {lignes[0]!r}"
        corps = lignes[1:]
        assert len(corps) == len(attendu), \
            f"ecrire_resume({temp_max}) : attendu {len(attendu)} lignes de patients, obtenu {len(corps)}"
        for ligne, (patient, t, febrile) in zip(corps, attendu):
            assert len(ligne) == 3, f"chaque ligne a 3 colonnes, obtenu {ligne!r}"
            assert ligne[0] == patient, (
                f"ecrire_resume({temp_max}) : attendu {patient} à cette ligne, obtenu {ligne[0]!r} "
                "(dans l'ordre des identifiants : sorted)"
            )
            try:
                valeur = float(ligne[1])
            except ValueError:
                raise AssertionError(f"temp_max de {patient} : un nombre attendu, obtenu {ligne[1]!r}")
            assert valeur == t, f"temp_max de {patient} : attendu {t}, obtenu {ligne[1]!r}"
            assert ligne[2] == febrile, \
                f"febrile de {patient} ({t} °C) : attendu {febrile!r}, obtenu {ligne[2]!r}"


class Env:
    def __init__(self):
        pass

    def exercises(self):
        return [
            # ---------------------------------------------- entraînement
            Exercise(
                key="tranche-glycemies", kind="text",
                title="Lire du code : une tranche et un indice", points=0,
                check=check_tranche, solution="[1.05, 1.31] 0.92",
                wrong=["[1.05, 1.31, 0.88] 0.92", "[0.92, 1.05] 0.92", "[1.05, 1.31] 1.05"],
            ),
            Exercise(
                key="hyperglycemies", title="Une compréhension : les hyperglycémies", points=0,
                starter=HYPER_STARTER, examples=["hyperglycemies([0.92, 1.31, 2.10]) == [1.31, 2.1]"],
                check=check_hyper, solution=HYPER_SOLUTION, wrong=HYPER_WRONG,
            ),
            Exercise(
                key="dose-get", title="Un dictionnaire et get : la dose quotidienne", points=0,
                starter=DOSE_GET_STARTER,
                examples=['dose_quotidienne({"metformine": 2000}, "metformine") == 2000',
                          'dose_quotidienne({"metformine": 2000}, "insuline") == 0'],
                check=check_dose_get, solution=DOSE_GET_SOLUTION, wrong=DOSE_GET_WRONG,
            ),
            Exercise(
                key="union-symptomes", kind="text",
                title="Lire du code : union et intersection de symptômes", points=0,
                check=check_ensembles_lire, solution="4 2", wrong=["6 2", "4 4", "2 4"],
            ),
            Exercise(
                key="alias-liste", kind="text",
                title="Lire du code : deux noms, une liste", points=0,
                check=check_alias, solution="[120, 135, 128]",
                wrong=["[120, 135]", "[120, 135, 128, 150]", "[120, 135, 150]"],
            ),
            Exercise(
                key="avec-mesure", title="Ajouter une mesure sans modifier la série", points=0,
                starter=AVEC_MESURE_STARTER, examples=["avec_mesure([120, 135], 128) == [120, 135, 128]"],
                check=check_avec_mesure, solution=AVEC_MESURE_SOLUTION, wrong=AVEC_MESURE_WRONG,
            ),
            Exercise(
                key="temperature-ligne", title="Lire une ligne de CSV à la main", points=0,
                starter=LIGNE_STARTER, examples=['temperature_ligne("R03,12,96,118,95,38.4\\n") == 38.4'],
                check=check_ligne, solution=LIGNE_SOLUTION, wrong=LIGNE_WRONG,
            ),
            Exercise(
                key="ecrire-febriles", title="Écrire un fichier texte : les patients fébriles",
                points=0, starter=FEBRILES_TXT_STARTER,
                examples=['ecrire_febriles(["R03"], "f.txt")  # f.txt : "Patients fébriles\\n- R03\\n"'],
                check=check_febriles_txt, solution=FEBRILES_TXT_SOLUTION, wrong=FEBRILES_TXT_WRONG,
            ),
            # ---------------------------------------------- notés
            Exercise(
                key="statistiques", title="Statistiques d'une série de glycémies, sans bibliothèque",
                points=1, starter=STATS_STARTER,
                examples=["statistiques([0.92, 1.31, 0.88])  # (1.0367, 0.88, 1.31)"],
                check=check_stats, solution=STATS_SOLUTION, wrong=STATS_WRONG,
            ),
            Exercise(
                key="tensions-tuples", title="Tensions artérielles : tuples, unpacking, enumerate",
                points=1, starter=TENSIONS_STARTER,
                examples=["est_hypertendue((135, 92)) == True",
                          "indices_hypertendus([(142, 91), (118, 76)]) == [0]"],
                check=check_tensions, solution=TENSIONS_SOLUTION, wrong=TENSIONS_WRONG,
            ),
            Exercise(
                key="dossier-patient", title="Un dossier patient (dictionnaire imbriqué)", points=1,
                starter=DOSSIER_STARTER,
                examples=['dose(dossier, "insuline") == 0',
                          'resume(dossier) == "P001 — 67 ans — 3 traitements — 3 antécédents"'],
                check=check_dossier, solution=DOSSIER_SOLUTION, wrong=DOSSIER_WRONG,
            ),
            Exercise(
                key="codes-cim", title="Compter des codes diagnostiques CIM-10", points=1,
                starter=CODES_STARTER,
                examples=['compter(["I10", "E11", "I10"]) == {"I10": 2, "E11": 1}'],
                check=check_codes, solution=CODES_SOLUTION, wrong=CODES_WRONG,
            ),
            Exercise(
                key="ensembles-interactions", title="Ensembles : symptômes et interactions",
                points=1, starter=ENSEMBLES_STARTER,
                examples=['interactions({"warfarine", "oméprazole"}, "aspirine") == {"warfarine"}'],
                check=check_ensembles, solution=ENSEMBLES_SOLUTION, wrong=ENSEMBLES_WRONG,
            ),
            Exercise(
                key="retirer-hyper", title="Trouvez l'erreur : retirer pendant qu'on parcourt",
                points=1, starter=RETIRER_STARTER,
                examples=["retirer_hyper([0.95, 1.40, 1.52, 1.10, 1.30]) == [0.95, 1.1]"],
                check=check_retirer, solution=RETIRER_SOLUTION, wrong=RETIRER_WRONG,
            ),
            Exercise(
                key="temperatures-max", title="Lire un CSV : température maximale par patient",
                points=2, starter=TEMP_MAX_STARTER,
                examples=['temperatures_max("constantes_vitales.csv")'
                          ' == {"R01": 37.4, "R02": 38.0, "R03": 38.8}',
                          'febriles({"R01": 37.4, "R02": 38.0}) == ["R02"]'],
                check=check_temp_max, solution=TEMP_MAX_SOLUTION, wrong=TEMP_MAX_WRONG,
            ),
            Exercise(
                key="ecrire-resume", title="Écrire un CSV de résumé", points=1,
                starter=RESUME_STARTER,
                examples=['ecrire_resume({"R03": 38.8, "R01": 37.4}, "resume.csv")'],
                check=check_resume, solution=RESUME_SOLUTION, wrong=RESUME_WRONG,
            ),
        ]
