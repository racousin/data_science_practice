"""« Python pour la médecine », séance 1 — Premiers pas : l'ensemble d'exercices (exercise_v1).

Source : le notebook de la séance (`courseware/tools/notebooks/pym_s1.py`) et
l'ensemble de référence `tests-dummy/catalog/python_basics_exercises/env.py`
de la plateforme. Chaque paire « squelette / solution » du notebook devient un
`Exercise` : le squelette est `starter`, la solution `solution`, la cellule
d'assertions `check`, et des erreurs de débutant réalistes `wrong` (l'auto-test
de l'ExercisePod exige que chaque `solution` passe et que chaque `wrong` échoue).

Ordre : d'abord les exercices d'entraînement (points=0) dans l'ordre où les
leçons les intègrent, puis les exercices notés de la page « Exercices —
Calculs cliniques » (`exercices-s1.md`).

Les vérifications tournent dans le grader : `student.function(...)` renvoie un
proxy dont les appels sont des RPC vers le code de l'étudiant ; on ne compare
que des valeurs JSON décodées (int, float, str, bool, list, dict).
"""
from __future__ import annotations

import math

from exercisekit import Exercise


def _nombre(valeur, appel):
    """Le résultat d'un appel doit être un nombre (pas None, pas une chaîne)."""
    assert valeur is not None, f"{appel} ne renvoie rien : manque-t-il `return` ?"
    assert isinstance(valeur, (int, float)) and not isinstance(valeur, bool), \
        f"{appel} doit renvoyer un nombre, obtenu {valeur!r} ({type(valeur).__name__})"
    return valeur


def _proche(valeur, attendu, appel, tol=1e-6):
    _nombre(valeur, appel)
    assert math.isclose(valeur, attendu, rel_tol=tol, abs_tol=tol), \
        f"{appel} : attendu ≈ {attendu}, obtenu {valeur!r}"


# =========================================================================== #
# Entraînement (points=0), dans l'ordre des leçons
# =========================================================================== #

# --------------------------------------------------------------------------- #
# P1. Un premier programme (leçon « Pourquoi Python en santé »)
# --------------------------------------------------------------------------- #

BONJOUR_STARTER = """\
# À vous : affichez la phrase demandée avec print
"""

BONJOUR_SOLUTION = """\
print("Bonjour, service de cardiologie")
"""

BONJOUR_WRONG = [
    # une expression seule n'affiche rien dans un script
    '"Bonjour, service de cardiologie"\n',
    # une faute de frappe
    'print("Bonjour service de cardiologie")\n',
]


def check_bonjour(student):
    sortie = student.printed
    assert sortie.strip(), \
        "rien n'a été affiché : dans un script, il faut appeler print(...)"
    assert sortie.strip() == "Bonjour, service de cardiologie", \
        f"attendu « Bonjour, service de cardiologie », affiché « {sortie.strip()} »"


# --------------------------------------------------------------------------- #
# P2. Python 3 : 7 / 2 (leçon « Pourquoi Python en santé ») — kind choice
# --------------------------------------------------------------------------- #

DIVISION_CHOICES = ["3", "3.5", "4", "une erreur"]


def check_division_python3(answer: str):
    assert answer == "3.5", \
        "en Python 3, / est la division exacte : 7 / 2 vaut 3.5 (c'était 3 en Python 2)"


# --------------------------------------------------------------------------- #
# P3. Compléter une fonction : kilos et livres (leçon « Colab, Jupyter et scripts »)
# --------------------------------------------------------------------------- #

LIVRES_STARTER = """\
def kg_vers_livres(poids_kg):
    # 1 kg = 2.20462 livres
    return ...
"""

LIVRES_SOLUTION = """\
def kg_vers_livres(poids_kg):
    return poids_kg * 2.20462
"""

LIVRES_WRONG = [
    # le mauvais sens de conversion
    "def kg_vers_livres(poids_kg):\n    return poids_kg / 2.20462\n",
    # print au lieu de return
    "def kg_vers_livres(poids_kg):\n    print(poids_kg * 2.20462)\n",
]


def check_livres(student):
    kg_vers_livres = student.function("kg_vers_livres")
    _proche(kg_vers_livres(70), 154.3234, "kg_vers_livres(70)")
    _proche(kg_vers_livres(3.2), 7.054784, "kg_vers_livres(3.2) (un nouveau-né)")
    _proche(kg_vers_livres(0), 0.0, "kg_vers_livres(0)")


# --------------------------------------------------------------------------- #
# P4. L'état du notebook (leçon « Colab, Jupyter et scripts ») — kind text
# --------------------------------------------------------------------------- #

def check_etat_notebook(answer: str):
    texte = answer.strip().replace(" ", "")
    assert texte == "4000", (
        "chaque exécution de la seconde cellule double la valeur courante : "
        "500 → 1000 → 2000 → 4000"
    )


# --------------------------------------------------------------------------- #
# P5. Division entière et reste (leçon « Variables, nombres et booléens ») — text
# --------------------------------------------------------------------------- #

def check_division_entiere(answer: str):
    mots = answer.replace(",", " ").split()
    assert mots == ["2", "15"], (
        "135 // 60 est le quotient entier (2 heures) et 135 % 60 le reste "
        "(15 minutes) : print affiche « 2 15 »"
    )


# --------------------------------------------------------------------------- #
# P6. Un encadrement : la kaliémie normale (leçon « Variables, nombres et booléens »)
# --------------------------------------------------------------------------- #

KALIEMIE_STARTER = """\
def kaliemie_normale(potassium_mmol_l):
    # True si 3.5 <= potassium <= 5.0 (bornes comprises), False sinon
    return ...
"""

KALIEMIE_SOLUTION = """\
def kaliemie_normale(potassium_mmol_l):
    return 3.5 <= potassium_mmol_l <= 5.0
"""

KALIEMIE_WRONG = [
    # bornes exclues
    "def kaliemie_normale(potassium_mmol_l):\n    return 3.5 < potassium_mmol_l < 5.0\n",
    # or au lieu de and : toujours vrai
    "def kaliemie_normale(potassium_mmol_l):\n"
    "    return potassium_mmol_l >= 3.5 or potassium_mmol_l <= 5.0\n",
]


def check_kaliemie(student):
    kaliemie_normale = student.function("kaliemie_normale")
    for k, attendu in [(4.2, True), (3.5, True), (5.0, True), (3.1, False), (6.4, False)]:
        obtenu = kaliemie_normale(k)
        assert obtenu is not None, "kaliemie_normale ne renvoie rien : manque-t-il `return` ?"
        assert obtenu is attendu, \
            f"kaliemie_normale({k}) : attendu {attendu}, obtenu {obtenu!r}"


# --------------------------------------------------------------------------- #
# P7. Une tranche de chaîne (leçon « Chaînes de caractères ») — kind text
# --------------------------------------------------------------------------- #

def check_tranche(answer: str):
    mots = answer.replace("'", " ").replace('"', " ").split()
    assert mots == ["E11", "9"], (
        "code_cim[:3] prend les indices 0, 1 et 2 (« E11 », le 3 est exclu) et "
        "code_cim[-1] le dernier caractère (« 9 ») : print affiche « E11 9 »"
    )


# --------------------------------------------------------------------------- #
# P8. Une f-string (leçon « Chaînes de caractères »)
# --------------------------------------------------------------------------- #

ETIQUETTE_STARTER = """\
def etiquette(nom, imc):
    # "Mme Martin : IMC = 27.7" (l'IMC avec une décimale)
    return ...
"""

ETIQUETTE_SOLUTION = """\
def etiquette(nom, imc):
    return f"{nom} : IMC = {imc:.1f}"
"""

ETIQUETTE_WRONG = [
    # sans format : toutes les décimales
    'def etiquette(nom, imc):\n    return f"{nom} : IMC = {imc}"\n',
    # f oublié : les accolades restent telles quelles
    'def etiquette(nom, imc):\n    return "{nom} : IMC = {imc:.1f}"\n',
]


def check_etiquette(student):
    etiquette = student.function("etiquette")
    for args, attendu in [
        (("Mme Martin", 27.68166), "Mme Martin : IMC = 27.7"),
        (("M. Leroy", 33.66), "M. Leroy : IMC = 33.7"),
        (("Mme Petit", 20), "Mme Petit : IMC = 20.0"),
    ]:
        obtenu = etiquette(*args)
        assert obtenu == attendu, f"etiquette{args} : attendu {attendu!r}, obtenu {obtenu!r}"


# =========================================================================== #
# Exercices notés (page « Exercices — Calculs cliniques »)
# =========================================================================== #

# --------------------------------------------------------------------------- #
# 1. L'IMC arrondi (notebook, exercice 1)
# --------------------------------------------------------------------------- #

IMC_STARTER = """\
def calculer_imc(poids_kg, taille_m):
    return ...
"""

IMC_SOLUTION = """\
def calculer_imc(poids_kg, taille_m):
    return round(poids_kg / taille_m ** 2, 1)
"""

IMC_WRONG = [
    # pas d'arrondi
    "def calculer_imc(poids_kg, taille_m):\n    return poids_kg / taille_m ** 2\n",
    # priorité des opérateurs : poids / taille, puis × taille
    "def calculer_imc(poids_kg, taille_m):\n    return round(poids_kg / taille_m * taille_m, 1)\n",
    # print au lieu de return
    "def calculer_imc(poids_kg, taille_m):\n    print(round(poids_kg / taille_m ** 2, 1))\n",
]


def check_imc(student):
    calculer_imc = student.function("calculer_imc")
    for args, attendu in [((70, 1.75), 22.9), ((95, 1.68), 33.7),
                          ((3.4, 0.50), 13.6), ((80, 1.80), 24.7)]:
        obtenu = _nombre(calculer_imc(*args), f"calculer_imc{args}")
        assert obtenu == attendu, \
            f"calculer_imc{args} : attendu {attendu} (arrondi à une décimale), obtenu {obtenu!r}"


# --------------------------------------------------------------------------- #
# 2. Booléens : corpulence et tension (notebook, exercice 2)
# --------------------------------------------------------------------------- #

BOOLEENS_STARTER = """\
def est_en_surpoids(imc):
    # surpoids : 25 <= IMC < 30
    return ...


def est_obese(imc):
    # obésité : IMC >= 30
    return ...


def est_hypertendu(pas, pad):
    # HTA : systolique >= 140 et/ou diastolique >= 90
    return ...
"""

BOOLEENS_SOLUTION = """\
def est_en_surpoids(imc):
    return 25 <= imc < 30


def est_obese(imc):
    return imc >= 30


def est_hypertendu(pas, pad):
    return pas >= 140 or pad >= 90
"""

BOOLEENS_WRONG = [
    # and au lieu de or : il faudrait les deux pressions élevées
    BOOLEENS_SOLUTION.replace("pas >= 140 or pad >= 90", "pas >= 140 and pad >= 90"),
    # 25 exclu, 30 inclus : les bornes de l'OMS inversées
    BOOLEENS_SOLUTION.replace("25 <= imc < 30", "25 < imc <= 30"),
    # strictement supérieur à 30
    BOOLEENS_SOLUTION.replace("imc >= 30", "imc > 30"),
]


def _booleen(valeur, appel, attendu):
    assert valeur is not None, f"{appel} ne renvoie rien : manque-t-il `return` ?"
    assert valeur is attendu, f"{appel} : attendu {attendu}, obtenu {valeur!r}"


def check_booleens(student):
    est_en_surpoids = student.function("est_en_surpoids")
    est_obese = student.function("est_obese")
    est_hypertendu = student.function("est_hypertendu")
    for imc, attendu in [(27.3, True), (25, True), (24.9, False), (30, False)]:
        _booleen(est_en_surpoids(imc), f"est_en_surpoids({imc})", attendu)
    for imc, attendu in [(30, True), (41.2, True), (29.9, False)]:
        _booleen(est_obese(imc), f"est_obese({imc})", attendu)
    for (pas, pad), attendu in [((142, 85), True), ((130, 92), True),
                                ((139, 89), False), ((140, 90), True)]:
        _booleen(est_hypertendu(pas, pad), f"est_hypertendu({pas}, {pad})", attendu)


# --------------------------------------------------------------------------- #
# 3. Conversions d'unités de biologie (notebook, exercice 3)
# --------------------------------------------------------------------------- #

CONVERSIONS_STARTER = """\
# 1 g/L de glucose = 5.551 mmol/L ; 1 mg/dL de créatinine = 88.4 µmol/L
def glycemie_g_vers_mmol(glycemie_g_l):
    return ...


def glycemie_mmol_vers_g(glycemie_mmol_l):
    return ...


def creatinine_umol_vers_mgdl(creatinine_umol_l):
    return ...


def creatinine_mgdl_vers_umol(creatinine_mg_dl):
    return ...
"""

CONVERSIONS_SOLUTION = """\
def glycemie_g_vers_mmol(glycemie_g_l):
    return glycemie_g_l * 5.551


def glycemie_mmol_vers_g(glycemie_mmol_l):
    return glycemie_mmol_l / 5.551


def creatinine_umol_vers_mgdl(creatinine_umol_l):
    return creatinine_umol_l / 88.4


def creatinine_mgdl_vers_umol(creatinine_mg_dl):
    return creatinine_mg_dl * 88.4
"""

CONVERSIONS_WRONG = [
    # la créatinine dans le mauvais sens
    CONVERSIONS_SOLUTION.replace("creatinine_umol_l / 88.4", "creatinine_umol_l * 88.4")
                        .replace("creatinine_mg_dl * 88.4", "creatinine_mg_dl / 88.4"),
    # la glycémie dans le mauvais sens
    CONVERSIONS_SOLUTION.replace("glycemie_g_l * 5.551", "glycemie_g_l / 5.551"),
    # arrondi : on demandait la valeur exacte
    CONVERSIONS_SOLUTION.replace("return glycemie_mmol_l / 5.551",
                                 "return round(glycemie_mmol_l / 5.551, 1)"),
]


def check_conversions(student):
    g_vers_mmol = student.function("glycemie_g_vers_mmol")
    mmol_vers_g = student.function("glycemie_mmol_vers_g")
    umol_vers_mgdl = student.function("creatinine_umol_vers_mgdl")
    mgdl_vers_umol = student.function("creatinine_mgdl_vers_umol")
    _proche(g_vers_mmol(1.26), 6.99426, "glycemie_g_vers_mmol(1.26) (seuil du diabète)")
    _proche(g_vers_mmol(0.8), 4.4408, "glycemie_g_vers_mmol(0.8)")
    _proche(mmol_vers_g(5.551), 1.0, "glycemie_mmol_vers_g(5.551)")
    _proche(mmol_vers_g(11.1), 11.1 / 5.551, "glycemie_mmol_vers_g(11.1) (sans arrondi)")
    _proche(umol_vers_mgdl(176.8), 2.0, "creatinine_umol_vers_mgdl(176.8)")
    _proche(umol_vers_mgdl(70), 70 / 88.4, "creatinine_umol_vers_mgdl(70)")
    _proche(mgdl_vers_umol(1.2), 106.08, "creatinine_mgdl_vers_umol(1.2)")


# --------------------------------------------------------------------------- #
# 4. Clairance de Cockcroft-Gault (notebook, exercice 5)
# --------------------------------------------------------------------------- #

COCKCROFT_STARTER = """\
# Donnée (exercice 3) : ne pas modifier ; appelez-la dans clairance_cockcroft
def creatinine_umol_vers_mgdl(creatinine_umol_l):
    return creatinine_umol_l / 88.4


# À vous : (140 - âge) × poids / (72 × créatinine en mg/dL), × 0.85 pour
# une femme, arrondi à une décimale. Sans if : 1 - 0.15 * femme.
def clairance_cockcroft(age, poids_kg, creatinine_umol_l, femme):
    return ...
"""

COCKCROFT_SOLUTION = """\
def creatinine_umol_vers_mgdl(creatinine_umol_l):
    return creatinine_umol_l / 88.4


def clairance_cockcroft(age, poids_kg, creatinine_umol_l, femme):
    creatinine_mg_dl = creatinine_umol_vers_mgdl(creatinine_umol_l)
    facteur_sexe = 1 - 0.15 * femme
    return round((140 - age) * poids_kg / (72 * creatinine_mg_dl) * facteur_sexe, 1)
"""

COCKCROFT_WRONG = [
    # la créatinine laissée en µmol/L
    COCKCROFT_SOLUTION.replace("/ (72 * creatinine_mg_dl)", "/ (72 * creatinine_umol_l)"),
    # le facteur appliqué à l'envers : 0 pour un homme
    COCKCROFT_SOLUTION.replace("1 - 0.15 * femme", "0.85 * femme"),
    # priorité des opérateurs : / 72 * créatinine
    COCKCROFT_SOLUTION.replace("/ (72 * creatinine_mg_dl)", "/ 72 * creatinine_mg_dl"),
]


def check_cockcroft(student):
    clairance = student.function("clairance_cockcroft")
    cas = [
        ((60, 72, 88.4, False), 80.0, "homme, 60 ans, 72 kg, 1 mg/dL"),
        ((60, 72, 88.4, True), 68.0, "la même valeur pour une femme : 80 × 0,85"),
        ((82, 58, 115, True), 30.5, "femme, 82 ans, 58 kg, 115 µmol/L"),
        ((45, 90, 60, False), 175.0, "homme, 45 ans, 90 kg, 60 µmol/L"),
    ]
    for args, attendu, quoi in cas:
        obtenu = _nombre(clairance(*args), f"clairance_cockcroft{args}")
        assert obtenu == attendu, \
            f"clairance_cockcroft{args} ({quoi}) : attendu {attendu} mL/min, obtenu {obtenu!r}"


# --------------------------------------------------------------------------- #
# 5. Surface corporelle et dose (notebook, exercice 6)
# --------------------------------------------------------------------------- #

DOSE_STARTER = """\
# SC (m²) = racine carrée de taille (cm) × poids (kg) / 3600 ; x ** 0.5
def surface_corporelle(taille_cm, poids_kg):
    # arrondie à 2 décimales
    return ...


def dose_mg(dose_mg_par_m2, taille_cm, poids_kg):
    # arrondie à l'entier, calculée avec la SC arrondie :
    # appelez surface_corporelle(taille_cm, poids_kg)
    return ...
"""

DOSE_SOLUTION = """\
def surface_corporelle(taille_cm, poids_kg):
    return round((taille_cm * poids_kg / 3600) ** 0.5, 2)


def dose_mg(dose_mg_par_m2, taille_cm, poids_kg):
    return round(dose_mg_par_m2 * surface_corporelle(taille_cm, poids_kg))
"""

DOSE_WRONG = [
    # priorité des opérateurs : seule 3600 passe sous la racine
    DOSE_SOLUTION.replace("(taille_cm * poids_kg / 3600) ** 0.5",
                          "taille_cm * poids_kg / 3600 ** 0.5"),
    # la dose calculée avec la SC non arrondie
    DOSE_SOLUTION.replace("dose_mg_par_m2 * surface_corporelle(taille_cm, poids_kg)",
                          "dose_mg_par_m2 * (taille_cm * poids_kg / 3600) ** 0.5"),
    # la dose arrondie à une décimale : un float
    DOSE_SOLUTION.replace("surface_corporelle(taille_cm, poids_kg))",
                          "surface_corporelle(taille_cm, poids_kg), 1)"),
]


def check_dose(student):
    surface = student.function("surface_corporelle")
    dose = student.function("dose_mg")
    for args, attendu in [((180, 80), 2.0), ((165, 62), 1.69), ((150, 55), 1.51)]:
        obtenu = _nombre(surface(*args), f"surface_corporelle{args}")
        assert obtenu == attendu, \
            f"surface_corporelle{args} : attendu {attendu} m², obtenu {obtenu!r}"
    for args, attendu in [((75, 165, 62), 127), ((75, 150, 55), 113), ((1000, 180, 80), 2000)]:
        obtenu = _nombre(dose(*args), f"dose_mg{args}")
        assert isinstance(obtenu, int), \
            f"dose_mg{args} doit être un entier (round(x) sans décimale), obtenu {obtenu!r}"
        assert obtenu == attendu, (
            f"dose_mg{args} : attendu {attendu} mg, obtenu {obtenu!r} "
            "(la dose se calcule avec la surface arrondie à 2 décimales)"
        )


# --------------------------------------------------------------------------- #
# 6. Extraire des valeurs d'une saisie texte (notebook, exercice 8)
# --------------------------------------------------------------------------- #

SAISIE_STARTER = """\
def lire_systolique(texte):
    # "TA: 142/91 mmHg" -> 142 (un int)
    return ...


def lire_diastolique(texte):
    # "TA: 142/91 mmHg" -> 91 (un int)
    return ...


def lire_decimal(texte):
    # " 1,26 " -> 1.26 (un float)
    return ...


def normaliser_code_cim(texte):
    # " i21.4" -> "I21.4"
    return ...
"""

SAISIE_SOLUTION = """\
def lire_systolique(texte):
    return int(texte.split(" ")[1].split("/")[0])


def lire_diastolique(texte):
    return int(texte.split(" ")[1].split("/")[1])


def lire_decimal(texte):
    return float(texte.strip().replace(",", "."))


def normaliser_code_cim(texte):
    return texte.strip().upper()
"""

SAISIE_WRONG = [
    # du texte, pas un nombre
    SAISIE_SOLUTION.replace('return int(texte.split(" ")[1].split("/")[0])',
                            'return texte.split(" ")[1].split("/")[0]'),
    # des positions fixes : ne marche que pour trois chiffres
    SAISIE_SOLUTION.replace('return int(texte.split(" ")[1].split("/")[1])',
                            "return int(texte[8:10])"),
    # la virgule française oubliée : float("1,26") plante
    SAISIE_SOLUTION.replace('float(texte.strip().replace(",", "."))', "float(texte)"),
    # les espaces autour gardés
    SAISIE_SOLUTION.replace("return texte.strip().upper()", "return texte.upper()"),
]


def check_saisie(student):
    sys_ = student.function("lire_systolique")
    dia = student.function("lire_diastolique")
    decimal = student.function("lire_decimal")
    cim = student.function("normaliser_code_cim")
    for texte, (s, d) in [("TA: 142/91 mmHg", (142, 91)), ("TA: 98/61 mmHg", (98, 61)),
                          ("TA: 165/105 mmHg", (165, 105))]:
        obtenu = sys_(texte)
        assert isinstance(obtenu, int) and not isinstance(obtenu, bool), \
            f"lire_systolique({texte!r}) doit renvoyer un int, obtenu {obtenu!r}"
        assert obtenu == s, f"lire_systolique({texte!r}) : attendu {s}, obtenu {obtenu!r}"
        obtenu = dia(texte)
        assert isinstance(obtenu, int) and not isinstance(obtenu, bool), \
            f"lire_diastolique({texte!r}) doit renvoyer un int, obtenu {obtenu!r}"
        assert obtenu == d, f"lire_diastolique({texte!r}) : attendu {d}, obtenu {obtenu!r}"
    for texte, attendu in [(" 1,26 ", 1.26), ("7", 7.0), ("4,5", 4.5)]:
        obtenu = decimal(texte)
        assert isinstance(obtenu, float), \
            f"lire_decimal({texte!r}) doit renvoyer un float, obtenu {obtenu!r}"
        assert obtenu == attendu, f"lire_decimal({texte!r}) : attendu {attendu}, obtenu {obtenu!r}"
    for texte, attendu in [(" i21.4", "I21.4"), ("e11.9  ", "E11.9"), ("N18.3", "N18.3")]:
        obtenu = cim(texte)
        assert obtenu == attendu, \
            f"normaliser_code_cim({texte!r}) : attendu {attendu!r}, obtenu {obtenu!r}"


# --------------------------------------------------------------------------- #
# 7. Trouvez l'erreur (notebook, exercice 9) — un code à corriger
# --------------------------------------------------------------------------- #

ERREUR_STARTER = """\
# Corrigez ce code (gardez les noms clairance, imc et message)
age = "67"
poids_kg = 70
taille_m = 1.72
creatinine_umol_l = "106"
clairance = (140 - age) * poids_kg / (72 * creatinine_umol_l / 88.4)
imc = poids_kg / taille_m * taille_m
message = "Clairance : " + clairance + " mL/min, IMC : " + imc
print(message)
"""

ERREUR_SOLUTION = """\
age = 67
poids_kg = 70
taille_m = 1.72
creatinine_umol_l = 106
clairance = (140 - age) * poids_kg / (72 * creatinine_umol_l / 88.4)
imc = poids_kg / taille_m ** 2
message = f"Clairance : {clairance:.1f} mL/min, IMC : {imc:.1f}"
print(message)
"""

ERREUR_WRONG = [
    # le code de départ : plante
    ERREUR_STARTER,
    # les types corrigés, mais le bogue silencieux de l'IMC reste
    ERREUR_SOLUTION.replace("imc = poids_kg / taille_m ** 2", "imc = poids_kg / taille_m * taille_m"),
    # str() sans arrondi : toutes les décimales dans le message
    ERREUR_SOLUTION.replace(
        'message = f"Clairance : {clairance:.1f} mL/min, IMC : {imc:.1f}"',
        'message = "Clairance : " + str(clairance) + " mL/min, IMC : " + str(imc)'),
]


def check_erreur(student):
    age = student.value("age")
    assert isinstance(age, int) and not isinstance(age, bool), \
        f"age doit être un nombre entier, pas {age!r}"
    creatinine = student.value("creatinine_umol_l")
    assert isinstance(creatinine, (int, float)) and not isinstance(creatinine, bool), \
        f"creatinine_umol_l doit être un nombre, pas {creatinine!r}"
    clairance = _nombre(student.value("clairance"), "clairance")
    assert math.isclose(clairance, 59.19, abs_tol=0.05), \
        f"clairance attendue ≈ 59.2 mL/min, obtenu {clairance!r}"
    imc = _nombre(student.value("imc"), "imc")
    assert math.isclose(imc, 23.66, abs_tol=0.05), \
        f"IMC attendu ≈ 23.7, obtenu {imc!r} : priorité des opérateurs ?"
    message = student.value("message")
    attendu = "Clairance : 59.2 mL/min, IMC : 23.7"
    assert message == attendu, f"message : attendu {attendu!r}, obtenu {message!r}"


# --------------------------------------------------------------------------- #
# 8. Un compte rendu avec des f-strings (notebook, exercice 10) — 2 points
# --------------------------------------------------------------------------- #

_OUTILS = """\
def calculer_imc(poids_kg, taille_m):
    return round(poids_kg / taille_m ** 2, 1)


def surface_corporelle(taille_cm, poids_kg):
    return round((taille_cm * poids_kg / 3600) ** 0.5, 2)


def clairance_cockcroft(age, poids_kg, creatinine_umol_l, femme):
    creatinine_mg_dl = creatinine_umol_l / 88.4
    facteur_sexe = 1 - 0.15 * femme
    return round((140 - age) * poids_kg / (72 * creatinine_mg_dl) * facteur_sexe, 1)
"""

COMPTE_RENDU_STARTER = (
    "# Données (exercices précédents) : ne pas modifier\n"
    + _OUTILS
    + """

# À vous : trois lignes séparées par \\n, sans if
# ("Patiente"[:7 + femme] vaut "Patient" pour un homme) ;
# l'IMC et la SC s'insèrent tels quels ({imc}, {sc}), la clairance avec :.1f
def compte_rendu(nom, age, poids_kg, taille_m, creatinine_umol_l, femme):
    return ...
"""
)

COMPTE_RENDU_SOLUTION = _OUTILS + """

def compte_rendu(nom, age, poids_kg, taille_m, creatinine_umol_l, femme):
    imc = calculer_imc(poids_kg, taille_m)
    sc = surface_corporelle(taille_m * 100, poids_kg)
    clairance = clairance_cockcroft(age, poids_kg, creatinine_umol_l, femme)
    return (f"{'Patiente'[:7 + femme]} : {nom}, {age} ans\\n"
            f"IMC : {imc} kg/m² | SC : {sc} m²\\n"
            f"Clairance (Cockcroft-Gault) : {clairance:.1f} mL/min")
"""

COMPTE_RENDU_WRONG = [
    # « Patiente » pour tout le monde
    COMPTE_RENDU_SOLUTION.replace("{'Patiente'[:7 + femme]}", "Patiente"),
    # la taille passée en mètres à surface_corporelle
    COMPTE_RENDU_SOLUTION.replace("surface_corporelle(taille_m * 100, poids_kg)",
                                  "surface_corporelle(taille_m, poids_kg)"),
    # une seule ligne : les \\n oubliés
    COMPTE_RENDU_SOLUTION.replace("ans\\n", "ans ").replace("m²\\n", "m² "),
]


def check_compte_rendu(student):
    compte_rendu = student.function("compte_rendu")
    cas = [
        (("Mme Durand", 74, 61, 1.58, 97, True),
         "Patiente : Mme Durand, 74 ans\n"
         "IMC : 24.4 kg/m² | SC : 1.64 m²\n"
         "Clairance (Cockcroft-Gault) : 43.3 mL/min"),
        (("M. Leroy", 60, 72, 1.80, 88.4, False),
         "Patient : M. Leroy, 60 ans\n"
         "IMC : 22.2 kg/m² | SC : 1.9 m²\n"
         "Clairance (Cockcroft-Gault) : 80.0 mL/min"),
        (("Mme Petit", 30, 55, 1.65, 50, True),
         "Patiente : Mme Petit, 30 ans\n"
         "IMC : 20.2 kg/m² | SC : 1.59 m²\n"
         "Clairance (Cockcroft-Gault) : 126.3 mL/min"),
    ]
    for args, attendu in cas:
        obtenu = compte_rendu(*args)
        assert isinstance(obtenu, str), \
            f"compte_rendu doit renvoyer une chaîne, obtenu {obtenu!r}"
        lignes, lignes_attendues = obtenu.split("\n"), attendu.split("\n")
        assert len(lignes) == 3, \
            f"compte_rendu pour {args[0]} : attendu 3 lignes séparées par \\n, obtenu {obtenu!r}"
        for i, (ligne, ligne_attendue) in enumerate(zip(lignes, lignes_attendues), start=1):
            assert ligne == ligne_attendue, (
                f"compte_rendu pour {args[0]}, ligne {i} : attendu {ligne_attendue!r}, "
                f"obtenu {ligne!r}"
            )


class Env:
    def __init__(self):
        pass

    def exercises(self):
        return [
            # ---------------------------------------------- entraînement
            Exercise(
                key="premier-programme", title="Un premier programme : afficher une phrase",
                points=0, starter=BONJOUR_STARTER,
                examples=['affiche : Bonjour, service de cardiologie'],
                check=check_bonjour, solution=BONJOUR_SOLUTION, wrong=BONJOUR_WRONG,
            ),
            Exercise(
                key="division-python3", kind="choice",
                title="En Python 3, que vaut 7 / 2 ?", points=0,
                choices=DIVISION_CHOICES, check=check_division_python3,
                solution="3.5", wrong=["3", "4"],
            ),
            Exercise(
                key="kg-vers-livres", title="Compléter une fonction : des kilos aux livres",
                points=0, starter=LIVRES_STARTER, examples=["kg_vers_livres(70)  # ≈ 154.32"],
                check=check_livres, solution=LIVRES_SOLUTION, wrong=LIVRES_WRONG,
            ),
            Exercise(
                key="etat-notebook", kind="text",
                title="L'état du notebook : que vaut dose_mg ?", points=0,
                check=check_etat_notebook, solution="4000", wrong=["1000", "2000"],
            ),
            Exercise(
                key="division-entiere", kind="text",
                title="Lire du code : qu'affiche print(135 // 60, 135 % 60) ?", points=0,
                check=check_division_entiere, solution="2 15", wrong=["2.25", "2 15.0", "2.15"],
            ),
            Exercise(
                key="kaliemie-normale", title="Un encadrement : la kaliémie normale", points=0,
                starter=KALIEMIE_STARTER, examples=["kaliemie_normale(4.2) == True"],
                check=check_kaliemie, solution=KALIEMIE_SOLUTION, wrong=KALIEMIE_WRONG,
            ),
            Exercise(
                key="tranche-cim", kind="text",
                title="Lire du code : découper le code CIM-10 E11.9", points=0,
                check=check_tranche, solution="E11 9", wrong=["E11. 9", "E1 9", "E11 .9"],
            ),
            Exercise(
                key="etiquette-imc", title="Une f-string : l'étiquette d'IMC", points=0,
                starter=ETIQUETTE_STARTER,
                examples=['etiquette("Mme Martin", 27.68166) == "Mme Martin : IMC = 27.7"'],
                check=check_etiquette, solution=ETIQUETTE_SOLUTION, wrong=ETIQUETTE_WRONG,
            ),
            # ---------------------------------------------- notés
            Exercise(
                key="imc", title="L'indice de masse corporelle, arrondi", points=1,
                starter=IMC_STARTER, examples=["calculer_imc(70, 1.75) == 22.9"],
                check=check_imc, solution=IMC_SOLUTION, wrong=IMC_WRONG,
            ),
            Exercise(
                key="corpulence-tension", title="Booléens : corpulence et tension", points=1,
                starter=BOOLEENS_STARTER,
                examples=["est_en_surpoids(27.3) == True", "est_hypertendu(142, 85) == True"],
                check=check_booleens, solution=BOOLEENS_SOLUTION, wrong=BOOLEENS_WRONG,
            ),
            Exercise(
                key="conversions", title="Conversions d'unités : glycémie et créatininémie",
                points=1, starter=CONVERSIONS_STARTER,
                examples=["glycemie_g_vers_mmol(1.26)  # ≈ 6.99",
                          "creatinine_umol_vers_mgdl(176.8)  # ≈ 2.0"],
                check=check_conversions, solution=CONVERSIONS_SOLUTION, wrong=CONVERSIONS_WRONG,
            ),
            Exercise(
                key="cockcroft", title="Clairance de la créatinine (Cockcroft-Gault)", points=1,
                starter=COCKCROFT_STARTER,
                examples=["clairance_cockcroft(60, 72, 88.4, False) == 80.0",
                          "clairance_cockcroft(60, 72, 88.4, True) == 68.0"],
                check=check_cockcroft, solution=COCKCROFT_SOLUTION, wrong=COCKCROFT_WRONG,
            ),
            Exercise(
                key="surface-dose", title="Surface corporelle et dose de chimiothérapie",
                points=1, starter=DOSE_STARTER,
                examples=["surface_corporelle(180, 80) == 2.0", "dose_mg(75, 165, 62) == 127"],
                check=check_dose, solution=DOSE_SOLUTION, wrong=DOSE_WRONG,
            ),
            Exercise(
                key="saisie-texte", title="Extraire des valeurs d'une saisie texte", points=1,
                starter=SAISIE_STARTER,
                examples=['lire_systolique("TA: 142/91 mmHg") == 142',
                          'lire_decimal(" 1,26 ") == 1.26'],
                check=check_saisie, solution=SAISIE_SOLUTION, wrong=SAISIE_WRONG,
            ),
            Exercise(
                key="trouvez-erreur", title="Trouvez l'erreur : clairance et IMC", points=1,
                starter=ERREUR_STARTER,
                examples=['message == "Clairance : 59.2 mL/min, IMC : 23.7"'],
                check=check_erreur, solution=ERREUR_SOLUTION, wrong=ERREUR_WRONG,
            ),
            Exercise(
                key="compte-rendu", title="Un compte rendu en trois lignes", points=2,
                starter=COMPTE_RENDU_STARTER,
                examples=['compte_rendu("Mme Durand", 74, 61, 1.58, 97, True)'
                          '.startswith("Patiente : Mme Durand, 74 ans")'],
                check=check_compte_rendu, solution=COMPTE_RENDU_SOLUTION,
                wrong=COMPTE_RENDU_WRONG,
            ),
        ]
