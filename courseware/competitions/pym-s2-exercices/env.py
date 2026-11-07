"""« Python pour la médecine », séance 2 — Conditions, boucles et fonctions (exercise_v1).

Source : le notebook de la séance (`courseware/tools/notebooks/pym_s2.py`) et
l'ensemble de référence `tests-dummy/catalog/python_basics_exercises/env.py`
de la plateforme (qSOFA). Chaque paire « squelette / solution » du notebook
devient un `Exercise` : le squelette est `starter`, la solution `solution`, la
cellule d'assertions `check`, et des erreurs de débutant réalistes `wrong`.
Les deux exercices « Lire du code » du notebook deviennent des exercices
d'entraînement de kind `text` dans les leçons.

Ordre : d'abord les exercices d'entraînement (points=0) dans l'ordre où les
leçons les intègrent, puis les exercices notés de la page « Exercices —
Scores cliniques » (`exercices-s2.md`).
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


def _egal(valeur, attendu, appel):
    assert valeur is not None or attendu is None, \
        f"{appel} ne renvoie rien : manque-t-il `return` ?"
    assert valeur == attendu and type(valeur) is type(attendu) or (
        isinstance(attendu, float) and isinstance(valeur, (int, float))
        and not isinstance(valeur, bool) and math.isclose(valeur, attendu, abs_tol=1e-9)
    ), f"{appel} : attendu {attendu!r}, obtenu {valeur!r}"


def _sans_espaces(texte):
    return " ".join(texte.replace(",", " ").replace("'", " ").replace('"', " ").split())


# =========================================================================== #
# Entraînement (points=0), dans l'ordre des leçons
# =========================================================================== #

# --------------------------------------------------------------------------- #
# P1. if / elif / else : la température (leçon « Conditions »)
# --------------------------------------------------------------------------- #

TEMPERATURE_STARTER = """\
def statut_temperature(t):
    # "hypothermie" sous 36.0, "fièvre" à partir de 38.0, "normale" entre les deux ;
    # un return dans chaque branche
    ...
"""

TEMPERATURE_SOLUTION = """\
def statut_temperature(t):
    if t < 36.0:
        return "hypothermie"
    elif t < 38.0:
        return "normale"
    else:
        return "fièvre"
"""

TEMPERATURE_WRONG = [
    # 38,0 °C oublié : > au lieu de >=
    'def statut_temperature(t):\n    if t < 36.0:\n        return "hypothermie"\n'
    '    elif t <= 38.0:\n        return "normale"\n    else:\n        return "fièvre"\n',
    # l'ordre des tests : la première branche vraie gagne
    'def statut_temperature(t):\n    if t < 38.0:\n        return "normale"\n'
    '    elif t < 36.0:\n        return "hypothermie"\n    else:\n        return "fièvre"\n',
]


def check_temperature(student):
    statut = student.function("statut_temperature")
    for t, attendu in [(37.2, "normale"), (35.4, "hypothermie"), (36.0, "normale"),
                       (38.0, "fièvre"), (39.6, "fièvre")]:
        _egal(statut(t), attendu, f"statut_temperature({t})")


# --------------------------------------------------------------------------- #
# P2. Lire du code : booléens (leçon « Conditions ») — kind text
# --------------------------------------------------------------------------- #

def check_lire_conditions(answer: str):
    assert _sans_espaces(answer) == "True True 1", (
        "a : fr >= 22 est faux mais pas <= 100 est vrai, donc True ; "
        "b : 90 <= 95 < 100 est vrai et not (15 < 15) aussi, donc True ; "
        "c : False + True + False vaut 1. Sortie : « True True 1 »"
    )


# --------------------------------------------------------------------------- #
# P3. Accumuler dans une boucle (leçon « Boucles »)
# --------------------------------------------------------------------------- #

TACHY_STARTER = """\
def nb_tachycardies(frequences):
    # le nombre de mesures strictement supérieures à 100 bpm :
    # un compteur avant la boucle, return après
    ...
"""

TACHY_SOLUTION = """\
def nb_tachycardies(frequences):
    n = 0
    for fc in frequences:
        if fc > 100:
            n += 1
    return n
"""

TACHY_WRONG = [
    # le compteur remis à zéro à chaque tour
    "def nb_tachycardies(frequences):\n    for fc in frequences:\n        n = 0\n"
    "        if fc > 100:\n            n += 1\n    return n\n",
    # return dans la boucle : s'arrête au premier tour
    "def nb_tachycardies(frequences):\n    n = 0\n    for fc in frequences:\n"
    "        if fc > 100:\n            n += 1\n        return n\n",
]


def check_tachy(student):
    nb = student.function("nb_tachycardies")
    for frequences, attendu in [([72, 110, 98, 125, 101], 3), ([80, 85, 90], 0),
                                ([100, 130], 1), ([], 0)]:
        _egal(nb(frequences), attendu, f"nb_tachycardies({frequences})")


# --------------------------------------------------------------------------- #
# P4. Lire du code : while (leçon « Boucles ») — kind text
# --------------------------------------------------------------------------- #

def check_lire_while(answer: str):
    assert _sans_espaces(answer) == "3 25", (
        "dose passe de 100 à 75, 50 puis 25 (trois tours) ; 25 > 30 est faux, la "
        "boucle s'arrête : print affiche « 3 25 »"
    )


# --------------------------------------------------------------------------- #
# P5. return, pas print (leçon « Fonctions »)
# --------------------------------------------------------------------------- #

CELSIUS_STARTER = """\
def fahrenheit_vers_celsius(temperature_f):
    # (F - 32) × 5 / 9, arrondi à une décimale
    ...
"""

CELSIUS_SOLUTION = """\
def fahrenheit_vers_celsius(temperature_f):
    return round((temperature_f - 32) * 5 / 9, 1)
"""

CELSIUS_WRONG = [
    # print au lieu de return
    "def fahrenheit_vers_celsius(temperature_f):\n"
    "    print(round((temperature_f - 32) * 5 / 9, 1))\n",
    # priorité des opérateurs
    "def fahrenheit_vers_celsius(temperature_f):\n"
    "    return round(temperature_f - 32 * 5 / 9, 1)\n",
]


def check_celsius(student):
    f = student.function("fahrenheit_vers_celsius")
    for temperature_f, attendu in [(98.6, 37.0), (100.4, 38.0), (32, 0.0), (104, 40.0)]:
        _egal(_nombre(f(temperature_f), f"fahrenheit_vers_celsius({temperature_f})"),
              attendu, f"fahrenheit_vers_celsius({temperature_f})")


# --------------------------------------------------------------------------- #
# P6. Lire du code : portée (leçon « Fonctions ») — kind text
# --------------------------------------------------------------------------- #

def check_lire_portee(answer: str):
    mots = _sans_espaces(answer).split()
    assert len(mots) == 2 and mots[0] == "2" and mots[1] in ("38.0", "38"), (
        "compter parcourt les indices 1, 2, 3 (range(1, 4)) avec son seuil local "
        "37.5 : 37.6 et 38.0 comptent, donc 2 ; le seuil global reste 38.0. "
        "Sortie : « 2 38.0 »"
    )
    assert mots[1] == "38.0", "seuil est un float : print affiche 38.0, pas 38"


# --------------------------------------------------------------------------- #
# P7. Tracer une boucle (leçon « Lire et déboguer du code ») — kind text
# --------------------------------------------------------------------------- #

def check_trace(answer: str):
    assert _sans_espaces(answer) == "29", (
        "range(2, 5) donne 2, 3 et 4 (5 est exclu) : total vaut 4, puis 13, puis 29"
    )


# --------------------------------------------------------------------------- #
# P8. Échouer tôt : raise ValueError (leçon « Lire et déboguer du code »)
# --------------------------------------------------------------------------- #

DEBIT_STARTER = """\
def debit_perfusion(volume_ml, duree_h):
    # le débit en mL/h, arrondi à une décimale ;
    # une durée nulle ou négative lève ValueError
    ...
"""

DEBIT_SOLUTION = """\
def debit_perfusion(volume_ml, duree_h):
    if duree_h <= 0:
        raise ValueError(f"durée invalide : {duree_h} h")
    return round(volume_ml / duree_h, 1)
"""

DEBIT_WRONG = [
    # aucune vérification : la division par zéro lève ZeroDivisionError
    "def debit_perfusion(volume_ml, duree_h):\n    return round(volume_ml / duree_h, 1)\n",
    # renvoie 0 au lieu de signaler l'erreur
    "def debit_perfusion(volume_ml, duree_h):\n    if duree_h <= 0:\n        return 0\n"
    "    return round(volume_ml / duree_h, 1)\n",
]


def check_debit(student):
    debit = student.function("debit_perfusion")
    for args, attendu in [((1000, 8), 125.0), ((500, 3), 166.7), ((250, 0.5), 500.0)]:
        _egal(_nombre(debit(*args), f"debit_perfusion{args}"), attendu, f"debit_perfusion{args}")
    for duree in (0, -2):
        try:
            with student.raises(ValueError):
                debit(500, duree)
        except AssertionError:
            raise AssertionError(
                f"debit_perfusion(500, {duree}) doit lever ValueError (raise ValueError(...))"
            ) from None


# =========================================================================== #
# Exercices notés (page « Exercices — Scores cliniques »)
# =========================================================================== #

# --------------------------------------------------------------------------- #
# 1. IMC et classes de l'OMS (notebook, exercice 1)
# --------------------------------------------------------------------------- #

CLASSE_IMC_STARTER = """\
def calculer_imc(poids_kg, taille_m):
    ...


def classe_imc(imc):
    # "maigreur" (< 18.5), "normal" (< 25), "surpoids" (< 30), "obésité"
    ...
"""

CLASSE_IMC_SOLUTION = """\
def calculer_imc(poids_kg, taille_m):
    return poids_kg / taille_m ** 2


def classe_imc(imc):
    if imc < 18.5:
        return "maigreur"
    elif imc < 25:
        return "normal"
    elif imc < 30:
        return "surpoids"
    else:
        return "obésité"
"""

CLASSE_IMC_WRONG = [
    # bornes incluses du mauvais côté : 25 classé « normal »
    CLASSE_IMC_SOLUTION.replace("imc < 25", "imc <= 25").replace("imc < 30", "imc <= 30"),
    # des if indépendants au lieu d'elif : le dernier if vrai l'emporte
    """\
def calculer_imc(poids_kg, taille_m):
    return poids_kg / taille_m ** 2


def classe_imc(imc):
    classe = "obésité"
    if imc < 18.5:
        classe = "maigreur"
    if imc < 25:
        classe = "normal"
    if imc < 30:
        classe = "surpoids"
    return classe
""",
    # le carré oublié
    CLASSE_IMC_SOLUTION.replace("taille_m ** 2", "taille_m * 2"),
]


def check_classe_imc(student):
    calculer_imc = student.function("calculer_imc")
    classe_imc = student.function("classe_imc")
    imc = _nombre(calculer_imc(70, 1.75), "calculer_imc(70, 1.75)")
    assert math.isclose(imc, 22.857, abs_tol=1e-3), \
        f"calculer_imc(70, 1.75) : attendu ≈ 22.86, obtenu {imc!r}"
    for valeur, attendu in [(17.0, "maigreur"), (18.5, "normal"), (24.99, "normal"),
                            (25, "surpoids"), (29.9, "surpoids"), (30, "obésité")]:
        _egal(classe_imc(valeur), attendu, f"classe_imc({valeur})")
    imc = calculer_imc(95, 1.70)
    _egal(classe_imc(imc), "obésité", "classe_imc(calculer_imc(95, 1.70))")


# --------------------------------------------------------------------------- #
# 2. Classer une pression artérielle ESC/ESH 2018 (notebook, exercice 2)
# --------------------------------------------------------------------------- #

TENSION_STARTER = """\
CATEGORIES = ["optimale", "normale", "normale haute",
              "HTA grade 1", "HTA grade 2", "HTA grade 3"]
# CATEGORIES[0] vaut "optimale", CATEGORIES[5] vaut "HTA grade 3"


def rang_pas(pas):
    # seuils de la systolique : 120, 130, 140, 160, 180
    ...


def rang_pad(pad):
    # seuils de la diastolique : 80, 85, 90, 100, 110
    ...


def classer_tension(pas, pad):
    # la catégorie la plus élevée l'emporte : max(a, b)
    ...
"""

TENSION_SOLUTION = """\
CATEGORIES = ["optimale", "normale", "normale haute",
              "HTA grade 1", "HTA grade 2", "HTA grade 3"]


def rang_pas(pas):
    if pas < 120:
        return 0
    elif pas < 130:
        return 1
    elif pas < 140:
        return 2
    elif pas < 160:
        return 3
    elif pas < 180:
        return 4
    else:
        return 5


def rang_pad(pad):
    if pad < 80:
        return 0
    elif pad < 85:
        return 1
    elif pad < 90:
        return 2
    elif pad < 100:
        return 3
    elif pad < 110:
        return 4
    else:
        return 5


def classer_tension(pas, pad):
    rang = max(rang_pas(pas), rang_pad(pad))
    return CATEGORIES[rang]
"""

TENSION_WRONG = [
    # la systolique seule décide
    TENSION_SOLUTION.replace("max(rang_pas(pas), rang_pad(pad))", "rang_pas(pas)"),
    # min au lieu de max : la catégorie la plus basse
    TENSION_SOLUTION.replace("max(rang_pas(pas), rang_pad(pad))",
                             "min(rang_pas(pas), rang_pad(pad))"),
    # un seuil décalé : <= 140
    TENSION_SOLUTION.replace("elif pas < 140:", "elif pas <= 140:"),
]


def check_tension(student):
    rang_pas = student.function("rang_pas")
    rang_pad = student.function("rang_pad")
    classer = student.function("classer_tension")
    for pas, attendu in [(119, 0), (120, 1), (139, 2), (140, 3), (179, 4), (180, 5)]:
        _egal(rang_pas(pas), attendu, f"rang_pas({pas})")
    for pad, attendu in [(79, 0), (85, 2), (90, 3), (110, 5)]:
        _egal(rang_pad(pad), attendu, f"rang_pad({pad})")
    for (pas, pad), attendu in [
        ((115, 75), "optimale"), ((120, 80), "normale"), ((118, 86), "normale haute"),
        ((150, 80), "HTA grade 1"), ((140, 90), "HTA grade 1"),
        ((135, 105), "HTA grade 2"), ((185, 95), "HTA grade 3"),
    ]:
        obtenu = classer(pas, pad)
        assert obtenu == attendu, (
            f"classer_tension({pas}, {pad}) : attendu {attendu!r}, obtenu {obtenu!r} "
            "(la catégorie la plus élevée des deux l'emporte)"
        )


# --------------------------------------------------------------------------- #
# 3. Le score qSOFA (notebook, exercice 4 ; ensemble de référence)
# --------------------------------------------------------------------------- #

QSOFA_STARTER = """\
def qsofa(fr, pas, glasgow):
    # un point par critère : fr >= 22, pas <= 100, glasgow < 15
    ...


def qsofa_positif(fr, pas, glasgow):
    # True si le score est >= 2, en appelant qsofa
    ...
"""

QSOFA_SOLUTION = """\
def qsofa(fr, pas, glasgow):
    score = 0
    if fr >= 22:
        score += 1
    if pas <= 100:
        score += 1
    if glasgow < 15:
        score += 1
    return score


def qsofa_positif(fr, pas, glasgow):
    return qsofa(fr, pas, glasgow) >= 2
"""

QSOFA_WRONG = [
    # une chaîne elif : un seul critère compte
    QSOFA_SOLUTION.replace("    if pas <= 100:", "    elif pas <= 100:")
                  .replace("    if glasgow < 15:", "    elif glasgow < 15:"),
    # inégalités strictes : FR = 22 et PAS = 100 ne comptent plus
    QSOFA_SOLUTION.replace("fr >= 22", "fr > 22").replace("pas <= 100", "pas < 100"),
    # positif dès 1 critère
    QSOFA_SOLUTION.replace("qsofa(fr, pas, glasgow) >= 2", "qsofa(fr, pas, glasgow) >= 1"),
]


def check_qsofa(student):
    qsofa = student.function("qsofa")
    positif = student.function("qsofa_positif")
    for args, attendu, quoi in [
        ((16, 125, 15), 0, "aucun critère"),
        ((22, 101, 15), 1, "FR = 22 compte déjà"),
        ((18, 100, 15), 1, "PAS = 100 compte déjà"),
        ((24, 95, 15), 2, "des if indépendants, pas une chaîne elif"),
        ((16, 90, 12), 2, "des if indépendants, pas une chaîne elif"),
        ((30, 80, 9), 3, "les trois critères"),
    ]:
        obtenu = qsofa(*args)
        assert obtenu == attendu, f"qsofa{args} : attendu {attendu} ({quoi}), obtenu {obtenu!r}"
    for args, attendu in [((24, 95, 15), True), ((16, 125, 13), False), ((30, 80, 9), True)]:
        obtenu = positif(*args)
        assert obtenu is attendu, f"qsofa_positif{args} : attendu {attendu}, obtenu {obtenu!r}"


# --------------------------------------------------------------------------- #
# 4. Le score CHA2DS2-VASc (notebook, exercice 5)
# --------------------------------------------------------------------------- #

CHADS_STARTER = """\
def cha2ds2_vasc(age, femme, insuffisance_cardiaque=False,
                 hypertension=False, diabete=False, avc_ait=False,
                 maladie_vasculaire=False):
    ...
"""

CHADS_SOLUTION = """\
def cha2ds2_vasc(age, femme, insuffisance_cardiaque=False,
                 hypertension=False, diabete=False, avc_ait=False,
                 maladie_vasculaire=False):
    score = 0
    if age >= 75:
        score += 2
    elif age >= 65:
        score += 1
    if femme:
        score += 1
    if insuffisance_cardiaque:
        score += 1
    if hypertension:
        score += 1
    if diabete:
        score += 1
    if avc_ait:
        score += 2
    if maladie_vasculaire:
        score += 1
    return score
"""

CHADS_WRONG = [
    # l'âge compté deux fois (if au lieu de elif)
    CHADS_SOLUTION.replace("    elif age >= 65:", "    if age >= 65:"),
    # AVC / AIT à 1 point
    CHADS_SOLUTION.replace("    if avc_ait:\n        score += 2", "    if avc_ait:\n        score += 1"),
    # 65 ans exclu
    CHADS_SOLUTION.replace("elif age >= 65:", "elif age > 65:"),
]


def check_chads(student):
    score = student.function("cha2ds2_vasc")
    cas = [
        ((50, False), {}, 0), ((50, True), {}, 1),
        ((64, False), {}, 0), ((65, False), {}, 1),
        ((74, False), {}, 1), ((75, False), {}, 2),
        ((70, False), {"hypertension": True}, 2),
        ((80, True), {"diabete": True, "avc_ait": True}, 6),
        ((58, False), {"maladie_vasculaire": True, "insuffisance_cardiaque": True}, 2),
        ((80, True, True, True, True, True, True), {}, 9),
    ]
    for args, kwargs, attendu in cas:
        obtenu = score(*args, **kwargs)
        appel = ", ".join([repr(a) for a in args] + [f"{k}={v!r}" for k, v in kwargs.items()])
        assert obtenu == attendu, f"cha2ds2_vasc({appel}) : attendu {attendu}, obtenu {obtenu!r}"


# --------------------------------------------------------------------------- #
# 5. Posologie pédiatrique : défauts, raise, lambda (notebook, exercice 6)
# --------------------------------------------------------------------------- #

PARACETAMOL_STARTER = """\
def dose_paracetamol(poids_kg, mg_par_kg=15, dose_max_mg=1000):
    ...


volume_ml = lambda dose_mg: ...
"""

PARACETAMOL_SOLUTION = """\
def dose_paracetamol(poids_kg, mg_par_kg=15, dose_max_mg=1000):
    if poids_kg <= 0:
        raise ValueError(f"poids invalide : {poids_kg} kg")
    return min(poids_kg * mg_par_kg, dose_max_mg)


volume_ml = lambda dose_mg: dose_mg / 24
"""

PARACETAMOL_WRONG = [
    # pas de plafond
    PARACETAMOL_SOLUTION.replace("min(poids_kg * mg_par_kg, dose_max_mg)", "poids_kg * mg_par_kg"),
    # le plafond fixé à 1000 : dose_max_mg ignoré
    PARACETAMOL_SOLUTION.replace("min(poids_kg * mg_par_kg, dose_max_mg)",
                                 "min(poids_kg * mg_par_kg, 1000)"),
    # pas de ValueError pour un poids négatif
    PARACETAMOL_SOLUTION.replace(
        '    if poids_kg <= 0:\n        raise ValueError(f"poids invalide : {poids_kg} kg")\n', ""),
    # 2,4 % lu comme 2,4 mg/mL
    PARACETAMOL_SOLUTION.replace("dose_mg / 24", "dose_mg / 2.4"),
]


def check_paracetamol(student):
    dose = student.function("dose_paracetamol")
    for args, kwargs, attendu in [
        ((12,), {}, 180), ((80,), {}, 1000), ((20,), {"mg_par_kg": 10}, 200),
        ((40,), {"dose_max_mg": 500}, 500), ((3.5,), {}, 52.5),
    ]:
        appel = ", ".join([repr(a) for a in args] + [f"{k}={v!r}" for k, v in kwargs.items()])
        obtenu = _nombre(dose(*args, **kwargs), f"dose_paracetamol({appel})")
        assert math.isclose(obtenu, attendu), (
            f"dose_paracetamol({appel}) : attendu {attendu} mg, obtenu {obtenu!r}"
            + (" (la dose est plafonnée)" if attendu in (1000, 500) else "")
        )
    for poids in (-3, 0):
        try:
            with student.raises(ValueError):
                dose(poids)
        except AssertionError:
            raise AssertionError(
                f"dose_paracetamol({poids}) doit lever ValueError : un poids <= 0 "
                "est une erreur de saisie"
            ) from None
    volume_ml = student.function("volume_ml")
    for dose_mg, attendu in [(180, 7.5), (240, 10.0), (1000, 1000 / 24)]:
        obtenu = _nombre(volume_ml(dose_mg), f"volume_ml({dose_mg})")
        assert math.isclose(obtenu, attendu), \
            f"volume_ml({dose_mg}) : attendu ≈ {attendu:.2f} mL (24 mg/mL), obtenu {obtenu!r}"


# --------------------------------------------------------------------------- #
# 6. Compter les épisodes de fièvre (notebook, exercice 7) — 2 points
# --------------------------------------------------------------------------- #

FIEVRE_STARTER = """\
def compter_mesures_fievre(temperatures, seuil=38.0):
    ...


def compter_episodes(temperatures, seuil=38.0):
    # des mesures fébriles consécutives forment un seul épisode
    ...
"""

FIEVRE_SOLUTION = """\
def compter_mesures_fievre(temperatures, seuil=38.0):
    n = 0
    for t in temperatures:
        if t >= seuil:
            n += 1
    return n


def compter_episodes(temperatures, seuil=38.0):
    episodes = 0
    en_fievre = False
    for t in temperatures:
        if t >= seuil and not en_fievre:
            episodes += 1
        en_fievre = t >= seuil
    return episodes
"""

FIEVRE_WRONG = [
    # les épisodes comptés comme des mesures
    FIEVRE_SOLUTION.replace("        if t >= seuil and not en_fievre:",
                            "        if t >= seuil:"),
    # l'état jamais remis à False : un seul épisode au plus
    FIEVRE_SOLUTION.replace("        en_fievre = t >= seuil",
                            "        if t >= seuil:\n            en_fievre = True"),
    # > au lieu de >= : 38,0 °C est déjà de la fièvre
    FIEVRE_SOLUTION.replace("t >= seuil", "t > seuil"),
]


def check_fievre(student):
    mesures = student.function("compter_mesures_fievre")
    episodes = student.function("compter_episodes")
    releve = [37.0, 38.2, 38.5, 37.4, 37.9, 38.1, 36.8]
    _egal(mesures(releve), 3, f"compter_mesures_fievre({releve})")
    _egal(mesures([]), 0, "compter_mesures_fievre([])")
    _egal(mesures([38.0, 38.0]), 2, "compter_mesures_fievre([38.0, 38.0]) (38,0 °C est de la fièvre)")
    _egal(mesures(releve, seuil=37.5), 4, f"compter_mesures_fievre({releve}, seuil=37.5)")
    for temperatures, attendu in [(releve, 2), ([], 0), ([38.0, 38.0], 1),
                                  ([38.5, 37.0, 38.5], 2), ([39.0, 38.6, 37.2, 38.4, 38.9, 37.0, 38.1], 3)]:
        _egal(episodes(temperatures), attendu, f"compter_episodes({temperatures})")
    _egal(episodes(releve, seuil=37.5), 2, f"compter_episodes({releve}, seuil=37.5)")


# --------------------------------------------------------------------------- #
# 7. Boucle while : élimination d'un médicament (notebook, exercice 9)
# --------------------------------------------------------------------------- #

ELIMINATION_STARTER = """\
def temps_elimination(c0_mg_l, demi_vie_h, seuil_mg_l):
    # renvoie deux valeurs : les heures écoulées et la concentration finale
    ...
"""

ELIMINATION_SOLUTION = """\
def temps_elimination(c0_mg_l, demi_vie_h, seuil_mg_l):
    concentration = c0_mg_l
    heures = 0
    while concentration >= seuil_mg_l:
        concentration = concentration / 2
        heures += demi_vie_h
    return heures, concentration
"""

ELIMINATION_WRONG = [
    # > au lieu de >= : s'arrête quand la concentration vaut le seuil
    ELIMINATION_SOLUTION.replace("concentration >= seuil_mg_l", "concentration > seuil_mg_l"),
    # compte des demi-vies, pas des heures
    ELIMINATION_SOLUTION.replace("heures += demi_vie_h", "heures += 1"),
    # une seule valeur renvoyée
    ELIMINATION_SOLUTION.replace("return heures, concentration", "return heures"),
]


def check_elimination(student):
    temps = student.function("temps_elimination")
    for args, attendu in [((80, 6, 5), [30, 2.5]), ((10, 4, 20), [0, 10]),
                          ((100, 8, 1), [56, 0.78125]), ((50, 12, 50), [12, 25.0])]:
        obtenu = temps(*args)
        assert isinstance(obtenu, (list, tuple)) and len(obtenu) == 2, (
            f"temps_elimination{args} doit renvoyer deux valeurs (return heures, "
            f"concentration), obtenu {obtenu!r}"
        )
        assert obtenu[0] == attendu[0] and math.isclose(obtenu[1], attendu[1]), (
            f"temps_elimination{args} : attendu {tuple(attendu)}, obtenu {tuple(obtenu)} "
            "(on continue tant que la concentration n'est pas sous le seuil)"
        )


# --------------------------------------------------------------------------- #
# 8. Trouvez l'erreur : trois bogues silencieux (notebook, exercice 10)
# --------------------------------------------------------------------------- #

BOGUES_STARTER = """\
# Chaque fonction a un bogue (un seul) : corrigez-le
def moyenne(valeurs):
    somme = 0
    for i in range(1, len(valeurs)):
        somme += valeurs[i]
    return somme / len(valeurs)


def est_hypoglycemie(glycemie_g_l):
    resultat = False
    if glycemie_g_l < 0.70:
        resultat == True
    return resultat


def surface_corporelle(poids_kg, taille_cm):
    sc = (taille_cm * poids_kg / 3600) ** 0.5
"""

BOGUES_SOLUTION = """\
def moyenne(valeurs):
    somme = 0
    for i in range(len(valeurs)):
        somme += valeurs[i]
    return somme / len(valeurs)


def est_hypoglycemie(glycemie_g_l):
    resultat = False
    if glycemie_g_l < 0.70:
        resultat = True
    return resultat


def surface_corporelle(poids_kg, taille_cm):
    sc = (taille_cm * poids_kg / 3600) ** 0.5
    return sc
"""

BOGUES_WRONG = [
    # le code de départ
    BOGUES_STARTER,
    # moyenne et hypoglycémie corrigées, mais pas de return
    BOGUES_SOLUTION.replace("    return sc\n", ""),
    # seul le return ajouté
    BOGUES_STARTER + "    return sc\n",
]


def check_bogues(student):
    moyenne = student.function("moyenne")
    hypo = student.function("est_hypoglycemie")
    surface = student.function("surface_corporelle")
    for valeurs, attendu in [([36.5, 37.0, 38.0], 37.1667), ([40.0, 2.0], 21.0), ([5.5], 5.5)]:
        obtenu = _nombre(moyenne(valeurs), f"moyenne({valeurs})")
        assert math.isclose(obtenu, attendu, abs_tol=1e-3), \
            f"moyenne({valeurs}) : attendu ≈ {attendu}, obtenu {obtenu!r} (toutes les valeurs comptent ?)"
    for g, attendu in [(0.55, True), (0.95, False), (0.70, False)]:
        obtenu = hypo(g)
        assert obtenu is attendu, f"est_hypoglycemie({g}) : attendu {attendu}, obtenu {obtenu!r}"
    for args, attendu in [((70, 175), 1.84), ((80, 180), 2.0)]:
        obtenu = _nombre(surface(*args), f"surface_corporelle{args}")
        assert round(obtenu, 2) == attendu, \
            f"surface_corporelle{args} : attendu ≈ {attendu} m², obtenu {obtenu!r}"


class Env:
    def __init__(self):
        pass

    def exercises(self):
        return [
            # ---------------------------------------------- entraînement
            Exercise(
                key="statut-temperature", title="if / elif / else : le statut thermique",
                points=0, starter=TEMPERATURE_STARTER,
                examples=['statut_temperature(37.2) == "normale"'],
                check=check_temperature, solution=TEMPERATURE_SOLUTION, wrong=TEMPERATURE_WRONG,
            ),
            Exercise(
                key="lire-conditions", kind="text",
                title="Lire du code : booléens et critères", points=0,
                check=check_lire_conditions, solution="True True 1",
                wrong=["True False 1", "False True 1", "True True 2"],
            ),
            Exercise(
                key="nb-tachycardies", title="Une boucle qui compte : les tachycardies",
                points=0, starter=TACHY_STARTER, examples=["nb_tachycardies([72, 110, 98]) == 1"],
                check=check_tachy, solution=TACHY_SOLUTION, wrong=TACHY_WRONG,
            ),
            Exercise(
                key="lire-while", kind="text", title="Lire du code : une boucle while",
                points=0, check=check_lire_while, solution="3 25", wrong=["4 0", "3 30", "2 50"],
            ),
            Exercise(
                key="fahrenheit-celsius", title="return, pas print : des °F aux °C",
                points=0, starter=CELSIUS_STARTER,
                examples=["fahrenheit_vers_celsius(98.6) == 37.0"],
                check=check_celsius, solution=CELSIUS_SOLUTION, wrong=CELSIUS_WRONG,
            ),
            Exercise(
                key="lire-portee", kind="text", title="Lire du code : portée des variables",
                points=0, check=check_lire_portee, solution="2 38.0",
                wrong=["3 37.5", "2 37.5", "3 38.0"],
            ),
            Exercise(
                key="trace-boucle", kind="text", title="Tracer une boucle à la main",
                points=0, check=check_trace, solution="29", wrong=["50", "13"],
            ),
            Exercise(
                key="debit-perfusion", title="Échouer tôt : le débit d'une perfusion",
                points=0, starter=DEBIT_STARTER, examples=["debit_perfusion(1000, 8) == 125.0"],
                check=check_debit, solution=DEBIT_SOLUTION, wrong=DEBIT_WRONG,
            ),
            # ---------------------------------------------- notés
            Exercise(
                key="classe-imc", title="IMC et classes de l'OMS", points=1,
                starter=CLASSE_IMC_STARTER,
                examples=['classe_imc(27.3) == "surpoids"', 'classe_imc(18.5) == "normal"'],
                check=check_classe_imc, solution=CLASSE_IMC_SOLUTION, wrong=CLASSE_IMC_WRONG,
            ),
            Exercise(
                key="classer-tension", title="Classer une pression artérielle (ESC/ESH 2018)",
                points=1, starter=TENSION_STARTER,
                examples=['classer_tension(150, 80) == "HTA grade 1"'],
                check=check_tension, solution=TENSION_SOLUTION, wrong=TENSION_WRONG,
            ),
            Exercise(
                key="qsofa", title="Le score qSOFA (Sepsis-3)", points=1,
                starter=QSOFA_STARTER,
                examples=["qsofa(24, 95, 15) == 2", "qsofa_positif(24, 95, 15) == True"],
                check=check_qsofa, solution=QSOFA_SOLUTION, wrong=QSOFA_WRONG,
            ),
            Exercise(
                key="cha2ds2-vasc", title="Le score CHA₂DS₂-VASc", points=1,
                starter=CHADS_STARTER,
                examples=["cha2ds2_vasc(80, femme=True, diabete=True) == 4"],
                check=check_chads, solution=CHADS_SOLUTION, wrong=CHADS_WRONG,
            ),
            Exercise(
                key="dose-paracetamol", title="Posologie pédiatrique : défauts, raise, lambda",
                points=1, starter=PARACETAMOL_STARTER,
                examples=["dose_paracetamol(12) == 180", "volume_ml(180) == 7.5"],
                check=check_paracetamol, solution=PARACETAMOL_SOLUTION, wrong=PARACETAMOL_WRONG,
            ),
            Exercise(
                key="episodes-fievre", title="Compter les épisodes de fièvre", points=2,
                starter=FIEVRE_STARTER,
                examples=["compter_episodes([37.0, 38.2, 38.5, 37.4, 38.1]) == 2"],
                check=check_fievre, solution=FIEVRE_SOLUTION, wrong=FIEVRE_WRONG,
            ),
            Exercise(
                key="temps-elimination", title="Boucle while : élimination d'un médicament",
                points=1, starter=ELIMINATION_STARTER,
                examples=["temps_elimination(80, 6, 5) == (30, 2.5)"],
                check=check_elimination, solution=ELIMINATION_SOLUTION, wrong=ELIMINATION_WRONG,
            ),
            Exercise(
                key="trouvez-erreur", title="Trouvez l'erreur : trois bogues silencieux",
                points=1, starter=BOGUES_STARTER,
                examples=["moyenne([36.5, 37.0, 38.0])  # ≈ 37.17"],
                check=check_bogues, solution=BOGUES_SOLUTION, wrong=BOGUES_WRONG,
            ),
        ]
