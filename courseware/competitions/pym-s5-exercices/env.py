"""« Python pour la médecine », séance 5 — NumPy et pandas : the exercise set (exercisekit).

Sources: `courseware/tools/notebooks/pym_s5.py` (exercises 1–10 of the Colab
notebook) and the four lessons of `content/python-medecine/pym-s5-numpy-pandas/`.
The notebook reads CSV files from GitHub; the runner has no network and no data
folder, so every exercise here is a function that takes its data as an argument:
the check builds small NumPy arrays and pandas DataFrames grader-side (the codec
sends them both ways) or passes CSV text that the student reads with
`io.StringIO`. Returned arrays, Series and DataFrames come back as real objects.

Order: the practice exercises (points=0) in the order the lessons embed them,
then the scored exercises of `exercices-s5.md`.
"""
from __future__ import annotations

import ast
import math

import numpy as np
import pandas as pd

from exercisekit import Exercise

# « Sans boucle » : the kit's `forbid` answers in English; this course is in
# French, so the same AST walk with a French message.
BOUCLES = {
    ast.For: "une boucle for",
    ast.While: "une boucle while",
    ast.ListComp: "une compréhension de liste",
    ast.GeneratorExp: "une expression génératrice",
}


def sans_boucle(code: str) -> None:
    for node in ast.walk(ast.parse(code, filename="solution.py")):
        nom = BOUCLES.get(type(node))
        assert nom is None, (
            f"sans boucle : votre code utilise {nom} (ligne {node.lineno}) ; "
            "calculez directement sur le tableau entier (calcul vectorisé)"
        )


def _is_array(value) -> bool:
    return isinstance(value, np.ndarray)


def _nombre(student, value, quoi: str) -> None:
    assert isinstance(value, (int, float)), (
        f"{quoi} doit être un nombre, obtenu un objet {student.typename(value)} "
        "(avez-vous remplacé tous les ... du squelette ?)"
    )


# =========================================================================== #
#  Practice — leçon « NumPy : calculer sur des tableaux »
# =========================================================================== #

# --------------------------------------------------------------------------- #
# P1. Des mmHg aux kPa, sans boucle
# --------------------------------------------------------------------------- #

KPA_STARTER = """\
import numpy as np


def pas_en_kpa(pas):
    # pas : un tableau NumPy de pressions en mmHg ; 1 mmHg = 0.133322 kPa
    # Sans boucle : une seule opération sur le tableau.
    return ...
"""

KPA_SOLUTION = """\
import numpy as np


def pas_en_kpa(pas):
    return pas * 0.133322
"""

KPA_WRONG = [
    # division au lieu de multiplication
    "import numpy as np\n\n\ndef pas_en_kpa(pas):\n    return pas / 0.133322\n",
    # une compréhension de liste : une boucle déguisée, et une liste, pas un tableau
    "import numpy as np\n\n\ndef pas_en_kpa(pas):\n    return [p * 0.133322 for p in pas]\n",
]


def check_kpa(student):
    sans_boucle(student.code)
    pas_en_kpa = student.function("pas_en_kpa")
    r = pas_en_kpa(np.array([128, 151, 117]))
    assert _is_array(r), f"pas_en_kpa doit renvoyer un tableau NumPy, obtenu {student.typename(r)}"
    assert r.shape == (3,), f"pas_en_kpa([128, 151, 117]) : 3 valeurs attendues, forme {r.shape}"
    assert np.allclose(r, [17.065216, 20.131622, 15.598674]), \
        f"pas_en_kpa([128, 151, 117]) : attendu ≈ [17.07, 20.13, 15.60], obtenu {np.round(r, 2).tolist()}"
    r = pas_en_kpa(np.array([120, 80.5]))
    assert _is_array(r) and np.allclose(r, [15.99864, 10.732421]), \
        "pas_en_kpa([120, 80.5]) : attendu ≈ [16.00, 10.73]"


# --------------------------------------------------------------------------- #
# P2. Résumer un tableau : moyenne, écart type, maximum
# --------------------------------------------------------------------------- #

RESUME_STARTER = """\
import numpy as np


def resume_pas(pas):
    # Renvoie le tuple (moyenne, écart type, maximum) du tableau pas.
    moyenne = ...
    ecart_type = ...
    maximum = ...
    return moyenne, ecart_type, maximum
"""

RESUME_SOLUTION = """\
import numpy as np


def resume_pas(pas):
    moyenne = pas.mean()
    ecart_type = pas.std()
    maximum = pas.max()
    return moyenne, ecart_type, maximum
"""

RESUME_WRONG = [
    # la médiane au lieu de la moyenne
    "import numpy as np\n\n\ndef resume_pas(pas):\n"
    "    return np.median(pas), pas.std(), pas.max()\n",
    # le minimum au lieu du maximum
    "import numpy as np\n\n\ndef resume_pas(pas):\n"
    "    return pas.mean(), pas.std(), pas.min()\n",
]

PAS = [128, 151, 117, 140, 163, 122, 135, 182, 109, 147]


def check_resume(student):
    sans_boucle(student.code)
    resume_pas = student.function("resume_pas")
    r = resume_pas(np.array(PAS))
    assert isinstance(r, (tuple, list)) and len(r) == 3, \
        f"resume_pas doit renvoyer un tuple de 3 valeurs, obtenu {r!r}"
    moyenne, ecart, maximum = r
    for valeur, quoi in ((moyenne, "la moyenne"), (ecart, "l'écart type"), (maximum, "le maximum")):
        _nombre(student, valeur, quoi)
    assert math.isclose(moyenne, 139.4), f"PAS de la consultation : moyenne attendue 139.4, obtenu {moyenne!r}"
    assert math.isclose(ecart, float(np.std(PAS))), \
        f"PAS de la consultation : écart type attendu ≈ {np.std(PAS):.2f} (.std()), obtenu {ecart!r}"
    assert maximum == 182, f"PAS de la consultation : maximum attendu 182, obtenu {maximum!r}"
    r = resume_pas(np.array([120, 120, 120]))
    assert isinstance(r, (tuple, list)) and list(r) == [120.0, 0.0, 120], f"resume_pas([120, 120, 120]) : attendu (120.0, 0.0, 120), obtenu {r!r}"


# =========================================================================== #
#  Practice — leçon « pandas : lire et explorer un tableau »
# =========================================================================== #

# --------------------------------------------------------------------------- #
# P3. loc ou iloc après un tri — kind choice
# --------------------------------------------------------------------------- #

LOC_CHOICES = ['tri.loc[0]', 'tri.iloc[0]', 'tri[0]', 'ic.loc[0]']


def check_loc(answer: str):
    assert answer == "tri.iloc[0]", (
        "après un tri, l'index garde les étiquettes d'origine : loc[0] est toujours le patient "
        "d'étiquette 0 ; la première ligne du tableau trié s'obtient par position, avec iloc"
    )


# --------------------------------------------------------------------------- #
# P4. Filtrer : fraction d'éjection basse
# --------------------------------------------------------------------------- #

FE_STARTER = """\
def patients_fe_basse(ic, seuil=30):
    # ic : un DataFrame avec une colonne "fraction_ejection" (en %).
    # Renvoie les lignes (toutes les colonnes) des patients dont la fraction
    # d'éjection est strictement inférieure au seuil.
    return ...
"""

FE_SOLUTION = """\
def patients_fe_basse(ic, seuil=30):
    return ic[ic["fraction_ejection"] < seuil]
"""

FE_WRONG = [
    # <= : une FE de 30 % n'est pas « inférieure à 30 % »
    'def patients_fe_basse(ic, seuil=30):\n    return ic[ic["fraction_ejection"] <= seuil]\n',
    # le seuil ignoré
    'def patients_fe_basse(ic, seuil=30):\n    return ic[ic["fraction_ejection"] < 30]\n',
    # le masque au lieu des lignes
    'def patients_fe_basse(ic, seuil=30):\n    return ic["fraction_ejection"] < seuil\n',
]

IC = pd.DataFrame({
    "id_patient": ["IC01", "IC02", "IC03", "IC04", "IC05"],
    "age": [75, 55, 65, 50, 68],
    "fraction_ejection": [20, 38, 30, 25, 60],
    "deces": [1, 0, 0, 1, 0],
})


def _ids(df) -> list:
    return df["id_patient"].tolist()


def check_fe(student):
    patients_fe_basse = student.function("patients_fe_basse")
    r = patients_fe_basse(IC)
    assert isinstance(r, pd.DataFrame), \
        f"patients_fe_basse doit renvoyer un DataFrame (les lignes filtrées), obtenu {student.typename(r)}"
    assert "id_patient" in r.columns, "gardez toutes les colonnes : ic[masque]"
    assert _ids(r) == ["IC01", "IC04"], \
        f"FE de 20, 38, 30, 25, 60 % : seuls IC01 et IC04 sont < 30 %, obtenu {_ids(r)}"
    r = patients_fe_basse(IC, seuil=40)
    assert isinstance(r, pd.DataFrame) and _ids(r) == ["IC01", "IC02", "IC03", "IC04"], \
        "seuil=40 : IC01, IC02, IC03, IC04 attendus (le paramètre seuil doit être utilisé)"


# =========================================================================== #
#  Practice — leçon « Nettoyer des données »
# =========================================================================== #

# --------------------------------------------------------------------------- #
# P5. Normaliser des libellés de service
# --------------------------------------------------------------------------- #

SERVICES_STARTER = """\
def normaliser_services(services):
    # services : une Series de libellés saisis à la main.
    # 1. retirer les espaces autour et passer en minuscules (.str)
    # 2. ramener chaque variante au nom canonique avec .map
    canonique = {
        "cardio": "Cardiologie",
        # ... à compléter : cardiologie, pneumo, pneumologie, neuro, neurologie
    }
    return ...
"""

SERVICES_SOLUTION = """\
def normaliser_services(services):
    canonique = {
        "cardio": "Cardiologie", "cardiologie": "Cardiologie",
        "pneumo": "Pneumologie", "pneumologie": "Pneumologie",
        "neuro": "Neurologie", "neurologie": "Neurologie",
    }
    return services.str.strip().str.lower().map(canonique)
"""

_SERVICES_DICT = (
    '    canonique = {"cardio": "Cardiologie", "cardiologie": "Cardiologie",\n'
    '                 "pneumo": "Pneumologie", "pneumologie": "Pneumologie",\n'
    '                 "neuro": "Neurologie", "neurologie": "Neurologie"}\n'
)

SERVICES_WRONG = [
    # sans strip : "Cardio " n'est pas une clé du dictionnaire
    "def normaliser_services(services):\n" + _SERVICES_DICT
    + "    return services.str.lower().map(canonique)\n",
    # sans lower : "PNEUMO" n'est pas une clé
    "def normaliser_services(services):\n" + _SERVICES_DICT
    + "    return services.str.strip().map(canonique)\n",
]


def check_services(student):
    normaliser_services = student.function("normaliser_services")
    brut = pd.Series(["Cardio ", "cardiologie", "PNEUMO", " pneumologie", "Neuro", "neurologie"])
    r = normaliser_services(brut)
    assert isinstance(r, pd.Series), f"normaliser_services doit renvoyer une Series, obtenu {student.typename(r)}"
    attendu = ["Cardiologie", "Cardiologie", "Pneumologie", "Pneumologie", "Neurologie", "Neurologie"]
    assert r.tolist() == attendu, (
        f"{brut.tolist()} : attendu {attendu}, obtenu {r.tolist()} "
        "(NaN = une variante absente du dictionnaire : strip ? lower ?)"
    )
    r = normaliser_services(pd.Series(["NEURO  ", "  Cardio"]))
    assert isinstance(r, pd.Series) and r.tolist() == ["Neurologie", "Cardiologie"], \
        f'["NEURO  ", "  Cardio"] : attendu ["Neurologie", "Cardiologie"], obtenu {r.tolist()}'


# --------------------------------------------------------------------------- #
# P6. Trouvez l'erreur : une modification perdue (notebook, exercice 9b)
# --------------------------------------------------------------------------- #

OBESITE_STARTER = """\
def marquer_obesite(sejours):
    # Ajoute la colonne "imc" et la colonne "obesite" (True si IMC >= 30).
    # Ce code s'exécute, mais "obesite" reste entièrement à False. Corrigez.
    sejours["imc"] = sejours["poids_kg"] / (sejours["taille_cm"] / 100) ** 2
    sejours["obesite"] = False
    sejours[sejours["imc"] >= 30]["obesite"] = True
    return sejours
"""

OBESITE_SOLUTION = """\
def marquer_obesite(sejours):
    sejours["imc"] = sejours["poids_kg"] / (sejours["taille_cm"] / 100) ** 2
    sejours["obesite"] = False
    sejours.loc[sejours["imc"] >= 30, "obesite"] = True
    return sejours
"""

OBESITE_WRONG = [OBESITE_STARTER]


def check_obesite(student):
    marquer_obesite = student.function("marquer_obesite")
    # IMC : 32.9, 22.9, 35.9, 30.4, 29.3
    sejours = pd.DataFrame({"poids_kg": [95, 70, 110, 88, 75],
                            "taille_cm": [170, 175, 175, 170, 160]})
    r = marquer_obesite(sejours)
    assert isinstance(r, pd.DataFrame), f"marquer_obesite doit renvoyer le DataFrame, obtenu {student.typename(r)}"
    assert "obesite" in r.columns, "la colonne obesite manque"
    attendu = [True, False, True, True, False]
    assert [bool(x) for x in r["obesite"]] == attendu, (
        f"IMC 32.9, 22.9, 35.9, 30.4, 29.3 : obesite attendue {attendu}, obtenu {r['obesite'].tolist()} "
        "(sejours[masque][col] = ... modifie une copie : utilisez sejours.loc[masque, col])"
    )


# =========================================================================== #
#  Practice — leçon « Agréger et joindre »
# =========================================================================== #

# --------------------------------------------------------------------------- #
# P7. groupby : durée moyenne par service
# --------------------------------------------------------------------------- #

DUREE_STARTER = """\
def duree_moyenne_par_service(sejours):
    # Renvoie la durée moyenne de séjour ("duree_sejour") par "service",
    # triée de la plus longue à la plus courte.
    return ...
"""

DUREE_SOLUTION = """\
def duree_moyenne_par_service(sejours):
    moyennes = sejours.groupby("service")["duree_sejour"].mean()
    return moyennes.sort_values(ascending=False)
"""

DUREE_WRONG = [
    # pas trié
    'def duree_moyenne_par_service(sejours):\n'
    '    return sejours.groupby("service")["duree_sejour"].mean()\n',
    # la somme au lieu de la moyenne
    'def duree_moyenne_par_service(sejours):\n'
    '    return sejours.groupby("service")["duree_sejour"].sum().sort_values(ascending=False)\n',
]


def check_duree(student):
    f = student.function("duree_moyenne_par_service")
    sejours = pd.DataFrame({
        "service": ["Cardiologie", "Gériatrie", "Cardiologie", "Pneumologie", "Gériatrie", "Cardiologie"],
        "duree_sejour": [4, 15, 6, 7, 11, 2],
    })
    r = f(sejours)
    assert isinstance(r, pd.Series), f"le résultat doit être une Series (groupby + mean), obtenu {student.typename(r)}"
    assert r.index.tolist() == ["Gériatrie", "Pneumologie", "Cardiologie"], \
        f"moyennes 4, 13, 7 jours : ordre attendu Gériatrie, Pneumologie, Cardiologie ; obtenu {r.index.tolist()}"
    assert np.allclose(r.tolist(), [13.0, 7.0, 4.0]), \
        f"durées moyennes attendues [13.0, 7.0, 4.0], obtenu {r.tolist()}"
    r = f(pd.DataFrame({"service": ["Neurologie"], "duree_sejour": [3]}))
    assert isinstance(r, pd.Series) and r.to_dict() == {"Neurologie": 3.0}, \
        "un seul séjour de 3 jours en Neurologie : {'Neurologie': 3.0}"


# --------------------------------------------------------------------------- #
# P8. merge : quel how ? — kind choice
# --------------------------------------------------------------------------- #

HOW_CHOICES = ['how="inner"', 'how="left"', 'how="right"', 'how="outer"']


def check_how(answer: str):
    assert answer == 'how="left"', (
        "inner perd les séjours sans biologie ; right garde les patients de biologie et perd "
        "les séjours sans biologie ; outer ajoute des patients de biologie sans séjour ; "
        "left garde chaque séjour, et seulement eux"
    )


# =========================================================================== #
#  Scored — page « Exercices — Un export hospitalier »
# =========================================================================== #

# --------------------------------------------------------------------------- #
# 1. Masques booléens : hypertension (notebook, exercice 2)
# --------------------------------------------------------------------------- #

HTA_STARTER = """\
import numpy as np


def bilan_hta(pas):
    # pas : un tableau NumPy de pressions systoliques (mmHg). Sans boucle.
    hta = ...              # masque : PAS >= 140
    n_hta = ...            # nombre de patients hypertendus (un int)
    part_hta = ...         # leur proportion, entre 0 et 1
    n_normale_haute = ...  # nombre de PAS dans [130, 140[
    statut = ...           # tableau de "HTA" / "non HTA" (np.where)
    return {"n_hta": n_hta, "part_hta": part_hta,
            "n_normale_haute": n_normale_haute, "statut": statut}
"""

HTA_SOLUTION = """\
import numpy as np


def bilan_hta(pas):
    hta = pas >= 140
    n_hta = hta.sum()
    part_hta = hta.mean()
    n_normale_haute = ((pas >= 130) & (pas < 140)).sum()
    statut = np.where(hta, "HTA", "non HTA")
    return {"n_hta": n_hta, "part_hta": part_hta,
            "n_normale_haute": n_normale_haute, "statut": statut}
"""

_HTA_RETURN = (
    '    statut = np.where(hta, "HTA", "non HTA")\n'
    '    return {"n_hta": hta.sum(), "part_hta": hta.mean(),\n'
    '            "n_normale_haute": n_nh, "statut": statut}\n'
)

HTA_WRONG = [
    # > au lieu de >= : 140 mmHg est déjà une HTA
    "import numpy as np\n\n\ndef bilan_hta(pas):\n    hta = pas > 140\n"
    "    n_nh = ((pas >= 130) & (pas < 140)).sum()\n" + _HTA_RETURN,
    # | au lieu de & : toutes les PAS passent l'une des deux conditions
    "import numpy as np\n\n\ndef bilan_hta(pas):\n    hta = pas >= 140\n"
    "    n_nh = ((pas >= 130) | (pas < 140)).sum()\n" + _HTA_RETURN,
    # and sur des tableaux : ValueError (truth value of an array is ambiguous)
    "import numpy as np\n\n\ndef bilan_hta(pas):\n    hta = pas >= 140\n"
    "    n_nh = (pas[(pas >= 130) and (pas < 140)]).size\n" + _HTA_RETURN,
]


def check_hta(student):
    sans_boucle(student.code)
    bilan_hta = student.function("bilan_hta")
    cases = [
        (PAS, 5, 0.5, 1, ["non HTA", "HTA", "non HTA", "HTA"]),
        ([139, 140, 130, 129, 200], 2, 0.4, 2, ["non HTA", "HTA", "non HTA", "non HTA"]),
        ([120], 0, 0.0, 0, ["non HTA"]),
    ]
    for pas, n_hta, part, n_nh, debut in cases:
        r = bilan_hta(np.array(pas))
        assert isinstance(r, dict), f"bilan_hta doit renvoyer le dictionnaire du squelette, obtenu {student.typename(r)}"
        for key in ("n_hta", "part_hta", "n_normale_haute", "statut"):
            assert key in r, f"la clé {key!r} manque dans le dictionnaire renvoyé"
        for key in ("n_hta", "part_hta", "n_normale_haute"):
            _nombre(student, r[key], key)
        assert r["n_hta"] == n_hta, f"PAS {pas} : n_hta attendu {n_hta} (PAS >= 140), obtenu {r['n_hta']!r}"
        assert isinstance(r["part_hta"], (int, float)) and math.isclose(r["part_hta"], part), \
            f"PAS {pas} : part_hta attendue {part}, obtenu {r['part_hta']!r}"
        assert r["n_normale_haute"] == n_nh, \
            f"PAS {pas} : n_normale_haute attendu {n_nh} (130 <= PAS < 140, deux conditions et &), " \
            f"obtenu {r['n_normale_haute']!r}"
        statut = r["statut"]
        assert isinstance(statut, (np.ndarray, list)) and len(statut) == len(pas), \
            f"PAS {pas} : statut doit être un tableau d'une valeur par patient"
        assert [str(s) for s in statut][:len(debut)] == debut, \
            f"PAS {pas} : statut attendu {debut}..., obtenu {[str(s) for s in statut]}"


# --------------------------------------------------------------------------- #
# 2. Scores z par broadcasting (notebook, exercice 3b)
# --------------------------------------------------------------------------- #

Z_STARTER = """\
import numpy as np


def scores_z(mesures):
    # mesures : une ligne par patient, une colonne par variable.
    # z = (x - moyenne de la colonne) / écart type de la colonne, sans boucle.
    moyennes = ...
    ecarts = ...
    return ...


def plus_atypique(mesures, colonne):
    # L'indice (la ligne) du patient dont la valeur absolue du z de cette
    # colonne est la plus grande, en int.
    return ...
"""

Z_SOLUTION = """\
import numpy as np


def scores_z(mesures):
    moyennes = mesures.mean(axis=0)
    ecarts = mesures.std(axis=0)
    return (mesures - moyennes) / ecarts


def plus_atypique(mesures, colonne):
    z = scores_z(mesures)
    return int(np.argmax(np.abs(z[:, colonne])))
"""

Z_WRONG = [
    # axis=1 : une moyenne par patient au lieu d'une par variable
    "import numpy as np\n\n\ndef scores_z(mesures):\n"
    "    m = mesures.mean(axis=1, keepdims=True)\n"
    "    return (mesures - m) / mesures.std(axis=1, keepdims=True)\n\n\n"
    "def plus_atypique(mesures, colonne):\n"
    "    return int(np.argmax(np.abs(scores_z(mesures)[:, colonne])))\n",
    # sans valeur absolue : un patient très bas n'est pas repéré
    "import numpy as np\n\n\ndef scores_z(mesures):\n"
    "    return (mesures - mesures.mean(axis=0)) / mesures.std(axis=0)\n\n\n"
    "def plus_atypique(mesures, colonne):\n"
    "    return int(np.argmax(scores_z(mesures)[:, colonne]))\n",
]

MESURES = [[128, 72, 0.95], [151, 88, 1.30], [117, 64, 0.88],
           [140, 80, 1.07], [182, 104, 2.10], [122, 70, 0.92]]
# Un patient en bradycardie sévère : le plus atypique en FC est en bas.
MESURES_2 = [[120, 72, 1.0], [135, 78, 1.1], [128, 75, 0.9], [131, 74, 1.2], [126, 38, 1.0]]


def check_z(student):
    sans_boucle(student.code)
    scores_z = student.function("scores_z")
    plus_atypique = student.function("plus_atypique")
    for mesures in (MESURES, MESURES_2):
        x = np.array(mesures, dtype=float)
        z = scores_z(x)
        assert _is_array(z), f"scores_z doit renvoyer un tableau NumPy, obtenu {student.typename(z)}"
        assert z.shape == x.shape, f"scores_z : forme attendue {x.shape} (comme mesures), obtenu {z.shape}"
        attendu = (x - x.mean(axis=0)) / x.std(axis=0)
        assert np.allclose(z, attendu), (
            f"mesures de forme {x.shape} : chaque colonne de z doit avoir une moyenne 0 et un écart type 1 "
            "(moyennes et écarts avec axis=0)"
        )
    r = plus_atypique(np.array(MESURES, dtype=float), 0)
    assert r == 4, f"PAS de la consultation : le patient le plus atypique est la ligne 4 (182 mmHg), obtenu {r!r}"
    r = plus_atypique(np.array(MESURES_2, dtype=float), 1)
    assert r == 4, (
        f"FC 72, 78, 75, 74, 38 : le plus atypique est la ligne 4 (bradycardie, z très négatif), "
        f"obtenu {r!r} — prenez la valeur absolue de z"
    )


# --------------------------------------------------------------------------- #
# 3. Lire du code : une vue NumPy — kind text
# --------------------------------------------------------------------------- #

def check_vue(answer: str):
    tokens = answer.replace("[", " ").replace("]", " ").replace(",", " ").split()
    assert tokens == ["0", "130", "140"], (
        "b = a[:2] est une vue sur les mêmes données que a : b[0] = 0 modifie aussi a[0], "
        "print(a) affiche [  0 130 140]"
    )


# --------------------------------------------------------------------------- #
# 4. Mortalité par classe d'âge, pd.cut (notebook, exercice 5)
# --------------------------------------------------------------------------- #

AGE_STARTER = """\
import pandas as pd


def mortalite_par_age(ic):
    # ic : un DataFrame avec les colonnes "age" et "deces" (0 ou 1).
    # 1. ajoutez une colonne "classe_age" avec pd.cut : bornes [0, 60, 75, 120],
    #    étiquettes "<60", "60-74", "75+", intervalles fermés à gauche
    # 2. renvoyez le taux de décès par classe (une Series)
    ic["classe_age"] = ...
    return ...
"""

AGE_SOLUTION = """\
import pandas as pd


def mortalite_par_age(ic):
    ic["classe_age"] = pd.cut(ic["age"], bins=[0, 60, 75, 120],
                              labels=["<60", "60-74", "75+"], right=False)
    return ic.groupby("classe_age", observed=True)["deces"].mean()
"""

AGE_WRONG = [
    # right=True (le défaut) : 60 ans tombe dans "<60", 75 ans dans "60-74"
    "import pandas as pd\n\n\ndef mortalite_par_age(ic):\n"
    '    ic["classe_age"] = pd.cut(ic["age"], bins=[0, 60, 75, 120],\n'
    '                              labels=["<60", "60-74", "75+"])\n'
    '    return ic.groupby("classe_age", observed=True)["deces"].mean()\n',
    # le nombre de décès au lieu du taux
    "import pandas as pd\n\n\ndef mortalite_par_age(ic):\n"
    '    ic["classe_age"] = pd.cut(ic["age"], bins=[0, 60, 75, 120],\n'
    '                              labels=["<60", "60-74", "75+"], right=False)\n'
    '    return ic.groupby("classe_age", observed=True)["deces"].sum()\n',
]


def _rates(r) -> dict:
    return {str(k): float(v) for k, v in r.items()}


def check_age(student):
    mortalite_par_age = student.function("mortalite_par_age")
    ic = pd.DataFrame({"age": [45, 59, 60, 62, 74, 75, 80, 91, 55, 68],
                       "deces": [0, 0, 1, 0, 0, 1, 1, 1, 1, 1]})
    r = mortalite_par_age(ic)
    assert isinstance(r, pd.Series), \
        f"mortalite_par_age doit renvoyer une Series (groupby(...)['deces'].mean()), obtenu {student.typename(r)}"
    taux = _rates(r)
    assert set(taux) == {"<60", "60-74", "75+"}, f"classes attendues <60, 60-74, 75+ ; obtenu {sorted(taux)}"
    attendu = {"<60": 1 / 3, "60-74": 0.5, "75+": 1.0}
    assert all(math.isclose(taux[k], v) for k, v in attendu.items()), (
        f"âges 45…91 : taux attendus <60 : 0.33, 60-74 : 0.5, 75+ : 1.0 ; obtenu "
        f"{ {k: round(v, 2) for k, v in taux.items()} } (60 ans est dans 60-74 : right=False)"
    )
    r = mortalite_par_age(pd.DataFrame({"age": [30, 61, 76, 77], "deces": [0, 1, 0, 1]}))
    taux = _rates(r) if isinstance(r, pd.Series) else {}
    assert taux == {"<60": 0.0, "60-74": 1.0, "75+": 0.5}, \
        f"âges 30, 61, 76, 77, décès 0, 1, 0, 1 : attendu <60 : 0.0, 60-74 : 1.0, 75+ : 0.5 ; obtenu {taux}"


# --------------------------------------------------------------------------- #
# 5. Options de read_csv : pic de réanimation (notebook, exercice 6)
# --------------------------------------------------------------------------- #

REA_STARTER = """\
import io

import pandas as pd


def pic_reanimation(texte_csv, dep):
    # texte_csv : le contenu d'un fichier CSV (colonnes dep, jour, hosp, rea).
    # Lisez-le avec pd.read_csv(io.StringIO(texte_csv), ...) de sorte que
    # dep reste du texte ("01", pas 1) et que jour soit une date.
    # Renvoyez {"pic": maximum de rea pour ce dep, "jour": la date de ce pic}.
    cov = ...
    ...
    return {"pic": ..., "jour": ...}
"""

REA_SOLUTION = """\
import io

import pandas as pd


def pic_reanimation(texte_csv, dep):
    cov = pd.read_csv(io.StringIO(texte_csv), dtype={"dep": str},
                      parse_dates=["jour"])
    d = cov[cov["dep"] == dep]
    i = d["rea"].idxmax()
    return {"pic": d.loc[i, "rea"], "jour": d.loc[i, "jour"]}
"""

REA_WRONG = [
    # dep lu comme un nombre : "01" devient 1, le filtre ne trouve plus rien
    "import io\n\nimport pandas as pd\n\n\ndef pic_reanimation(texte_csv, dep):\n"
    '    cov = pd.read_csv(io.StringIO(texte_csv), parse_dates=["jour"])\n'
    '    d = cov[cov["dep"] == dep]\n    i = d["rea"].idxmax()\n'
    '    return {"pic": d.loc[i, "rea"], "jour": d.loc[i, "jour"]}\n',
    # jour resté du texte
    "import io\n\nimport pandas as pd\n\n\ndef pic_reanimation(texte_csv, dep):\n"
    '    cov = pd.read_csv(io.StringIO(texte_csv), dtype={"dep": str})\n'
    '    d = cov[cov["dep"] == dep]\n    i = d["rea"].idxmax()\n'
    '    return {"pic": d.loc[i, "rea"], "jour": d.loc[i, "jour"]}\n',
    # le pic de tout le fichier, pas du département
    "import io\n\nimport pandas as pd\n\n\ndef pic_reanimation(texte_csv, dep):\n"
    '    cov = pd.read_csv(io.StringIO(texte_csv), dtype={"dep": str}, parse_dates=["jour"])\n'
    '    i = cov["rea"].idxmax()\n'
    '    return {"pic": cov.loc[i, "rea"], "jour": cov.loc[i, "jour"]}\n',
]

COVID_CSV = """\
dep,jour,hosp,rea
01,2020-04-01,120,30
01,2020-04-02,131,34
01,2020-04-03,128,33
75,2020-04-01,2400,800
75,2020-04-08,2700,855
75,2020-04-09,2650,850
13,2020-04-01,900,250
13,2020-04-05,950,240
"""


def check_rea(student):
    pic_reanimation = student.function("pic_reanimation")
    for dep, pic, jour in (("75", 855, "2020-04-08"), ("01", 34, "2020-04-02"), ("13", 250, "2020-04-01")):
        r = pic_reanimation(COVID_CSV, dep)
        assert isinstance(r, dict) and "pic" in r and "jour" in r, \
            f'pic_reanimation doit renvoyer {{"pic": ..., "jour": ...}}, obtenu {r!r}'
        _nombre(student, r["pic"], "pic")
        assert r["pic"] == pic, f"département {dep} : pic de réanimation attendu {pic}, obtenu {r['pic']!r}"
        assert isinstance(r["jour"], pd.Timestamp), (
            f"département {dep} : jour doit être une date (pd.Timestamp), obtenu {r['jour']!r} "
            "— lisez la colonne avec parse_dates"
        )
        assert r["jour"] == pd.Timestamp(jour), f"département {dep} : pic le {jour}, obtenu {r['jour']}"


# --------------------------------------------------------------------------- #
# 6. Nettoyer un export hospitalier (notebook, exercice 7) — 2 points
# --------------------------------------------------------------------------- #

NETTOYER_STARTER = """\
import numpy as np


def nettoyer_sejours(brut):
    # 1. sans les lignes en double, index renuméroté 0, 1, 2...
    sejours = ...
    # 2. sexe : "F", "f", "Femme" -> "F" ; "M", "Homme" -> "M"
    sejours["sexe"] = ...
    # 3. taille_cm : une valeur < 3 est en mètres -> la multiplier par 100
    ...
    # 4. glycemie : une valeur > 4 est en mmol/L -> la diviser par 5.551
    sejours["glycemie"] = ...
    # 5. age : 999 veut dire « inconnu » -> np.nan
    sejours["age"] = ...
    return sejours
"""

NETTOYER_SOLUTION = """\
import numpy as np


def nettoyer_sejours(brut):
    sejours = brut.drop_duplicates().reset_index(drop=True)
    sejours["sexe"] = sejours["sexe"].map({"F": "F", "f": "F", "Femme": "F",
                                           "M": "M", "Homme": "M"})
    en_metres = sejours["taille_cm"] < 3
    sejours.loc[en_metres, "taille_cm"] = sejours.loc[en_metres, "taille_cm"] * 100
    g = sejours["glycemie"]
    sejours["glycemie"] = np.where(g > 4, g / 5.551, g)
    sejours["age"] = sejours["age"].replace(999, np.nan)
    return sejours
"""


def _nettoyer(dedup: str, sexe: str, taille: str) -> str:
    return (
        "import numpy as np\n\n\ndef nettoyer_sejours(brut):\n"
        f"    sejours = {dedup}\n"
        f'    sejours["sexe"] = {sexe}\n'
        '    en_metres = sejours["taille_cm"] < 3\n'
        f"    {taille}\n"
        '    g = sejours["glycemie"]\n'
        '    sejours["glycemie"] = np.where(g > 4, g / 5.551, g)\n'
        '    sejours["age"] = sejours["age"].replace(999, np.nan)\n'
        "    return sejours\n"
    )


_DEDUP = "brut.drop_duplicates().reset_index(drop=True)"
_SEXE = 'sejours["sexe"].map({"F": "F", "f": "F", "Femme": "F", "M": "M", "Homme": "M"})'
_TAILLE = 'sejours.loc[en_metres, "taille_cm"] = sejours.loc[en_metres, "taille_cm"] * 100'

NETTOYER_WRONG = [
    # la première lettre en majuscule : "Homme" devient "H"
    _nettoyer(_DEDUP, 'sejours["sexe"].str.upper().str[0]', _TAILLE),
    # affectation en chaîne : la taille n'est pas corrigée dans sejours
    _nettoyer(_DEDUP, _SEXE,
              'sejours[en_metres]["taille_cm"] = sejours[en_metres]["taille_cm"] * 100'),
    # index non renuméroté
    _nettoyer("brut.drop_duplicates()", _SEXE, _TAILLE),
]

NAN = float("nan")
BRUT = pd.DataFrame({
    "id_sejour": ["S01", "S02", "S03", "S03", "S04", "S05", "S06"],
    "sexe": ["F", "Homme", "f", "f", "Femme", "M", "M"],
    "age": [72, 999, 55, 55, 88, 64, 999],
    "taille_cm": [162, 1.78, 170, 170, NAN, 181, 1.65],
    "glycemie": [1.05, 6.1, 0.95, 0.95, 7.2, NAN, 1.30],
})


def _same(a: list, b: list) -> bool:
    """Equal lists of floats, NaN equal to NaN."""
    return len(a) == len(b) and all(
        (isinstance(x, float) and math.isnan(x) and isinstance(y, float) and math.isnan(y))
        or (not (isinstance(x, float) and math.isnan(x)) and math.isclose(x, y, abs_tol=1e-3))
        for x, y in zip(a, b)
    )


def _fmt(values: list) -> list:
    return [None if isinstance(v, float) and math.isnan(v) else round(v, 3) for v in values]


def check_nettoyer(student):
    nettoyer_sejours = student.function("nettoyer_sejours")
    s = nettoyer_sejours(BRUT)
    assert isinstance(s, pd.DataFrame), f"nettoyer_sejours doit renvoyer un DataFrame, obtenu {student.typename(s)}"
    for col in ("id_sejour", "sexe", "age", "taille_cm", "glycemie"):
        assert col in s.columns, f"la colonne {col!r} manque"
    assert s["id_sejour"].tolist() == ["S01", "S02", "S03", "S04", "S05", "S06"], \
        f"7 lignes dont un doublon (S03) : 6 séjours attendus, obtenu {s['id_sejour'].tolist()}"
    assert s.index.tolist() == [0, 1, 2, 3, 4, 5], \
        f"index attendu 0 à 5 après reset_index(drop=True), obtenu {s.index.tolist()}"
    assert s["sexe"].tolist() == ["F", "M", "F", "F", "M", "M"], \
        f'sexe "F", "Homme", "f", "Femme", "M", "M" : attendu F, M, F, F, M, M ; obtenu {s["sexe"].tolist()}'
    taille = [float(v) for v in s["taille_cm"]]
    assert _same(taille, [162, 178, 170, NAN, 181, 165]), (
        f"taille_cm attendue [162, 178, 170, NaN, 181, 165] (1.78 m -> 178 cm, la taille manquante le reste), "
        f"obtenu {_fmt(taille)} — sejours[masque][\"taille_cm\"] = ... modifie une copie : "
        "écrivez sejours.loc[masque, \"taille_cm\"] = ..."
    )
    glyc = [float(v) for v in s["glycemie"]]
    assert _same(glyc, [1.05, 6.1 / 5.551, 0.95, 7.2 / 5.551, NAN, 1.30]), (
        f"glycemie attendue ≈ [1.05, 1.099, 0.95, 1.297, NaN, 1.3] (6.1 et 7.2 mmol/L convertis), "
        f"obtenu {_fmt(glyc)}"
    )
    age = [float(v) for v in s["age"]]
    assert _same(age, [72, NAN, 55, 88, 64, NAN]), \
        f"age attendu [72, NaN, 55, 88, 64, NaN] (999 = inconnu), obtenu {_fmt(age)}"
    un = pd.DataFrame({"id_sejour": ["S10"], "sexe": ["Femme"], "age": [999],
                       "taille_cm": [1.60], "glycemie": [5.551]})
    s = nettoyer_sejours(un)
    assert isinstance(s, pd.DataFrame) and s["sexe"].tolist() == ["F"] \
        and _same([float(s["taille_cm"][0]), float(s["glycemie"][0]), float(s["age"][0])], [160, 1.0, NAN]), \
        "un séjour Femme, âge 999, 1.60 m, glycémie 5.551 mmol/L : attendu F, 160 cm, 1.0 g/L, âge NaN"


# --------------------------------------------------------------------------- #
# 7. Dates en deux formats et durée de séjour (notebook, étape 7.4)
# --------------------------------------------------------------------------- #

DATES_STARTER = """\
import pandas as pd


def durees_sejour(sejours):
    # date_entree mélange "AAAA-MM-JJ" et "JJ/MM/AAAA" ; date_sortie est en
    # "AAAA-MM-JJ". Renvoyez la durée de chaque séjour en jours (une Series).
    entree = ...
    sortie = ...
    return ...
"""

DATES_SOLUTION = """\
import pandas as pd


def durees_sejour(sejours):
    iso = pd.to_datetime(sejours["date_entree"], format="%Y-%m-%d", errors="coerce")
    fr = pd.to_datetime(sejours["date_entree"], format="%d/%m/%Y", errors="coerce")
    entree = iso.fillna(fr)
    sortie = pd.to_datetime(sejours["date_sortie"], format="%Y-%m-%d")
    return (sortie - entree).dt.days
"""

DATES_WRONG = [
    # format="mixed" sans dayfirst : 03/02/2025 lu comme le 2 mars
    "import pandas as pd\n\n\ndef durees_sejour(sejours):\n"
    '    entree = pd.to_datetime(sejours["date_entree"], format="mixed")\n'
    '    sortie = pd.to_datetime(sejours["date_sortie"], format="%Y-%m-%d")\n'
    "    return (sortie - entree).dt.days\n",
    # sans format : le format de la première date est imposé aux autres (erreur)
    "import pandas as pd\n\n\ndef durees_sejour(sejours):\n"
    '    entree = pd.to_datetime(sejours["date_entree"])\n'
    '    sortie = pd.to_datetime(sejours["date_sortie"])\n'
    "    return (sortie - entree).dt.days\n",
    # une seule passe : les dates ISO deviennent NaT
    "import pandas as pd\n\n\ndef durees_sejour(sejours):\n"
    '    entree = pd.to_datetime(sejours["date_entree"], format="%d/%m/%Y", errors="coerce")\n'
    '    sortie = pd.to_datetime(sejours["date_sortie"], format="%Y-%m-%d")\n'
    "    return (sortie - entree).dt.days\n",
]


def _as_list(r) -> list:
    return [None if isinstance(v, float) and math.isnan(v) else v for v in pd.Series(r).tolist()]


def check_dates(student):
    durees_sejour = student.function("durees_sejour")
    sejours = pd.DataFrame({
        "date_entree": ["2025-02-12", "03/02/2025", "2025-12-26", "26/12/2025", "2025-03-01"],
        "date_sortie": ["2025-02-20", "2025-02-10", "2026-01-02", "2025-12-30", "2025-03-02"],
    })
    r = durees_sejour(sejours)
    assert isinstance(r, (pd.Series, list, np.ndarray)), \
        f"durees_sejour doit renvoyer une Series de durées en jours, obtenu {student.typename(r)}"
    assert _as_list(r) == [8, 7, 7, 4, 1], (
        "entrées 2025-02-12, 03/02/2025, 2025-12-26, 26/12/2025, 2025-03-01 : durées attendues "
        f"[8, 7, 7, 4, 1], obtenu {_as_list(r)} (03/02/2025 est le 3 février ; None = date non convertie)"
    )
    r = durees_sejour(pd.DataFrame({"date_entree": ["29/02/2024"], "date_sortie": ["2024-03-01"]}))
    assert _as_list(r) == [1], f"entrée le 29/02/2024, sortie le 2024-03-01 : 1 jour, obtenu {_as_list(r)}"


# --------------------------------------------------------------------------- #
# 8. Biologie : pivot, merge et agg (notebook, exercice 8) — 2 points
# --------------------------------------------------------------------------- #

BIO_STARTER = """\
import pandas as pd


def joindre_biologie(sejours, examens):
    # examens : une ligne par mesure (id_patient, examen, valeur).
    # 1. large : une ligne par patient, une colonne par examen (pivot)
    # 2. renvoyez sejours joint à large sur id_patient, en gardant
    #    chaque séjour, et seulement eux
    large = ...
    return ...


def resume_par_service(sejours):
    # Un tableau par service avec trois colonnes nommées, dans cet ordre :
    # n (nombre de séjours), duree_moy (durée moyenne), mortalite (taux de décès)
    return ...
"""

BIO_SOLUTION = """\
import pandas as pd


def joindre_biologie(sejours, examens):
    large = examens.pivot(index="id_patient", columns="examen", values="valeur")
    return sejours.merge(large.reset_index(), on="id_patient", how="left")


def resume_par_service(sejours):
    return sejours.groupby("service").agg(n=("id_sejour", "count"),
                                          duree_moy=("duree_sejour", "mean"),
                                          mortalite=("deces", "mean"))
"""

_RESUME = (
    "\n\ndef resume_par_service(sejours):\n"
    '    return sejours.groupby("service").agg(n=("id_sejour", "count"),\n'
    '                                          duree_moy=("duree_sejour", "mean"),\n'
    '                                          mortalite=("deces", "mean"))\n'
)
_PIVOT = '    large = examens.pivot(index="id_patient", columns="examen", values="valeur")\n'

BIO_WRONG = [
    # how="inner" : le séjour sans biologie disparaît
    "import pandas as pd\n\n\ndef joindre_biologie(sejours, examens):\n" + _PIVOT
    + '    return sejours.merge(large.reset_index(), on="id_patient", how="inner")\n' + _RESUME,
    # jointure sur le format long : chaque séjour est dupliqué par mesure
    "import pandas as pd\n\n\ndef joindre_biologie(sejours, examens):\n"
    '    return sejours.merge(examens, on="id_patient", how="left")\n' + _RESUME,
    # agg sans noms : les colonnes ne sont pas n, duree_moy, mortalite
    "import pandas as pd\n\n\ndef joindre_biologie(sejours, examens):\n" + _PIVOT
    + '    return sejours.merge(large.reset_index(), on="id_patient", how="left")\n'
    "\n\ndef resume_par_service(sejours):\n"
    '    return sejours.groupby("service")[["duree_sejour", "deces"]].mean()\n',
]

SEJOURS = pd.DataFrame({
    "id_sejour": ["S01", "S02", "S03", "S04", "S05"],
    "id_patient": ["P1", "P2", "P1", "P3", "P4"],
    "service": ["Cardiologie", "Cardiologie", "Gériatrie", "Gériatrie", "Pneumologie"],
    "duree_sejour": [5, 9, 12, 15, 6],
    "deces": [0, 1, 0, 1, 0],
})
EXAMENS = pd.DataFrame({
    "id_patient": ["P1", "P1", "P2", "P2", "P3", "P5"],
    "examen": ["crp", "hemoglobine", "crp", "hemoglobine", "crp", "crp"],
    "valeur": [4.0, 13.5, 25.0, 11.2, 60.0, 3.0],
})


def _col(df, col: str) -> list:
    return [None if isinstance(v, float) and math.isnan(v) else v for v in df[col].tolist()]


def check_bio(student):
    joindre_biologie = student.function("joindre_biologie")
    c = joindre_biologie(SEJOURS, EXAMENS)
    assert isinstance(c, pd.DataFrame), f"joindre_biologie doit renvoyer un DataFrame, obtenu {student.typename(c)}"
    assert "id_sejour" in c.columns, "gardez les colonnes de sejours"
    assert len(c) == 5, (
        f"5 séjours en entrée : 5 lignes attendues après la jointure, obtenu {len(c)} "
        "(moins : how ne garde pas tous les séjours ; plus : jointure sur le format long ?)"
    )
    for col in ("crp", "hemoglobine"):
        assert col in c.columns, f"une colonne par examen attendue : {col!r} manque (pivot)"
    c = c.set_index("id_sejour")
    assert _col(c.loc[["S01", "S02", "S03", "S04", "S05"]], "crp") == [4.0, 25.0, 4.0, 60.0, None], \
        "crp par séjour attendue S01 : 4.0, S02 : 25.0, S03 : 4.0 (même patient que S01), S04 : 60.0, S05 : NaN"
    assert _col(c.loc[["S04"]], "hemoglobine") == [None], "P3 n'a pas d'hémoglobine : NaN attendu pour S04"

    resume_par_service = student.function("resume_par_service")
    r = resume_par_service(SEJOURS)
    assert isinstance(r, pd.DataFrame), f"resume_par_service doit renvoyer un DataFrame, obtenu {student.typename(r)}"
    assert list(r.columns) == ["n", "duree_moy", "mortalite"], \
        f"colonnes attendues ['n', 'duree_moy', 'mortalite'] (agg avec des noms), obtenu {list(r.columns)}"
    attendu = {"Cardiologie": [2, 7.0, 0.5], "Gériatrie": [2, 13.5, 0.5], "Pneumologie": [1, 6.0, 0.0]}
    obtenu = {str(k): [float(x) for x in v] for k, v in zip(r.index, r.values.tolist())}
    assert obtenu == attendu, f"résumé par service attendu {attendu}, obtenu {obtenu}"
    un = SEJOURS.iloc[[4]]
    r = resume_par_service(un)
    assert isinstance(r, pd.DataFrame) and r.index.tolist() == ["Pneumologie"] \
        and [float(x) for x in r.iloc[0].tolist()] == [1.0, 6.0, 0.0], \
        "un seul séjour (Pneumologie, 6 jours, vivant) : n = 1, duree_moy = 6.0, mortalite = 0.0"


# =========================================================================== #

class Env:
    def __init__(self):
        pass

    def exercises(self):
        return [
            # --- practice, in lesson order -----------------------------------
            Exercise(
                key="pas-en-kpa", title="Des mmHg aux kPa, sans boucle", points=0,
                starter=KPA_STARTER, examples=["pas_en_kpa(np.array([128]))  # array([17.065216])"],
                check=check_kpa, solution=KPA_SOLUTION, wrong=KPA_WRONG,
            ),
            Exercise(
                key="resume-pas", title="Moyenne, écart type et maximum d'un tableau", points=0,
                starter=RESUME_STARTER, examples=["resume_pas(np.array([120, 140]))  # (130.0, 10.0, 140)"],
                check=check_resume, solution=RESUME_SOLUTION, wrong=RESUME_WRONG,
            ),
            Exercise(
                key="loc-ou-iloc", kind="choice", points=0,
                title="Après tri = ic.sort_values(\"age\", ascending=False), "
                      "quelle expression donne la ligne du patient le plus âgé ?",
                choices=LOC_CHOICES, check=check_loc, solution="tri.iloc[0]",
                wrong=["tri.loc[0]", "ic.loc[0]"],
            ),
            Exercise(
                key="fe-basse", title="Filtrer : fraction d'éjection basse", points=0,
                starter=FE_STARTER, examples=["patients_fe_basse(ic)  # les lignes où FE < 30"],
                check=check_fe, solution=FE_SOLUTION, wrong=FE_WRONG,
            ),
            Exercise(
                key="normaliser-services", title="Normaliser des libellés de service", points=0,
                starter=SERVICES_STARTER,
                examples=['normaliser_services(pd.Series(["Cardio "])).tolist() == ["Cardiologie"]'],
                check=check_services, solution=SERVICES_SOLUTION, wrong=SERVICES_WRONG,
            ),
            Exercise(
                key="marquer-obesite", title="Trouvez l'erreur : une modification perdue", points=0,
                starter=OBESITE_STARTER, examples=["95 kg, 170 cm -> obesite True"],
                check=check_obesite, solution=OBESITE_SOLUTION, wrong=OBESITE_WRONG,
            ),
            Exercise(
                key="duree-par-service", title="groupby : durée moyenne par service", points=0,
                starter=DUREE_STARTER, examples=["duree_moyenne_par_service(sejours).index[0]  # le plus long"],
                check=check_duree, solution=DUREE_SOLUTION, wrong=DUREE_WRONG,
            ),
            Exercise(
                key="jointure-how", kind="choice", points=0,
                title="sejours.merge(large, on=\"id_patient\", ...) : quel how garde chaque séjour, "
                      "et seulement les séjours ?",
                choices=HOW_CHOICES, check=check_how, solution='how="left"',
                wrong=['how="inner"', 'how="outer"'],
            ),
            # --- scored, exercices-s5.md -------------------------------------
            Exercise(
                key="bilan-hta", title="Masques booléens : hypertension", points=1,
                starter=HTA_STARTER, examples=['bilan_hta(np.array([128, 151]))["n_hta"] == 1'],
                check=check_hta, solution=HTA_SOLUTION, wrong=HTA_WRONG,
            ),
            Exercise(
                key="scores-z", title="Scores z par broadcasting", points=1,
                starter=Z_STARTER, examples=["scores_z(mesures).mean(axis=0)  # ≈ [0, 0, 0]",
                                             "plus_atypique(mesures, 0) == 4"],
                check=check_z, solution=Z_SOLUTION, wrong=Z_WRONG,
            ),
            Exercise(
                key="vue-numpy", kind="text", points=1,
                title="Lire du code : a = np.array([120, 130, 140]) ; b = a[:2] ; b[0] = 0 ; "
                      "qu'affiche print(a) ?",
                check=check_vue, solution="[  0 130 140]", wrong=["[120 130 140]", "[0 130]"],
            ),
            Exercise(
                key="mortalite-age", title="Mortalité par classe d'âge avec pd.cut", points=1,
                starter=AGE_STARTER, examples=['mortalite_par_age(ic)["75+"]  # taux de décès des 75 ans et plus'],
                check=check_age, solution=AGE_SOLUTION, wrong=AGE_WRONG,
            ),
            Exercise(
                key="pic-reanimation", title="Options de read_csv : le pic de réanimation", points=1,
                starter=REA_STARTER, examples=['pic_reanimation(texte, "75")["pic"]  # 855 sur l\'exemple'],
                check=check_rea, solution=REA_SOLUTION, wrong=REA_WRONG,
            ),
            Exercise(
                key="nettoyer-sejours", title="Nettoyer un export de séjours", points=2,
                starter=NETTOYER_STARTER, examples=['nettoyer_sejours(brut)["sexe"].unique()  # F et M'],
                check=check_nettoyer, solution=NETTOYER_SOLUTION, wrong=NETTOYER_WRONG,
            ),
            Exercise(
                key="durees-sejour", title="Deux formats de date et la durée de séjour", points=1,
                starter=DATES_STARTER,
                examples=['entrée "03/02/2025", sortie "2025-02-10" -> 7'],
                check=check_dates, solution=DATES_SOLUTION, wrong=DATES_WRONG,
            ),
            Exercise(
                key="biologie-jointure", title="Biologie : pivot, merge et agg", points=2,
                starter=BIO_STARTER, examples=["len(joindre_biologie(sejours, examens)) == len(sejours)"],
                check=check_bio, solution=BIO_SOLUTION, wrong=BIO_WRONG,
            ),
        ]
