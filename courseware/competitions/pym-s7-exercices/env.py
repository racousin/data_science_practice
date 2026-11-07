"""« Python pour la médecine », séance 7 — Écrire du code de qualité (exercise_v1).

Converted from the séance 7 notebook (`courseware/tools/notebooks/pym_s7.py`),
which builds the package `medcalc` with `%%writefile` cells, tests it with
pytest and lints it with pylint. Here every exercise is one module of code
(no package, no files, no pytest, no pylint in the runner):

- the `medcalc` modules (`conversions`, `scores`) are written as one module
  each; `ValueError`s are checked with `student.raises`;
- the test exercises keep the notebook's mutants: the student's `test_*`
  functions run against the reference code (`student.run_tests(impl=...)`,
  all must pass), then against each bugged copy (at least one must fail).
  pytest is not in the runner, so the tests use `math.isclose` and a given
  helper `leve` in place of `pytest.approx` / `pytest.raises`, and a loop over
  a table of cases in place of `parametrize`;
- the pylint exercise checks the PEP 8 points pylint would flag on the
  notebook's `mauvais_code.py`, on the code's AST (grader side).

Practice exercises (points=0) come first, in the order the three lessons
embed them; then the scored exercises of `exercices-s7.md`.
"""
from __future__ import annotations

import ast
import math
import re

from exercisekit import Exercise


def _proche(a, b, tol=1e-6):
    return isinstance(a, (int, float)) and math.isclose(a, b, rel_tol=tol, abs_tol=tol)


# --------------------------------------------------------------------------- #
# Entraînement 1. Le bloc `if __name__ == "__main__"` (leçon « packages »)
# --------------------------------------------------------------------------- #

MAIN_STARTER = """\
def imc(poids_kg, taille_m):
    return ...


# À vous : affichez imc(70, 1.75) seulement quand le fichier est lancé
# comme un script, pas quand il est importé.
"""

MAIN_SOLUTION = """\
def imc(poids_kg, taille_m):
    return poids_kg / taille_m ** 2


if __name__ == "__main__":
    print(imc(70, 1.75))
"""

MAIN_WRONG = [
    # l'affichage au niveau du module : il s'exécute aussi à l'import
    "def imc(poids_kg, taille_m):\n    return poids_kg / taille_m ** 2\n\n\n"
    "print(imc(70, 1.75))\n",
    # le bloc compare __name__ au nom du fichier
    "def imc(poids_kg, taille_m):\n    return poids_kg / taille_m ** 2\n\n\n"
    'if __name__ == "calculs":\n    print(imc(70, 1.75))\n',
]


def _a_un_bloc_main(code):
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            parts = [node.test.left, *node.test.comparators]
            noms = [p.id for p in parts if isinstance(p, ast.Name)]
            textes = [p.value for p in parts if isinstance(p, ast.Constant)]
            if noms == ["__name__"] and textes == ["__main__"]:
                return True
    return False


def check_main_guard(student):
    assert student.printed == "", (
        "à l'import, votre fichier a affiché "
        f"{student.printed.strip()!r} : l'affichage doit être dans le bloc "
        'if __name__ == "__main__":'
    )
    assert _a_un_bloc_main(student.code), \
        'il manque le bloc if __name__ == "__main__": qui affiche imc(70, 1.75)'
    imc = student.function("imc")
    assert _proche(imc(70, 1.75), 70 / 1.75 ** 2), \
        "imc(70, 1.75) : attendu ≈ 22.86 (poids divisé par la taille au carré)"
    assert _proche(imc(80, 2.0), 20.0), "imc(80, 2.0) : attendu 20.0"


# --------------------------------------------------------------------------- #
# Entraînement 2. pip install -e . (leçon « packages ») — kind choice
# --------------------------------------------------------------------------- #

EDITABLE_CHOICES = [
    "pip install -e .",
    "pip install .",
    "pip install medcalc.py",
    "pip install pyproject.toml",
]


def check_pip_editable(answer):
    assert answer == "pip install -e .", (
        "seul le mode éditable (-e) fait lire à Python vos fichiers en place : "
        "pip install . copie le package, il faudrait réinstaller à chaque modification"
    )


# --------------------------------------------------------------------------- #
# Entraînement 3. Un premier test (leçon « tests unitaires »)
# --------------------------------------------------------------------------- #

IMC_REF = """\
def imc(poids_kg, taille_m):
    return poids_kg / taille_m ** 2
"""

IMC_MUTANTS = {
    "un IMC divisé par la taille au lieu de son carré":
        "def imc(poids_kg, taille_m):\n    return poids_kg / taille_m\n",
    "un IMC arrondi à l'entier":
        "def imc(poids_kg, taille_m):\n    return round(poids_kg / taille_m ** 2)\n",
}

PREMIER_TEST_STARTER = """\
# La fonction imc(poids_kg, taille_m) est fournie par le correcteur :
# ne la définissez pas, testez-la.

def test_imc():
    ...
"""

PREMIER_TEST_SOLUTION = """\
def test_imc():
    assert imc(80, 2.0) == 20
    assert round(imc(70, 1.75), 1) == 22.9
"""

PREMIER_TEST_WRONG = [
    # un seul cas, à valeur entière : l'arrondi à l'entier passe
    "def test_imc():\n    assert imc(80, 2.0) == 20\n",
    # une valeur fausse calculée de tête : le test échoue sur le bon code
    "def test_imc():\n    assert imc(70, 1.75) == 40\n",
]


def _verifier_tests(student, reference, mutants):
    ref = student.run_tests(impl=reference)
    assert ref.names, "aucune fonction test_... : un test est une fonction dont le nom commence par test_"
    rates = [f"{r.name} : {r.message or r.outcome}" for r in ref.results if r.outcome != "passed"]
    assert ref.all_passed, (
        "vos tests échouent sur le code CORRECT, il faut corriger les tests : "
        + " ; ".join(rates)
    )
    for nom, mutant in mutants.items():
        assert student.run_tests(impl=mutant).any_failed, \
            f"bug non détecté par vos tests : {nom}. Ajoutez un cas qui le révèle."


def check_premier_test(student):
    _verifier_tests(student, IMC_REF, IMC_MUTANTS)


# --------------------------------------------------------------------------- #
# Entraînement 4. 0.1 + 0.2 == 0.3 (leçon « tests unitaires ») — kind text
# --------------------------------------------------------------------------- #

def check_flottants(answer):
    assert answer.strip().strip("`'\"") == "False", (
        "0.1 + 0.2 vaut 0.30000000000000004 en virgule flottante : la comparaison "
        "exacte affiche False (d'où pytest.approx ou math.isclose)"
    )


# --------------------------------------------------------------------------- #
# Entraînement 5. Mise en forme PEP 8 (leçon « PEP 8 ») — kind choice
# --------------------------------------------------------------------------- #

FORME_CHOICES = [
    "if glycemie is None:",
    "if glycemie == None :",
    "if glycemie==None:",
    "if(glycemie is None) :",
]


def check_mise_en_forme(answer):
    assert answer == "if glycemie is None:", (
        "on compare à None avec is, avec un espace de chaque côté et aucun "
        "espace avant les deux-points"
    )


# --------------------------------------------------------------------------- #
# Entraînement 6. Une docstring (leçon « PEP 8 »)
# --------------------------------------------------------------------------- #

DOCSTRING_STARTER = """\
def creatinine_umol_vers_mgdl(creatinine_umol):
    # À vous : remplacez ce commentaire par une docstring
    return creatinine_umol / 88.4
"""

DOCSTRING_SOLUTION = '''\
def creatinine_umol_vers_mgdl(creatinine_umol):
    """Convertit une créatininémie de µmol/L en mg/dL."""
    return creatinine_umol / 88.4
'''

DOCSTRING_WRONG = [
    # un commentaire n'est pas une docstring
    "def creatinine_umol_vers_mgdl(creatinine_umol):\n"
    "    # Convertit une créatininémie de µmol/L en mg/dL.\n"
    "    return creatinine_umol / 88.4\n",
    # la chaîne après le return : jamais lue, ce n'est pas une docstring
    "def creatinine_umol_vers_mgdl(creatinine_umol):\n"
    "    return creatinine_umol / 88.4\n"
    '    """Convertit une créatininémie de µmol/L en mg/dL."""\n',
]


def _fonctions(code):
    tree = ast.parse(code)
    return tree, {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}


def check_docstring(student):
    _, fonctions = _fonctions(student.code)
    assert "creatinine_umol_vers_mgdl" in fonctions, \
        "définissez la fonction creatinine_umol_vers_mgdl"
    doc = ast.get_docstring(fonctions["creatinine_umol_vers_mgdl"])
    assert doc and len(doc.split()) >= 3, (
        "la docstring est une chaîne entre triples guillemets, placée en "
        "PREMIÈRE ligne du corps de la fonction, qui dit ce qu'elle fait"
    )
    f = student.function("creatinine_umol_vers_mgdl")
    assert _proche(f(88.4), 1.0), "creatinine_umol_vers_mgdl(88.4) : attendu 1.0"
    assert _proche(f(176.8), 2.0), "creatinine_umol_vers_mgdl(176.8) : attendu 2.0"


# =========================================================================== #
# Exercices notés (exercices-s7.md)
# =========================================================================== #

# --------------------------------------------------------------------------- #
# 1. Le module conversions (notebook, exercice 1)
# --------------------------------------------------------------------------- #

CONVERSIONS_STARTER = """\
\"\"\"Conversions d'unités de biologie médicale.\"\"\"

FACTEUR_GLUCOSE = ...      # 1 g/L de glucose = 5.551 mmol/L
FACTEUR_CREATININE = ...   # 1 mg/dL de créatinine = 88.4 µmol/L


def glycemie_g_vers_mmol(glycemie_g_l):
    \"\"\"Convertit une glycémie de g/L en mmol/L.\"\"\"
    ...


def glycemie_mmol_vers_g(glycemie_mmol_l):
    \"\"\"Convertit une glycémie de mmol/L en g/L.\"\"\"
    ...


def creatinine_umol_vers_mgdl(creatinine_umol):
    \"\"\"Convertit une créatininémie de µmol/L en mg/dL.\"\"\"
    ...


def creatinine_mgdl_vers_umol(creatinine_mgdl):
    \"\"\"Convertit une créatininémie de mg/dL en µmol/L.\"\"\"
    ...
"""

CONVERSIONS_SOLUTION = """\
\"\"\"Conversions d'unités de biologie médicale.\"\"\"

FACTEUR_GLUCOSE = 5.551
FACTEUR_CREATININE = 88.4


def _verifier_positive(valeur):
    \"\"\"Lève ValueError si une concentration est négative.\"\"\"
    if valeur < 0:
        raise ValueError(f"concentration négative : {valeur}")


def glycemie_g_vers_mmol(glycemie_g_l):
    \"\"\"Convertit une glycémie de g/L en mmol/L.\"\"\"
    _verifier_positive(glycemie_g_l)
    return glycemie_g_l * FACTEUR_GLUCOSE


def glycemie_mmol_vers_g(glycemie_mmol_l):
    \"\"\"Convertit une glycémie de mmol/L en g/L.\"\"\"
    _verifier_positive(glycemie_mmol_l)
    return glycemie_mmol_l / FACTEUR_GLUCOSE


def creatinine_umol_vers_mgdl(creatinine_umol):
    \"\"\"Convertit une créatininémie de µmol/L en mg/dL.\"\"\"
    _verifier_positive(creatinine_umol)
    return creatinine_umol / FACTEUR_CREATININE


def creatinine_mgdl_vers_umol(creatinine_mgdl):
    \"\"\"Convertit une créatininémie de mg/dL en µmol/L.\"\"\"
    _verifier_positive(creatinine_mgdl)
    return creatinine_mgdl * FACTEUR_CREATININE
"""

_SANS_VERIF = """\
FACTEUR_GLUCOSE = 5.551
FACTEUR_CREATININE = 88.4


def glycemie_g_vers_mmol(glycemie_g_l):
    return glycemie_g_l * FACTEUR_GLUCOSE


def glycemie_mmol_vers_g(glycemie_mmol_l):
    return glycemie_mmol_l / FACTEUR_GLUCOSE


def creatinine_umol_vers_mgdl(creatinine_umol):
    return creatinine_umol / FACTEUR_CREATININE


def creatinine_mgdl_vers_umol(creatinine_mgdl):
    return creatinine_mgdl * FACTEUR_CREATININE
"""

CONVERSIONS_WRONG = [
    # aucune vérification : -1 est converti sans erreur
    _SANS_VERIF,
    # facteur de la créatinine appliqué dans le mauvais sens
    CONVERSIONS_SOLUTION.replace("return creatinine_umol / FACTEUR_CREATININE",
                                 "return creatinine_umol * FACTEUR_CREATININE"),
    # <= 0 : une concentration nulle est refusée à tort
    CONVERSIONS_SOLUTION.replace("if valeur < 0:", "if valeur <= 0:"),
]

CONVERSIONS_FONCTIONS = ["glycemie_g_vers_mmol", "glycemie_mmol_vers_g",
                         "creatinine_umol_vers_mgdl", "creatinine_mgdl_vers_umol"]


def check_conversions(student):
    assert student.value("FACTEUR_GLUCOSE") == 5.551, "FACTEUR_GLUCOSE : attendu 5.551"
    assert student.value("FACTEUR_CREATININE") == 88.4, "FACTEUR_CREATININE : attendu 88.4"
    g_mmol = student.function("glycemie_g_vers_mmol")
    mmol_g = student.function("glycemie_mmol_vers_g")
    u_mg = student.function("creatinine_umol_vers_mgdl")
    mg_u = student.function("creatinine_mgdl_vers_umol")
    assert _proche(g_mmol(1.0), 5.551), "glycemie_g_vers_mmol(1.0) : attendu 5.551 mmol/L"
    assert _proche(g_mmol(1.26), 6.99426), "glycemie_g_vers_mmol(1.26) : attendu ≈ 6.994 mmol/L"
    assert _proche(mmol_g(7.0), 7.0 / 5.551), "glycemie_mmol_vers_g(7.0) : attendu ≈ 1.261 g/L"
    assert _proche(u_mg(88.4), 1.0), "creatinine_umol_vers_mgdl(88.4) : attendu 1.0 mg/dL"
    assert _proche(u_mg(150), 150 / 88.4), \
        "creatinine_umol_vers_mgdl(150) : attendu ≈ 1.697 mg/dL (on divise par 88.4)"
    assert _proche(mg_u(1.2), 106.08), "creatinine_mgdl_vers_umol(1.2) : attendu 106.08 µmol/L"
    for nom, f in zip(CONVERSIONS_FONCTIONS, (g_mmol, mmol_g, u_mg, mg_u)):
        with student.raises(ValueError):
            f(-1)
        assert f(0) == 0, f"{nom}(0) : une concentration nulle est valide, attendu 0"


# --------------------------------------------------------------------------- #
# 2. Le module scores (notebook, exercice 2) — 2 points
# --------------------------------------------------------------------------- #

SCORES_STARTER = """\
\"\"\"Scores et indices cliniques (exemples pédagogiques).\"\"\"


# Donné (module conversions) : ne pas modifier.
def creatinine_umol_vers_mgdl(creatinine_umol):
    \"\"\"Convertit une créatininémie de µmol/L en mg/dL.\"\"\"
    return creatinine_umol / 88.4


def imc(poids_kg, taille_m):
    \"\"\"Indice de masse corporelle en kg/m².\"\"\"
    # À vous : ValueError si poids_kg <= 0 ou taille_m <= 0
    ...


def clairance_cockcroft_gault(age, poids_kg, creatinine_umol, femme):
    \"\"\"Clairance de la créatinine (Cockcroft-Gault), en mL/min.\"\"\"
    # À vous : ValueError si creatinine_umol <= 0 ; convertissez la
    # créatinine en mg/dL avec creatinine_umol_vers_mgdl
    ...


def qsofa(frequence_respiratoire, pression_systolique, glasgow):
    \"\"\"Score qSOFA (Sepsis-3), entre 0 et 3.\"\"\"
    ...
"""

SCORES_SOLUTION = """\
\"\"\"Scores et indices cliniques (exemples pédagogiques).\"\"\"


def creatinine_umol_vers_mgdl(creatinine_umol):
    \"\"\"Convertit une créatininémie de µmol/L en mg/dL.\"\"\"
    return creatinine_umol / 88.4


def imc(poids_kg, taille_m):
    \"\"\"Indice de masse corporelle en kg/m².\"\"\"
    if poids_kg <= 0 or taille_m <= 0:
        raise ValueError("le poids et la taille doivent être positifs")
    return poids_kg / taille_m ** 2


def clairance_cockcroft_gault(age, poids_kg, creatinine_umol, femme):
    \"\"\"Clairance de la créatinine (Cockcroft-Gault), en mL/min.\"\"\"
    if creatinine_umol <= 0:
        raise ValueError("la créatinine doit être positive")
    creatinine_mgdl = creatinine_umol_vers_mgdl(creatinine_umol)
    clairance = (140 - age) * poids_kg / (72 * creatinine_mgdl)
    if femme:
        clairance *= 0.85
    return clairance


def qsofa(frequence_respiratoire, pression_systolique, glasgow):
    \"\"\"Score qSOFA (Sepsis-3), entre 0 et 3.\"\"\"
    return (int(frequence_respiratoire >= 22)
            + int(pression_systolique <= 100)
            + int(glasgow < 15))
"""

SCORES_WRONG = [
    # le facteur 0,85 oublié chez la femme
    SCORES_SOLUTION.replace("    if femme:\n        clairance *= 0.85\n", ""),
    # FR > 22 : la valeur seuil ne compte plus
    SCORES_SOLUTION.replace("frequence_respiratoire >= 22", "frequence_respiratoire > 22"),
    # pas de ValueError dans imc
    SCORES_SOLUTION.replace(
        "    if poids_kg <= 0 or taille_m <= 0:\n"
        "        raise ValueError(\"le poids et la taille doivent être positifs\")\n", ""),
    # la créatinine en µmol/L utilisée telle quelle
    SCORES_SOLUTION.replace("creatinine_mgdl = creatinine_umol_vers_mgdl(creatinine_umol)",
                            "creatinine_mgdl = creatinine_umol"),
]


def _cg(age, poids, creat_umol, femme):
    cl = (140 - age) * poids / (72 * creat_umol / 88.4)
    return cl * 0.85 if femme else cl


def check_scores(student):
    imc = student.function("imc")
    assert _proche(imc(70, 1.75), 70 / 1.75 ** 2), "imc(70, 1.75) : attendu ≈ 22.86"
    assert _proche(imc(80, 2.0), 20.0), "imc(80, 2.0) : attendu 20.0"
    for args in [(70, 0), (0, 1.7), (70, -1.7)]:
        with student.raises(ValueError):
            imc(*args)
    cg = student.function("clairance_cockcroft_gault")
    for args in [(60, 70, 88.4, False), (60, 70, 88.4, True), (82, 55, 120, True),
                 (45, 90, 70, False)]:
        attendu = _cg(*args)
        obtenu = cg(*args)
        assert _proche(obtenu, attendu, 1e-4), (
            f"clairance_cockcroft_gault{args} : attendu ≈ {attendu:.2f} mL/min, "
            f"obtenu {obtenu!r}"
        )
    with student.raises(ValueError):
        cg(60, 70, 0, False)
    qsofa = student.function("qsofa")
    cas = [((16, 120, 15), 0), ((21, 101, 15), 0), ((22, 120, 15), 1),
           ((16, 100, 15), 1), ((16, 120, 14), 1), ((24, 95, 13), 3)]
    for args, attendu in cas:
        obtenu = qsofa(*args)
        assert obtenu == attendu, \
            f"qsofa{args} : attendu {attendu}, obtenu {obtenu!r} (les seuils comptent : FR ≥ 22, PAS ≤ 100)"


# --------------------------------------------------------------------------- #
# 3. Tester les conversions (notebook, exercice 4) — run_tests + mutants
# --------------------------------------------------------------------------- #

LEVE = '''\
import math


# Donné : l'équivalent de pytest.raises. leve(ValueError, f, -1) vaut True
# si f(-1) lève ValueError.
def leve(exception, fonction, *arguments):
    """True si fonction(*arguments) lève l'exception attendue."""
    try:
        fonction(*arguments)
    except exception:
        return True
    return False
'''

TESTS_CONV_STARTER = LEVE + """

# glycemie_g_vers_mmol, glycemie_mmol_vers_g, creatinine_umol_vers_mgdl et
# creatinine_mgdl_vers_umol sont fournies par le correcteur : testez-les.

def test_glycemie_g_vers_mmol():
    ...


def test_glycemie_mmol_vers_g():
    ...


def test_creatinine_umol_vers_mgdl():
    ...


def test_creatinine_mgdl_vers_umol():
    ...


def test_valeur_negative_refusee():
    ...
"""

TESTS_CONV_SOLUTION = LEVE + """

def test_glycemie_g_vers_mmol():
    assert math.isclose(glycemie_g_vers_mmol(1.0), 5.551)


def test_glycemie_mmol_vers_g():
    assert math.isclose(glycemie_mmol_vers_g(5.551), 1.0)
    assert math.isclose(glycemie_mmol_vers_g(glycemie_g_vers_mmol(0.9)), 0.9)


def test_creatinine_umol_vers_mgdl():
    assert math.isclose(creatinine_umol_vers_mgdl(88.4), 1.0)


def test_creatinine_mgdl_vers_umol():
    assert math.isclose(creatinine_mgdl_vers_umol(1.2), 106.08)


def test_valeur_negative_refusee():
    for conversion in (glycemie_g_vers_mmol, glycemie_mmol_vers_g,
                       creatinine_umol_vers_mgdl, creatinine_mgdl_vers_umol):
        assert leve(ValueError, conversion, -1), conversion.__name__
"""

TESTS_CONV_WRONG = [
    # pas de test des valeurs négatives
    TESTS_CONV_SOLUTION.split("\n\ndef test_valeur_negative_refusee")[0] + "\n",
    # une comparaison exacte de flottants : échoue sur le code correct
    LEVE + "\n\ndef test_glycemie_g_vers_mmol():\n"
           "    assert glycemie_g_vers_mmol(1.26) == 6.99426\n",
    # seulement les valeurs négatives : un facteur faux passe
    LEVE + "\n\ndef test_valeur_negative_refusee():\n"
           "    for conversion in (glycemie_g_vers_mmol, glycemie_mmol_vers_g,\n"
           "                       creatinine_umol_vers_mgdl, creatinine_mgdl_vers_umol):\n"
           "        assert leve(ValueError, conversion, -1)\n",
]

CONVERSIONS_MUTANTS = {
    "un facteur de glucose faux (5.0 au lieu de 5.551)":
        CONVERSIONS_SOLUTION + "\n\ndef glycemie_g_vers_mmol(glycemie_g_l):\n"
                               "    _verifier_positive(glycemie_g_l)\n"
                               "    return glycemie_g_l * 5.0\n",
    "une conversion mmol/L → g/L qui multiplie au lieu de diviser":
        CONVERSIONS_SOLUTION + "\n\ndef glycemie_mmol_vers_g(glycemie_mmol_l):\n"
                               "    _verifier_positive(glycemie_mmol_l)\n"
                               "    return glycemie_mmol_l * FACTEUR_GLUCOSE\n",
    "creatinine_mgdl_vers_umol accepte une valeur négative":
        CONVERSIONS_SOLUTION + "\n\ndef creatinine_mgdl_vers_umol(creatinine_mgdl):\n"
                               "    return creatinine_mgdl * FACTEUR_CREATININE\n",
}


def check_tests_conversions(student):
    _verifier_tests(student, CONVERSIONS_SOLUTION, CONVERSIONS_MUTANTS)


# --------------------------------------------------------------------------- #
# 4. Tester les scores, valeurs seuils comprises (notebook, exercice 5) — 2 pts
# --------------------------------------------------------------------------- #

TESTS_SCORES_STARTER = LEVE + """

# imc, clairance_cockcroft_gault et qsofa sont fournies par le correcteur.

def test_imc():
    ...


def test_imc_invalide():
    ...


def test_clairance_cockcroft_gault():
    ...


def test_qsofa():
    # une table de cas (fr, pas, glasgow, attendu), parcourue avec for
    cas = [
        ...
    ]
"""

TESTS_SCORES_SOLUTION = LEVE + """

def test_imc():
    assert math.isclose(imc(80, 2.0), 20.0)
    assert math.isclose(imc(70, 1.75), 22.857, abs_tol=1e-3)


def test_imc_invalide():
    for poids, taille in [(70, 0), (70, -1.7), (0, 1.7)]:
        assert leve(ValueError, imc, poids, taille), (poids, taille)


def test_clairance_cockcroft_gault():
    # homme de 60 ans, 70 kg, créatinine 88.4 µmol/L (1 mg/dL) : 80 * 70 / 72
    homme = clairance_cockcroft_gault(60, 70, 88.4, femme=False)
    femme = clairance_cockcroft_gault(60, 70, 88.4, femme=True)
    assert math.isclose(homme, 77.78, abs_tol=0.01)
    assert math.isclose(femme, 77.78 * 0.85, abs_tol=0.01)


def test_qsofa():
    cas = [
        (16, 120, 15, 0),
        (21, 101, 15, 0),     # juste sous les seuils
        (22, 120, 15, 1),     # FR au seuil
        (16, 100, 15, 1),     # PAS au seuil
        (16, 120, 14, 1),
        (24, 95, 13, 3),
    ]
    for fr, pas, glasgow, attendu in cas:
        assert qsofa(fr, pas, glasgow) == attendu, (fr, pas, glasgow)
"""

TESTS_SCORES_WRONG = [
    # qSOFA testé loin des seuils : > 22 et < 100 passent
    TESTS_SCORES_SOLUTION.replace("        (22, 120, 15, 1),     # FR au seuil\n", "")
                         .replace("        (16, 100, 15, 1),     # PAS au seuil\n", ""),
    # la clairance testée chez l'homme seulement
    TESTS_SCORES_SOLUTION.replace(
        "    assert math.isclose(femme, 77.78 * 0.85, abs_tol=0.01)\n", ""),
    # pas de test des entrées invalides
    TESTS_SCORES_SOLUTION.replace(
        "    for poids, taille in [(70, 0), (70, -1.7), (0, 1.7)]:\n"
        "        assert leve(ValueError, imc, poids, taille), (poids, taille)\n",
        "    pass\n"),
]


def _mutant(old, new):
    assert old in SCORES_SOLUTION, old
    return SCORES_SOLUTION.replace(old, new)


SCORES_MUTANTS = {
    "un IMC divisé par la taille au lieu de son carré":
        _mutant("return poids_kg / taille_m ** 2", "return poids_kg / taille_m"),
    "un IMC qui accepte une taille nulle ou négative":
        _mutant("    if poids_kg <= 0 or taille_m <= 0:\n"
                "        raise ValueError(\"le poids et la taille doivent être positifs\")\n"
                "    return poids_kg / taille_m ** 2",
                "    if taille_m == 0:\n        return 0.0\n"
                "    return poids_kg / taille_m ** 2"),
    "une clairance sans le facteur 0,85 chez la femme":
        _mutant("    if femme:\n        clairance *= 0.85\n", ""),
    "un qSOFA écrit avec FR > 22 au lieu de >= 22":
        _mutant("frequence_respiratoire >= 22", "frequence_respiratoire > 22"),
    "un qSOFA écrit avec PAS < 100 au lieu de <= 100":
        _mutant("pression_systolique <= 100", "pression_systolique < 100"),
}


def check_tests_scores(student):
    _verifier_tests(student, SCORES_SOLUTION, SCORES_MUTANTS)


# --------------------------------------------------------------------------- #
# 5. Trouvez le bug : classer la tension (notebook, exercice 6)
# --------------------------------------------------------------------------- #

TENSION_STARTER = '''\
def classer_tension(systolique, diastolique):
    """Catégorie ESC/ESH 2018 d'une mesure de pression artérielle en mmHg.

    La mesure est classée dans la plus haute des deux catégories
    (systolique ou diastolique).
    """
    if systolique > 180 or diastolique >= 110:
        return "HTA grade 3"
    if systolique >= 160 or diastolique >= 100:
        return "HTA grade 2"
    if systolique >= 140 and diastolique >= 90:
        return "HTA grade 1"
    if systolique >= 130 or diastolique >= 85:
        return "normale haute"
    if systolique >= 120 or diastolique >= 80:
        return "normale"
    return "optimale"
'''

TENSION_SOLUTION = (TENSION_STARTER.replace("systolique > 180", "systolique >= 180")
                    .replace("140 and diastolique", "140 or diastolique"))

TENSION_WRONG = [
    TENSION_STARTER,
    TENSION_STARTER.replace("systolique > 180", "systolique >= 180"),
    TENSION_STARTER.replace("140 and diastolique", "140 or diastolique"),
]

TENSION_CAS = [
    ((115, 75), "optimale"),
    ((125, 78), "normale"),
    ((118, 82), "normale"),
    ((135, 80), "normale haute"),
    ((145, 85), "HTA grade 1"),
    ((130, 95), "HTA grade 1"),
    ((150, 70), "HTA grade 1"),
    ((165, 95), "HTA grade 2"),
    ((180, 70), "HTA grade 3"),
    ((150, 112), "HTA grade 3"),
    ((179, 109), "HTA grade 2"),
]


def check_tension(student):
    classer = student.function("classer_tension")
    for (sys_, dia), attendu in TENSION_CAS:
        obtenu = classer(sys_, dia)
        assert obtenu == attendu, \
            f"classer_tension({sys_}, {dia}) : attendu {attendu!r}, obtenu {obtenu!r}"


# --------------------------------------------------------------------------- #
# 6. Remettre un fichier aux normes PEP 8 (notebook, exercice 7)
# --------------------------------------------------------------------------- #

MAUVAIS_CODE = """\
import os, sys
import math
def CalculIMC(Poids,Taille) :
  l=Poids/(Taille*Taille)
  if l == None : return None
  return l
def Categorie( imc ):
  if imc<18.5: return 'insuffisance ponderale'
  elif imc<25: return "corpulence normale"
  elif imc<30 : return 'surpoids'
  else : return \"obesite\"
"""

PROPRE_SOLUTION = '''\
"""Indice de masse corporelle et catégories de l'OMS."""


def calculer_imc(poids_kg, taille_m):
    """Renvoie l'IMC en kg/m² d'un poids en kg et d'une taille en m."""
    return poids_kg / taille_m ** 2


def categorie_imc(imc):
    """Renvoie la catégorie OMS correspondant à un IMC."""
    if imc < 18.5:
        return "insuffisance ponderale"
    if imc < 25:
        return "corpulence normale"
    if imc < 30:
        return "surpoids"
    return "obesite"
'''

_SANS_DOCSTRINGS = "\n".join(
    line for line in PROPRE_SOLUTION.splitlines() if '"""' not in line
).lstrip("\n") + "\n"

PROPRE_WRONG = [
    # le fichier d'origine
    MAUVAIS_CODE,
    # bien nommé et bien indenté, mais sans aucune docstring
    _SANS_DOCSTRINGS,
    # les imports inutiles gardés
    PROPRE_SOLUTION.replace('"""\n\n\ndef calculer_imc',
                            '"""\nimport os, sys\nimport math\n\n\ndef calculer_imc', 1),
    # indentation à 2 espaces
    PROPRE_SOLUTION.replace("    ", "  "),
    # une instruction sur la ligne du if
    PROPRE_SOLUTION.replace('    if imc < 18.5:\n        return "insuffisance ponderale"',
                            '    if imc < 18.5: return "insuffisance ponderale"'),
    # le else d'origine gardé sur une ligne
    PROPRE_SOLUTION.replace('    return "obesite"', '    else: return "obesite"'),
]

SNAKE = re.compile(r"^[a-z_][a-z0-9_]*$")


def _verifier_pep8(code):
    tree = ast.parse(code)
    lignes = code.splitlines()
    assert ast.get_docstring(tree), \
        "il manque la docstring de module : une chaîne entre triples guillemets en tête du fichier"
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            assert False, (
                f"ligne {node.lineno} : import inutile, ce fichier n'importe rien "
                "(pylint : unused-import)"
            )
        if isinstance(node, ast.FunctionDef):
            assert SNAKE.match(node.name), \
                f"ligne {node.lineno} : le nom de fonction {node.name!r} n'est pas en snake_case"
            for arg in node.args.args:
                assert SNAKE.match(arg.arg), \
                    f"ligne {node.lineno} : l'argument {arg.arg!r} n'est pas en snake_case"
            assert ast.get_docstring(node), \
                f"la fonction {node.name} n'a pas de docstring"
        if isinstance(node, ast.Compare):
            for op, right in zip(node.ops, node.comparators):
                if isinstance(op, (ast.Eq, ast.NotEq)) and isinstance(right, ast.Constant) \
                        and right.value is None:
                    assert False, f"ligne {node.lineno} : on compare à None avec is, pas =="
        if isinstance(node, ast.stmt):
            assert node.col_offset % 4 == 0, \
                f"ligne {node.lineno} : l'indentation se fait par 4 espaces"
        if isinstance(node, (ast.If, ast.For, ast.While, ast.FunctionDef, ast.With)):
            assert node.body[0].lineno > node.lineno, \
                f"ligne {node.lineno} : une instruction par ligne, passez à la ligne après les deux-points"
        if isinstance(node, ast.If) and node.orelse:
            suite = node.orelse[0]
            assert not lignes[suite.lineno - 1].lstrip().startswith("else"), \
                f"ligne {suite.lineno} : une instruction par ligne, passez à la ligne après else:"
        if isinstance(node, ast.Name):
            assert node.id not in ("l", "O", "I"), \
                f"ligne {node.lineno} : le nom {node.id!r} se confond avec 1 ou 0"
    for i, line in enumerate(code.splitlines(), start=1):
        assert "\t" not in line, f"ligne {i} : une tabulation, utilisez des espaces"
        assert len(line) <= 79, f"ligne {i} : {len(line)} caractères, la PEP 8 en autorise 79"
    fonctions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    for avant, apres in zip(fonctions, fonctions[1:]):
        vides = lignes[avant.end_lineno:apres.lineno - 1]
        assert len(vides) >= 2 and all(not v.strip() for v in vides[-2:]), \
            f"deux lignes vides avant la fonction {apres.name} (ligne {apres.lineno})"


def check_imc_propre(student):
    _verifier_pep8(student.code)
    calculer_imc = student.function("calculer_imc")
    categorie_imc = student.function("categorie_imc")
    assert _proche(calculer_imc(70, 1.75), 70 / 1.75 ** 2), \
        "calculer_imc(70, 1.75) : attendu ≈ 22.86, le même résultat que CalculIMC"
    assert _proche(calculer_imc(95, 1.68), 95 / 1.68 ** 2), "calculer_imc(95, 1.68) : attendu ≈ 33.66"
    attendu = {17: "insuffisance ponderale", 18.5: "corpulence normale",
               24.9: "corpulence normale", 25: "surpoids", 29.9: "surpoids",
               30: "obesite", 41.2: "obesite"}
    for valeur, categorie in attendu.items():
        obtenu = categorie_imc(valeur)
        assert obtenu == categorie, (
            f"categorie_imc({valeur}) : attendu {categorie!r}, obtenu {obtenu!r} "
            "(gardez exactement les chaînes du code d'origine)"
        )


# --------------------------------------------------------------------------- #
# 7. Nommer selon la PEP 8 — kind choice
# --------------------------------------------------------------------------- #

NOM_CHOICES = ["calculer_clairance", "CalculerClairance", "calculerClairance",
               "CALCULER_CLAIRANCE"]


def check_nom_pep8(answer):
    assert answer == "calculer_clairance", (
        "une fonction s'écrit en minuscules avec des tirets bas (snake_case) ; "
        "MotsEnCapitales est pour les classes, MAJUSCULES pour les constantes"
    )


# --------------------------------------------------------------------------- #
# 8. Lire un rapport pytest (notebook, « Lire du code 2 ») — kind text
# --------------------------------------------------------------------------- #

def check_rapport_pytest(answer):
    nombres = [int(n) for n in re.findall(r"\d+", answer)]
    assert len(nombres) == 3, "répondez par trois nombres : collectés, réussis, en échec"
    assert nombres[0] == 2, (
        "pytest ne collecte que les fonctions dont le nom commence par test : "
        "verifier_soustraction est ignorée"
    )
    assert nombres == [2, 1, 1], (
        "0.1 + 0.2 vaut 0.30000000000000004 : test_flottants échoue, "
        "test_addition réussit"
    )


class Env:
    def __init__(self):
        pass

    def exercises(self):
        return [
            # ---- entraînement, dans l'ordre des leçons
            Exercise(
                key="main-guard", title="Le bloc if __name__ == \"__main__\"", points=0,
                starter=MAIN_STARTER, examples=["imc(80, 2.0) == 20.0",
                                                "à l'import : rien ne s'affiche"],
                check=check_main_guard, solution=MAIN_SOLUTION, wrong=MAIN_WRONG,
            ),
            Exercise(
                key="pip-editable", kind="choice", points=0,
                title="Quelle commande installe medcalc pour qu'une modification "
                      "de scores.py soit prise en compte sans réinstaller ?",
                choices=EDITABLE_CHOICES, check=check_pip_editable,
                solution="pip install -e .", wrong=["pip install .", "pip install medcalc.py"],
            ),
            Exercise(
                key="premier-test", title="Un premier test : test_imc", points=0,
                starter=PREMIER_TEST_STARTER, examples=["assert imc(80, 2.0) == 20"],
                check=check_premier_test, solution=PREMIER_TEST_SOLUTION,
                wrong=PREMIER_TEST_WRONG,
            ),
            Exercise(
                key="flottants", kind="text", points=0,
                title="Qu'affiche print(0.1 + 0.2 == 0.3) ?",
                check=check_flottants, solution="False", wrong=["True", "0.3"],
            ),
            Exercise(
                key="mise-en-forme", kind="choice", points=0,
                title="Laquelle de ces lignes respecte la PEP 8 ?",
                choices=FORME_CHOICES, check=check_mise_en_forme,
                solution="if glycemie is None:",
                wrong=["if glycemie == None :", "if glycemie==None:"],
            ),
            Exercise(
                key="docstring", title="Une docstring pour creatinine_umol_vers_mgdl", points=0,
                starter=DOCSTRING_STARTER,
                examples=["creatinine_umol_vers_mgdl(88.4) == 1.0"],
                check=check_docstring, solution=DOCSTRING_SOLUTION, wrong=DOCSTRING_WRONG,
            ),
            # ---- exercices notés (exercices-s7.md)
            Exercise(
                key="conversions", title="Le module conversions", points=1,
                starter=CONVERSIONS_STARTER,
                examples=["glycemie_g_vers_mmol(1.0) == 5.551",
                          "creatinine_umol_vers_mgdl(88.4) == 1.0",
                          "glycemie_g_vers_mmol(-1)  # ValueError"],
                check=check_conversions, solution=CONVERSIONS_SOLUTION, wrong=CONVERSIONS_WRONG,
            ),
            Exercise(
                key="scores", title="Le module scores : IMC, Cockcroft-Gault, qSOFA", points=2,
                starter=SCORES_STARTER,
                examples=["clairance_cockcroft_gault(60, 70, 88.4, False)  # ≈ 77.78",
                          "qsofa(24, 95, 13) == 3",
                          "imc(70, 0)  # ValueError"],
                check=check_scores, solution=SCORES_SOLUTION, wrong=SCORES_WRONG,
            ),
            Exercise(
                key="tests-conversions", title="Tester les conversions", points=1,
                starter=TESTS_CONV_STARTER,
                examples=["assert math.isclose(glycemie_g_vers_mmol(1.0), 5.551)",
                          "assert leve(ValueError, glycemie_g_vers_mmol, -1)"],
                check=check_tests_conversions, solution=TESTS_CONV_SOLUTION,
                wrong=TESTS_CONV_WRONG,
            ),
            Exercise(
                key="tests-scores", title="Tester les scores, valeurs seuils comprises",
                points=2, starter=TESTS_SCORES_STARTER,
                examples=["assert qsofa(22, 120, 15) == 1"],
                check=check_tests_scores, solution=TESTS_SCORES_SOLUTION,
                wrong=TESTS_SCORES_WRONG,
            ),
            Exercise(
                key="tension", title="Trouvez les deux bugs de classer_tension", points=1,
                starter=TENSION_STARTER,
                examples=['classer_tension(180, 70) == "HTA grade 3"'],
                check=check_tension, solution=TENSION_SOLUTION, wrong=TENSION_WRONG,
            ),
            Exercise(
                key="imc-propre", title="Remettre un fichier aux normes PEP 8", points=1,
                starter=MAUVAIS_CODE,
                examples=['categorie_imc(25) == "surpoids"'],
                check=check_imc_propre, solution=PROPRE_SOLUTION, wrong=PROPRE_WRONG,
            ),
            Exercise(
                key="nom-pep8", kind="choice", points=1,
                title="Selon la PEP 8, quel nom donner à une fonction qui calcule "
                      "la clairance de la créatinine ?",
                choices=NOM_CHOICES, check=check_nom_pep8, solution="calculer_clairance",
                wrong=["CalculerClairance", "calculerClairance", "CALCULER_CLAIRANCE"],
            ),
            Exercise(
                key="rapport-pytest", kind="text", points=1,
                title="Combien de tests pytest collecte-t-il, combien réussissent, "
                      "combien échouent ?",
                check=check_rapport_pytest, solution="2 1 1",
                wrong=["3 1 2", "2 2 0", "3 2 1"],
            ),
        ]
