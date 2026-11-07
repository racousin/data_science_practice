"""« Python pour la médecine », séance 4 — Objets et modules : l'ensemble d'exercices (exercise_v1).

Source : le notebook de la séance (`courseware/tools/notebooks/pym_s4.py`,
exercices 1 à 8 et les deux items « Lire du code ») et l'exercice `patient` de
l'ensemble de référence `tests-dummy/catalog/python_basics_exercises/env.py`.
Chaque paire « squelette / solution » du notebook devient un `Exercise` : le
squelette est `starter`, la solution `solution`, la cellule d'assertions
`check`, et des erreurs de débutant réalistes `wrong` (l'auto-test de
l'ExercisePod exige que chaque `solution` passe et que chaque `wrong` échoue).

Ordre : d'abord les exercices d'entraînement (points=0) dans l'ordre où les
leçons les intègrent, puis les exercices notés de la page « Exercices —
Modéliser un patient » (`exercices-s4.md`).

Les objets créés par le code de l'étudiant reviennent comme des proxys : on lit
leurs attributs et on appelle leurs méthodes, jamais d'opérateur sur un proxy.
Les méthodes spéciales s'appellent explicitement (`p.call("__str__")`,
`p.call("__lt__", q)`, `student.eq(a, b)`), et une propriété se modifie par
`p.call("__setattr__", "nom", valeur)`, qui passe par le setter de l'étudiant.
Les dates (`date`, `datetime`) passent dans les deux sens.
"""
from __future__ import annotations

import ast
import math
from datetime import date, datetime

from exercisekit import Exercise


def _nombre(valeur, appel):
    """Le résultat d'un appel doit être un nombre (pas None, pas une chaîne)."""
    assert valeur is not None, f"{appel} ne renvoie rien : manque-t-il `return` ?"
    assert isinstance(valeur, (int, float)) and not isinstance(valeur, bool), \
        f"{appel} doit renvoyer un nombre, obtenu {valeur!r}"
    return valeur


def _proche(valeur, attendu, appel, tol=1e-6):
    _nombre(valeur, appel)
    assert math.isclose(valeur, attendu, rel_tol=tol, abs_tol=tol), \
        f"{appel} : attendu ≈ {attendu}, obtenu {valeur!r}"


def _egal(valeur, attendu, appel):
    assert valeur == attendu, f"{appel} : attendu {attendu!r}, obtenu {valeur!r}"


def _doit_lever(student, appel, fonction, *args, pourquoi=""):
    """`fonction(*args)` doit lever ValueError dans le code de l'étudiant. Sans
    exception, le message dit en français quel appel aurait dû être refusé ; une
    autre exception remonte telle quelle (son type et sa ligne sont montrés)."""
    try:
        with student.raises(ValueError):
            fonction(*args)
    except AssertionError:
        raise AssertionError(f"{appel} doit lever ValueError{pourquoi}") from None


def _classe(code, nom):
    """Le nœud `class <nom>` du code de l'étudiant (pour vérifier l'héritage)."""
    for noeud in ast.walk(ast.parse(code)):
        if isinstance(noeud, ast.ClassDef) and noeud.name == nom:
            return noeud
    raise AssertionError(f"votre code ne définit pas la classe {nom}")


def _herite_de(code, fille, mere):
    bases = [b.id for b in _classe(code, fille).bases if isinstance(b, ast.Name)]
    assert mere in bases, \
        f"{fille} doit hériter de {mere} : class {fille}({mere}):"


def _appelle_super(code, classe):
    noeud = _classe(code, classe)
    for n in ast.walk(noeud):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "super":
            return
    raise AssertionError(f"{classe} doit réutiliser sa classe mère avec super()")


# =========================================================================== #
# Entraînement (points=0), dans l'ordre des leçons
# =========================================================================== #

# --------------------------------------------------------------------------- #
# P1. Une classe Temperature (leçon « Classes et objets »)
# --------------------------------------------------------------------------- #

TEMPERATURE_STARTER = """\
class Temperature:
    def __init__(self, celsius):
        ...

    def fahrenheit(self):
        # °F = °C × 9 / 5 + 32
        ...

    def est_fievre(self):
        # True à partir de 38.0 °C
        ...
"""

TEMPERATURE_SOLUTION = """\
class Temperature:
    def __init__(self, celsius):
        self.celsius = celsius

    def fahrenheit(self):
        return self.celsius * 9 / 5 + 32

    def est_fievre(self):
        return self.celsius >= 38.0
"""

TEMPERATURE_WRONG = [
    # self oublié : celsius n'existe pas dans la méthode
    TEMPERATURE_SOLUTION.replace("return self.celsius * 9 / 5 + 32",
                                 "return celsius * 9 / 5 + 32"),
    # > au lieu de >= : 38,0 °C est déjà de la fièvre
    TEMPERATURE_SOLUTION.replace("self.celsius >= 38.0", "self.celsius > 38.0"),
]


def check_temperature(student):
    Temperature = student.cls("Temperature")
    for c, f, fievre in [(38.6, 101.48, True), (37.0, 98.6, False), (38.0, 100.4, True)]:
        t = Temperature(c)
        _egal(t.celsius, c, f"Temperature({c}).celsius")
        _proche(t.fahrenheit(), f, f"Temperature({c}).fahrenheit()")
        obtenu = t.est_fievre()
        assert obtenu is fievre, f"Temperature({c}).est_fievre() : attendu {fievre}, obtenu {obtenu!r}"


# --------------------------------------------------------------------------- #
# P2. Lire du code : attributs de classe et d'instance — kind text
# --------------------------------------------------------------------------- #

def check_lire_attributs(answer: str):
    mots = answer.replace(",", " ").split()
    assert mots[:3] == ["Cardiologie", "Réanimation", "Cardiologie"], (
        "première ligne : b.service = ... crée un attribut propre à b ; a et la classe "
        "gardent « Cardiologie »"
    )
    assert mots[3:] == ["2", "2", "14"], (
        "seconde ligne : Lit.nb_lits += 1 modifie l'attribut de classe, partagé par "
        "tous les lits (a.nb_lits le lit aussi)"
    )


# --------------------------------------------------------------------------- #
# P3. Une propriété : la saturation en oxygène (leçon « Encapsulation… »)
# --------------------------------------------------------------------------- #

SATURATION_STARTER = """\
class Saturation:
    def __init__(self, valeur):
        self.valeur = valeur          # passe par le setter

    @property
    def valeur(self):
        ...

    @valeur.setter
    def valeur(self, v):
        # ValueError si v n'est pas entre 0 et 100 (%) ; sinon self._valeur = v
        ...
"""

SATURATION_SOLUTION = """\
class Saturation:
    def __init__(self, valeur):
        self.valeur = valeur

    @property
    def valeur(self):
        return self._valeur

    @valeur.setter
    def valeur(self, v):
        if not 0 <= v <= 100:
            raise ValueError(f"saturation impossible : {v} %")
        self._valeur = v
"""

SATURATION_WRONG = [
    # le constructeur contourne le setter
    SATURATION_SOLUTION.replace("        self.valeur = valeur\n", "        self._valeur = valeur\n", 1),
    # la borne haute oubliée
    SATURATION_SOLUTION.replace("if not 0 <= v <= 100:", "if v < 0:"),
]


def check_saturation(student):
    Saturation = student.cls("Saturation")
    s = Saturation(97)
    _egal(s.valeur, 97, "Saturation(97).valeur")
    s.call("__setattr__", "valeur", 92)
    _egal(s.valeur, 92, "après s.valeur = 92, s.valeur")
    _egal(s._valeur, 92, "après s.valeur = 92, l'attribut interne s._valeur")
    for mauvais in (105, -1):
        _doit_lever(student, f"s.valeur = {mauvais}", s.call, "__setattr__", "valeur", mauvais,
                    pourquoi=" (une saturation est entre 0 et 100 %)")
    _egal(s.valeur, 92, "après un refus, s.valeur ne doit pas changer")
    _doit_lever(student, "Saturation(120)", Saturation, 120,
                pourquoi=" : le constructeur doit passer par le setter (self.valeur = valeur)")


# --------------------------------------------------------------------------- #
# P4. Lire du code : égalité, identité et mutabilité — kind text
# --------------------------------------------------------------------------- #

def check_lire_egalite(answer: str):
    mots = answer.replace(",", " ").split()
    assert len(mots) == 4, "print affiche quatre valeurs séparées par des espaces"
    assert mots[0] == "False", \
        "sans __eq__, == compare les identifiants : t1 et t2 sont deux objets distincts"
    assert mots[1] == "True", "t3 = t1 ne copie pas l'objet : t1 is t3"
    assert mots[2:] == ["39.2", "38.5"], \
        "modifier t3.celsius modifie t1 (le même objet) ; t2 garde 38.5"


# --------------------------------------------------------------------------- #
# P5. Une classe fille : Medecin hérite de Soignant (leçon « Héritage »)
# --------------------------------------------------------------------------- #

MEDECIN_STARTER = """\
class Soignant:
    def __init__(self, nom):
        self.nom = nom

    def presentation(self):
        return f"Je suis {self.nom}"


# À vous : Medecin hérite de Soignant, ajoute specialite, et redéfinit
# presentation() en réutilisant celle de Soignant avec super()
class Medecin:
    ...
"""

MEDECIN_SOLUTION = """\
class Soignant:
    def __init__(self, nom):
        self.nom = nom

    def presentation(self):
        return f"Je suis {self.nom}"


class Medecin(Soignant):
    def __init__(self, nom, specialite):
        super().__init__(nom)
        self.specialite = specialite

    def presentation(self):
        return f"{super().presentation()}, médecin ({self.specialite})"
"""

MEDECIN_WRONG = [
    # pas d'héritage : tout est recopié
    MEDECIN_SOLUTION.replace("class Medecin(Soignant):", "class Medecin:")
    .replace("        super().__init__(nom)\n", "        self.nom = nom\n")
    .replace("{super().presentation()}", "Je suis {self.nom}"),
    # super().__init__ oublié : self.nom n'existe pas
    MEDECIN_SOLUTION.replace("        super().__init__(nom)\n", ""),
]


def check_medecin(student):
    _herite_de(student.code, "Medecin", "Soignant")
    Soignant = student.cls("Soignant")
    Medecin = student.cls("Medecin")
    _egal(Soignant("Durand").presentation(), "Je suis Durand",
          'Soignant("Durand").presentation()')
    for nom, spe in [("Dr Martin", "cardiologie"), ("Dr Nguyen", "pédiatrie")]:
        m = Medecin(nom, spe)
        _egal(m.nom, nom, f"Medecin({nom!r}, {spe!r}).nom (super().__init__ ?)")
        _egal(m.presentation(), f"Je suis {nom}, médecin ({spe})",
              f"Medecin({nom!r}, {spe!r}).presentation()")


# --------------------------------------------------------------------------- #
# P6. Lire du code : polymorphisme et isinstance — kind text
# --------------------------------------------------------------------------- #

def check_lire_polymorphisme(answer: str):
    mots = answer.replace(",", " ").split()
    assert len(mots) == 3, "print affiche trois booléens séparés par des espaces"
    assert mots[0] == "True", "un examen biologique est aussi un Examen"
    assert mots[1] == "False", "un examen biologique n'est pas un examen d'imagerie"
    assert mots[2] == "False", "la mère n'est pas une sous-classe de sa fille"


# --------------------------------------------------------------------------- #
# P7. Importer : ce qui n'est pas importé n'existe pas — kind choice
# --------------------------------------------------------------------------- #

IMPORT_CHOICES = ["2", "NameError", "ImportError", "None"]


def check_import(answer: str):
    assert answer == "NameError", \
        "from statistics import mean n'importe que mean : median n'est pas défini"


# --------------------------------------------------------------------------- #
# P8. La bibliothèque standard : statistics (leçon « Modules et imports »)
# --------------------------------------------------------------------------- #

STATS_STARTER = """\
import statistics


def resume_glycemies(valeurs):
    # {"moyenne": ..., "mediane": ..., "ecart_type": ...}
    # moyenne et écart-type (stdev) arrondis à 2 décimales
    ...
"""

STATS_SOLUTION = """\
import statistics


def resume_glycemies(valeurs):
    return {
        "moyenne": round(statistics.mean(valeurs), 2),
        "mediane": statistics.median(valeurs),
        "ecart_type": round(statistics.stdev(valeurs), 2),
    }
"""

STATS_WRONG = [
    # écart-type de la population (pstdev) au lieu de l'échantillon (stdev)
    STATS_SOLUTION.replace("statistics.stdev", "statistics.pstdev"),
    # import oublié
    STATS_SOLUTION.replace("import statistics\n", ""),
]


def check_stats(student):
    resume = student.function("resume_glycemies")
    for valeurs, attendu in [
        ([5.4, 6.1, 7.8, 5.9], {"moyenne": 6.3, "mediane": 6.0, "ecart_type": 1.04}),
        ([4.8, 5.2, 6.6], {"moyenne": 5.53, "mediane": 5.2, "ecart_type": 0.95}),
        ([7.1, 7.1, 9.3, 5.0, 6.2], {"moyenne": 6.94, "mediane": 7.1, "ecart_type": 1.58}),
    ]:
        obtenu = resume(valeurs)
        assert isinstance(obtenu, dict), \
            f"resume_glycemies({valeurs}) doit renvoyer un dictionnaire, obtenu {obtenu!r}"
        for cle, valeur in attendu.items():
            assert cle in obtenu, f"resume_glycemies({valeurs}) : la clé {cle!r} manque"
            _proche(obtenu[cle], valeur, f"resume_glycemies({valeurs})[{cle!r}]", tol=1e-9)


# =========================================================================== #
# Exercices notés (page « Exercices — Modéliser un patient »)
# =========================================================================== #

# --------------------------------------------------------------------------- #
# 1. La classe Patient (notebook, exercice 1)
# --------------------------------------------------------------------------- #

PATIENT_STARTER = """\
from datetime import date


class Patient:
    def __init__(self, nom, date_naissance, poids_kg, taille_m):
        ...

    def imc(self):
        # poids / taille², arrondi à 1 décimale
        ...
"""

PATIENT_SOLUTION = """\
from datetime import date


class Patient:
    def __init__(self, nom, date_naissance, poids_kg, taille_m):
        self.nom = nom
        self.date_naissance = date_naissance
        self.poids_kg = poids_kg
        self.taille_m = taille_m

    def imc(self):
        return round(self.poids_kg / self.taille_m ** 2, 1)
"""

PATIENT_WRONG = [
    # les attributs ne sont pas enregistrés sur l'objet
    PATIENT_SOLUTION.replace("        self.nom = nom\n", "        nom = nom\n"),
    # imc() sans arrondi
    PATIENT_SOLUTION.replace("return round(self.poids_kg / self.taille_m ** 2, 1)",
                             "return self.poids_kg / self.taille_m ** 2"),
]


def check_patient(student):
    Patient = student.cls("Patient")
    p1 = Patient("Durand", date(1958, 3, 14), 72, 1.80)
    p2 = Patient("Martin", date(1990, 11, 2), 58, 1.64)
    _egal(p1.nom, "Durand", "Patient(\"Durand\", ...).nom")
    _egal(p1.date_naissance, date(1958, 3, 14), "p1.date_naissance")
    _egal(p2.poids_kg, 58, "Patient(\"Martin\", ..., 58, 1.64).poids_kg")
    _egal(p2.taille_m, 1.64, "Patient(\"Martin\", ..., 58, 1.64).taille_m")
    _egal(p1.imc(), 22.2, "Durand, 72 kg et 1,80 m : p1.imc()")
    _egal(p2.imc(), 21.6, "Martin, 58 kg et 1,64 m : p2.imc()")
    p3 = Patient("Leroy", date(1971, 6, 30), 95, 1.68)
    _egal(p3.imc(), 33.7, "Leroy, 95 kg et 1,68 m : imc()")
    _egal(p1.imc(), 22.2, "créer d'autres patients ne doit pas changer p1.imc()")


# --------------------------------------------------------------------------- #
# 2. Trouvez l'erreur : la classe Perfusion (notebook, exercice 2)
# --------------------------------------------------------------------------- #

PERFUSION_STARTER = """\
# Corrigez les deux erreurs
class Perfusion:
    def __init__(self, volume_ml, duree_h):
        self.volume_ml = volume_ml
        duree_h = duree_h

    def debit(volume_ml, duree_h):
        return volume_ml / duree_h
"""

PERFUSION_SOLUTION = """\
class Perfusion:
    def __init__(self, volume_ml, duree_h):
        self.volume_ml = volume_ml
        self.duree_h = duree_h

    def debit(self):
        return self.volume_ml / self.duree_h
"""

PERFUSION_WRONG = [
    # le code de départ
    PERFUSION_STARTER,
    # seule la méthode est corrigée : duree_h n'est toujours pas un attribut
    PERFUSION_STARTER.replace("    def debit(volume_ml, duree_h):\n        return volume_ml / duree_h\n",
                              "    def debit(self):\n        return self.volume_ml / self.duree_h\n"),
    # seul le constructeur est corrigé
    PERFUSION_STARTER.replace("        duree_h = duree_h", "        self.duree_h = duree_h"),
]


def check_perfusion(student):
    Perfusion = student.cls("Perfusion")
    perf = Perfusion(1000, 8)
    _egal(perf.duree_h, 8, "Perfusion(1000, 8).duree_h (la durée doit être un attribut)")
    for (v, d), attendu in [((1000, 8), 125.0), ((500, 4), 125.0), ((250, 0.5), 500.0)]:
        _proche(Perfusion(v, d).debit(), attendu, f"Perfusion({v}, {d}).debit()")


# --------------------------------------------------------------------------- #
# 3. Un âge calculé et un poids protégé (notebook, exercice 3) — 2 points
# --------------------------------------------------------------------------- #

AGE_STARTER = """\
from datetime import date


class Patient:
    def __init__(self, nom, date_naissance, poids_kg, taille_m):
        self.nom = nom
        self.date_naissance = date_naissance
        self.poids_kg = poids_kg      # passe par le setter
        self.taille_m = taille_m

    def imc(self):
        return round(self.poids_kg / self.taille_m ** 2, 1)

    def age_au(self, date_ref):
        # l'âge en années révolues à la date date_ref
        ...

    @property
    def age(self):
        ...

    @property
    def poids_kg(self):
        ...

    @poids_kg.setter
    def poids_kg(self, valeur):
        # ValueError si valeur <= 0, sinon self._poids_kg = valeur
        ...
"""

AGE_SOLUTION = """\
from datetime import date


class Patient:
    def __init__(self, nom, date_naissance, poids_kg, taille_m):
        self.nom = nom
        self.date_naissance = date_naissance
        self.poids_kg = poids_kg
        self.taille_m = taille_m

    def imc(self):
        return round(self.poids_kg / self.taille_m ** 2, 1)

    def age_au(self, date_ref):
        n = self.date_naissance
        pas_encore = (date_ref.month, date_ref.day) < (n.month, n.day)
        return date_ref.year - n.year - pas_encore

    @property
    def age(self):
        return self.age_au(date.today())

    @property
    def poids_kg(self):
        return self._poids_kg

    @poids_kg.setter
    def poids_kg(self, valeur):
        if valeur <= 0:
            raise ValueError(f"poids invalide : {valeur}")
        self._poids_kg = valeur
"""

AGE_WRONG = [
    # la différence des années seule : l'anniversaire n'est pas pris en compte
    AGE_SOLUTION.replace("return date_ref.year - n.year - pas_encore",
                         "return date_ref.year - n.year"),
    # le constructeur contourne le setter : un poids nul est accepté
    AGE_SOLUTION.replace("        self.poids_kg = poids_kg\n", "        self._poids_kg = poids_kg\n"),
    # age est une méthode, pas une propriété
    AGE_SOLUTION.replace("    @property\n    def age(self):", "    def age(self):"),
    # le setter ne vérifie rien
    AGE_SOLUTION.replace("        if valeur <= 0:\n            raise ValueError(f\"poids invalide : {valeur}\")\n",
                         ""),
]


def _age_attendu(naissance, ref):
    return ref.year - naissance.year - ((ref.month, ref.day) < (naissance.month, naissance.day))


def check_age(student):
    Patient = student.cls("Patient")
    p = Patient("Durand", date(1980, 5, 20), 70, 1.75)
    for ref, attendu in [(date(2026, 5, 19), 45), (date(2026, 5, 20), 46),
                         (date(2026, 12, 31), 46), (date(2027, 1, 2), 46)]:
        _egal(p.age_au(ref), attendu, f"né le 20/05/1980, age_au({ref.isoformat()})")
    q = Patient("Martin", date(1958, 3, 14), 72, 1.80)
    _egal(q.age_au(date(2026, 1, 1)), 67, "née le 14/03/1958, age_au(2026-01-01)")
    age = p.age
    assert isinstance(age, int), \
        f"p.age doit être une propriété qui renvoie un entier (sans parenthèses), obtenu {age!r}"
    _egal(age, _age_attendu(date(1980, 5, 20), date.today()), "p.age (l'âge aujourd'hui)")
    p.call("__setattr__", "poids_kg", 68)
    _egal(p._poids_kg, 68, "après p.poids_kg = 68, l'attribut interne p._poids_kg")
    _egal(p.imc(), 22.2, "après p.poids_kg = 68, p.imc()")
    for mauvais in (-3, 0):
        _doit_lever(student, f"p.poids_kg = {mauvais}", p.call, "__setattr__", "poids_kg", mauvais,
                    pourquoi=" (un poids doit être > 0)")
    _egal(p.poids_kg, 68, "après un poids refusé, p.poids_kg ne doit pas changer")
    _doit_lever(student, 'Patient("Erreur", date(2000, 1, 1), 0, 1.70)', Patient, "Erreur",
                date(2000, 1, 1), 0, 1.70,
                pourquoi=" : le constructeur doit passer par le setter (self.poids_kg = poids_kg)")


# --------------------------------------------------------------------------- #
# 4. Une Mesure qui s'affiche et s'additionne (notebook, exercice 4)
# --------------------------------------------------------------------------- #

MESURE_STARTER = """\
class Mesure:
    def __init__(self, valeur, unite):
        ...

    def __str__(self):
        ...

    def __repr__(self):
        ...

    def __eq__(self, autre):
        ...

    def __add__(self, autre):
        ...

    @staticmethod
    def glycemie_g_vers_mmol(g_par_l):
        ...
"""

MESURE_SOLUTION = """\
class Mesure:
    def __init__(self, valeur, unite):
        self.valeur = valeur
        self.unite = unite

    def __str__(self):
        return f"{self.valeur} {self.unite}"

    def __repr__(self):
        return f"Mesure({self.valeur!r}, {self.unite!r})"

    def __eq__(self, autre):
        return self.valeur == autre.valeur and self.unite == autre.unite

    def __add__(self, autre):
        if self.unite != autre.unite:
            raise ValueError(f"unités différentes : {self.unite} et {autre.unite}")
        return Mesure(self.valeur + autre.valeur, self.unite)

    @staticmethod
    def glycemie_g_vers_mmol(g_par_l):
        return round(g_par_l * 5.551, 2)
"""

MESURE_WRONG = [
    # __eq__ ignore l'unité
    MESURE_SOLUTION.replace("return self.valeur == autre.valeur and self.unite == autre.unite",
                            "return self.valeur == autre.valeur"),
    # __repr__ sans !r : pas de guillemets autour de l'unité
    MESURE_SOLUTION.replace('return f"Mesure({self.valeur!r}, {self.unite!r})"',
                            'return f"Mesure({self.valeur}, {self.unite})"'),
    # __add__ additionne des unités différentes
    MESURE_SOLUTION.replace(
        "        if self.unite != autre.unite:\n"
        "            raise ValueError(f\"unités différentes : {self.unite} et {autre.unite}\")\n", ""),
]


def check_mesure(student):
    Mesure = student.cls("Mesure")
    g = Mesure(5.4, "mmol/L")
    _egal(g.call("__str__"), "5.4 mmol/L", 'str(Mesure(5.4, "mmol/L"))')
    _egal(g.call("__repr__"), "Mesure(5.4, 'mmol/L')", 'repr(Mesure(5.4, "mmol/L"))')
    _egal(Mesure(1.2, "g/L").call("__str__"), "1.2 g/L", 'str(Mesure(1.2, "g/L"))')
    assert student.eq(g, Mesure(5.4, "mmol/L")), \
        'Mesure(5.4, "mmol/L") == Mesure(5.4, "mmol/L") doit valoir True'
    assert not student.eq(g, Mesure(5.4, "g/L")), \
        'Mesure(5.4, "mmol/L") == Mesure(5.4, "g/L") doit valoir False (unités différentes)'
    assert not student.eq(g, Mesure(6.1, "mmol/L")), \
        'Mesure(5.4, "mmol/L") == Mesure(6.1, "mmol/L") doit valoir False'
    total = Mesure(250, "mL").call("__add__", Mesure(500, "mL"))
    assert student.typename(total) == "Mesure", \
        f"Mesure(250, 'mL') + Mesure(500, 'mL') doit être une Mesure, obtenu {student.typename(total)}"
    _egal(total.valeur, 750, "(Mesure(250, 'mL') + Mesure(500, 'mL')).valeur")
    _egal(total.unite, "mL", "(Mesure(250, 'mL') + Mesure(500, 'mL')).unite")
    _doit_lever(student, 'Mesure(1.2, "g/L") + Mesure(5.4, "mmol/L")', Mesure(1.2, "g/L").call,
                "__add__", g, pourquoi=" (unités différentes)")
    for g_l, attendu in [(1.0, 5.55), (1.26, 6.99), (0.9, 5.0)]:
        _egal(Mesure.glycemie_g_vers_mmol(g_l), attendu, f"Mesure.glycemie_g_vers_mmol({g_l})")


# --------------------------------------------------------------------------- #
# 5. Trier la file des urgences (notebook, exercice 5)
# --------------------------------------------------------------------------- #

URGENCES_STARTER = """\
from datetime import datetime


class PatientUrgence:
    def __init__(self, nom, tri, arrivee):
        # ValueError si tri n'est pas un entier de 1 à 5
        ...

    def __lt__(self, autre):
        # True si self doit passer avant autre
        ...

    def __eq__(self, autre):
        ...

    def __repr__(self):
        # "PatientUrgence('Durand', tri=2)"
        ...


def ordre_de_passage(patients):
    # la liste des noms, dans l'ordre de passage (sorted)
    ...
"""

URGENCES_SOLUTION = """\
from datetime import datetime


class PatientUrgence:
    def __init__(self, nom, tri, arrivee):
        if tri not in (1, 2, 3, 4, 5):
            raise ValueError(f"niveau de tri invalide : {tri}")
        self.nom = nom
        self.tri = tri
        self.arrivee = arrivee

    def __lt__(self, autre):
        return (self.tri, self.arrivee) < (autre.tri, autre.arrivee)

    def __eq__(self, autre):
        return (self.tri, self.arrivee) == (autre.tri, autre.arrivee)

    def __repr__(self):
        return f"PatientUrgence({self.nom!r}, tri={self.tri})"


def ordre_de_passage(patients):
    return [p.nom for p in sorted(patients)]
"""

URGENCES_WRONG = [
    # seul le niveau compte : à niveau égal, l'ordre d'arrivée est perdu
    URGENCES_SOLUTION.replace("return (self.tri, self.arrivee) < (autre.tri, autre.arrivee)",
                              "return self.tri < autre.tri"),
    # le plus grand niveau d'abord
    URGENCES_SOLUTION.replace("return (self.tri, self.arrivee) < (autre.tri, autre.arrivee)",
                              "return (self.tri, self.arrivee) > (autre.tri, autre.arrivee)"),
    # aucune validation du niveau
    URGENCES_SOLUTION.replace(
        "        if tri not in (1, 2, 3, 4, 5):\n"
        "            raise ValueError(f\"niveau de tri invalide : {tri}\")\n", ""),
]


def check_urgences(student):
    PatientUrgence = student.cls("PatientUrgence")
    ordre_de_passage = student.function("ordre_de_passage")
    file = [
        PatientUrgence("Durand", 3, datetime(2026, 10, 15, 8, 5)),
        PatientUrgence("Martin", 1, datetime(2026, 10, 15, 8, 40)),
        PatientUrgence("Nguyen", 3, datetime(2026, 10, 15, 7, 50)),
        PatientUrgence("Petit", 5, datetime(2026, 10, 15, 7, 0)),
        PatientUrgence("Moreau", 2, datetime(2026, 10, 15, 8, 30)),
    ]
    _egal(file[1].call("__lt__", file[0]), True, "Martin (tri 1) passe avant Durand (tri 3)")
    _egal(file[2].call("__lt__", file[0]), True,
          "Nguyen (tri 3, 7 h 50) passe avant Durand (tri 3, 8 h 05)")
    _egal(file[3].call("__lt__", file[4]), False, "Petit (tri 5) ne passe pas avant Moreau (tri 2)")
    _egal(ordre_de_passage(file), ["Martin", "Moreau", "Nguyen", "Durand", "Petit"],
          "ordre_de_passage de la file de l'énoncé")
    _egal(ordre_de_passage(file[:1]), ["Durand"], "ordre_de_passage d'une file d'un patient")
    _egal(file[0].call("__repr__"), "PatientUrgence('Durand', tri=3)", "repr(file[0])")
    a = PatientUrgence("A", 2, datetime(2026, 1, 1, 9, 0))
    b = PatientUrgence("B", 2, datetime(2026, 1, 1, 9, 0))
    c = PatientUrgence("C", 2, datetime(2026, 1, 1, 9, 5))
    assert student.eq(a, b), "même niveau et même heure d'arrivée : == doit valoir True"
    assert not student.eq(a, c), "même niveau, heures différentes : == doit valoir False"
    for mauvais in (0, 6, "2"):
        _doit_lever(student, f"PatientUrgence('X', {mauvais!r}, ...)", PatientUrgence, "X", mauvais,
                    datetime(2026, 1, 1), pourquoi=" (le tri est un entier de 1 à 5)")


# --------------------------------------------------------------------------- #
# 6. Une ordonnance qui contient des médicaments (notebook, exercice 6) — 2 points
# --------------------------------------------------------------------------- #

ORDONNANCE_STARTER = """\
class Medicament:
    def __init__(self, nom, dose_mg, prises_par_jour):
        ...

    @property
    def dose_journaliere_mg(self):
        ...

    @classmethod
    def depuis_ligne(cls, ligne):
        # "paracetamol;1000;3" -> Medicament("paracetamol", 1000, 3)
        ...

    @staticmethod
    def dose_pediatrique(mg_par_kg, poids_kg):
        ...


class Ordonnance:
    def __init__(self, nom_patient):
        ...

    def ajouter(self, medicament):
        ...

    def __len__(self):
        ...

    def __contains__(self, nom):
        ...

    def __str__(self):
        ...
"""

ORDONNANCE_SOLUTION = """\
class Medicament:
    def __init__(self, nom, dose_mg, prises_par_jour):
        self.nom = nom
        self.dose_mg = dose_mg
        self.prises_par_jour = prises_par_jour

    @property
    def dose_journaliere_mg(self):
        return self.dose_mg * self.prises_par_jour

    @classmethod
    def depuis_ligne(cls, ligne):
        nom, dose, prises = ligne.strip().split(";")
        return cls(nom, int(dose), int(prises))

    @staticmethod
    def dose_pediatrique(mg_par_kg, poids_kg):
        return mg_par_kg * poids_kg


class Ordonnance:
    def __init__(self, nom_patient):
        self.nom_patient = nom_patient
        self.medicaments = []

    def ajouter(self, medicament):
        self.medicaments.append(medicament)

    def __len__(self):
        return len(self.medicaments)

    def __contains__(self, nom):
        for m in self.medicaments:
            if m.nom == nom:
                return True
        return False

    def __str__(self):
        lignes = [f"Ordonnance de {self.nom_patient}"]
        for m in self.medicaments:
            lignes.append(f"- {m.nom} : {m.dose_mg} mg x {m.prises_par_jour}/j")
        return "\\n".join(lignes)
"""

ORDONNANCE_WRONG = [
    # un nom comparé à des objets Medicament : jamais trouvé
    ORDONNANCE_SOLUTION.replace(
        "        for m in self.medicaments:\n            if m.nom == nom:\n"
        "                return True\n        return False\n",
        "        return nom in self.medicaments\n"),
    # les nombres laissés en texte
    ORDONNANCE_SOLUTION.replace("return cls(nom, int(dose), int(prises))",
                                "return cls(nom, dose, prises)"),
    # l'en-tête oublié
    ORDONNANCE_SOLUTION.replace('lignes = [f"Ordonnance de {self.nom_patient}"]', "lignes = []"),
    # une liste partagée par toutes les ordonnances (attribut de classe)
    ORDONNANCE_SOLUTION.replace(
        "class Ordonnance:\n    def __init__(self, nom_patient):\n"
        "        self.nom_patient = nom_patient\n        self.medicaments = []\n",
        "class Ordonnance:\n    medicaments = []\n\n    def __init__(self, nom_patient):\n"
        "        self.nom_patient = nom_patient\n"),
]


def check_ordonnance(student):
    Medicament = student.cls("Medicament")
    Ordonnance = student.cls("Ordonnance")
    m = Medicament.depuis_ligne("paracetamol;1000;3")
    assert student.typename(m) == "Medicament", \
        f"Medicament.depuis_ligne(...) doit renvoyer un Medicament, obtenu {student.typename(m)}"
    _egal(m.nom, "paracetamol", 'Medicament.depuis_ligne("paracetamol;1000;3").nom')
    _egal(m.dose_mg, 1000, 'Medicament.depuis_ligne("paracetamol;1000;3").dose_mg (un int)')
    _egal(m.prises_par_jour, 3, "… .prises_par_jour (un int)")
    _egal(m.dose_journaliere_mg, 3000, "… .dose_journaliere_mg (une propriété)")
    _egal(Medicament("amoxicilline", 500, 3).dose_journaliere_mg, 1500,
          'Medicament("amoxicilline", 500, 3).dose_journaliere_mg')
    _proche(Medicament.dose_pediatrique(15, 12), 180, "Medicament.dose_pediatrique(15, 12)")
    _proche(Medicament.dose_pediatrique(10, 20.5), 205.0, "Medicament.dose_pediatrique(10, 20.5)")
    o = Ordonnance("Durand")
    _egal(o.call("__len__"), 0, "len(Ordonnance(\"Durand\")) avant tout ajout")
    o.ajouter(m)
    o.ajouter(Medicament("amoxicilline", 1000, 2))
    _egal(o.call("__len__"), 2, "len(o) après deux ajouts")
    _egal(o.call("__contains__", "paracetamol"), True, '"paracetamol" in o')
    _egal(o.call("__contains__", "ibuprofene"), False, '"ibuprofene" in o')
    attendu = ("Ordonnance de Durand\n- paracetamol : 1000 mg x 3/j\n"
               "- amoxicilline : 1000 mg x 2/j")
    _egal(o.call("__str__"), attendu, "str(o)")
    autre = Ordonnance("Martin")
    _egal(autre.call("__len__"), 0, "une nouvelle ordonnance doit être vide (une liste par objet)")
    _egal(autre.call("__str__"), "Ordonnance de Martin", "str(Ordonnance(\"Martin\")) vide")


# --------------------------------------------------------------------------- #
# 7. Héritage : les examens d'un dossier (notebook, exercice 7)
# --------------------------------------------------------------------------- #

EXAMENS_STARTER = """\
class Examen:
    def __init__(self, id_patient, libelle):
        ...

    def resume(self):
        # "P0002 — potassium"
        ...


class ExamenBiologique(Examen):
    def __init__(self, id_patient, libelle, valeur, unite,
                 borne_basse, borne_haute):
        ...

    def est_normal(self):
        ...

    def resume(self):
        # "P0002 — potassium : 4.1 mmol/L (normal)"
        ...


class ExamenImagerie(Examen):
    # modalite, conclusion ; resume() :
    # "P0002 — radiographie thoracique [RX] : pas d'opacité"
    ...
"""

EXAMENS_SOLUTION = """\
class Examen:
    def __init__(self, id_patient, libelle):
        self.id_patient = id_patient
        self.libelle = libelle

    def resume(self):
        return f"{self.id_patient} — {self.libelle}"


class ExamenBiologique(Examen):
    def __init__(self, id_patient, libelle, valeur, unite,
                 borne_basse, borne_haute):
        super().__init__(id_patient, libelle)
        self.valeur = valeur
        self.unite = unite
        self.borne_basse = borne_basse
        self.borne_haute = borne_haute

    def est_normal(self):
        return self.borne_basse <= self.valeur <= self.borne_haute

    def resume(self):
        etat = "normal" if self.est_normal() else "anormal"
        return f"{super().resume()} : {self.valeur} {self.unite} ({etat})"


class ExamenImagerie(Examen):
    def __init__(self, id_patient, libelle, modalite, conclusion):
        super().__init__(id_patient, libelle)
        self.modalite = modalite
        self.conclusion = conclusion

    def resume(self):
        return f"{super().resume()} [{self.modalite}] : {self.conclusion}"
"""

EXAMENS_WRONG = [
    # super().__init__ oublié dans ExamenImagerie : pas d'id_patient
    EXAMENS_SOLUTION.replace(
        "    def __init__(self, id_patient, libelle, modalite, conclusion):\n"
        "        super().__init__(id_patient, libelle)\n",
        "    def __init__(self, id_patient, libelle, modalite, conclusion):\n"),
    # bornes exclues : une valeur à la limite devient anormale
    EXAMENS_SOLUTION.replace("self.borne_basse <= self.valeur <= self.borne_haute",
                             "self.borne_basse < self.valeur < self.borne_haute"),
    # ExamenImagerie n'hérite pas d'Examen (le résumé est recopié)
    EXAMENS_SOLUTION.replace("class ExamenImagerie(Examen):", "class ExamenImagerie:")
    .replace("    def __init__(self, id_patient, libelle, modalite, conclusion):\n"
             "        super().__init__(id_patient, libelle)\n",
             "    def __init__(self, id_patient, libelle, modalite, conclusion):\n"
             "        self.id_patient = id_patient\n        self.libelle = libelle\n")
    .replace('return f"{super().resume()} [{self.modalite}]',
             'return f"{self.id_patient} — {self.libelle} [{self.modalite}]'),
]


def check_examens(student):
    _herite_de(student.code, "ExamenBiologique", "Examen")
    _herite_de(student.code, "ExamenImagerie", "Examen")
    _appelle_super(student.code, "ExamenBiologique")
    _appelle_super(student.code, "ExamenImagerie")
    Examen = student.cls("Examen")
    ExamenBiologique = student.cls("ExamenBiologique")
    ExamenImagerie = student.cls("ExamenImagerie")
    _egal(Examen("P1", "ECG").resume(), "P1 — ECG", 'Examen("P1", "ECG").resume()')
    k = ExamenBiologique("P0002", "potassium", 4.1, "mmol/L", 3.5, 5.0)
    _egal(k.id_patient, "P0002", "ExamenBiologique(...).id_patient (super().__init__ ?)")
    _egal(k.est_normal(), True, "potassium 4.1 dans [3.5, 5.0] : est_normal()")
    _egal(k.resume(), "P0002 — potassium : 4.1 mmol/L (normal)", "k.resume()")
    crp = ExamenBiologique("P9", "crp", 48.0, "mg/L", 0, 5)
    _egal(crp.resume(), "P9 — crp : 48.0 mg/L (anormal)", "CRP à 48 mg/L : resume()")
    limite = ExamenBiologique("P3", "potassium", 5.0, "mmol/L", 3.5, 5.0)
    _egal(limite.est_normal(), True, "potassium 5.0, borne haute 5.0 : est_normal() (bornes comprises)")
    rx = ExamenImagerie("P0002", "radiographie thoracique", "RX", "pas d'opacité")
    _egal(rx.id_patient, "P0002", "ExamenImagerie(...).id_patient (super().__init__ ?)")
    _egal(rx.resume(), "P0002 — radiographie thoracique [RX] : pas d'opacité", "rx.resume()")


# --------------------------------------------------------------------------- #
# 8. Un module de calculs cliniques (notebook, exercice 8)
# --------------------------------------------------------------------------- #

MODULE_STARTER = """\
\"\"\"calculs_medicaux.py — calculs cliniques courants (exemples pédagogiques).\"\"\"
from datetime import datetime


def imc(poids_kg, taille_m):
    ...


def clairance_cockcroft_gault(age, poids_kg, creatinine_mg_dl, femme):
    ...


def duree_sejour_jours(entree, sortie):
    ...


# À vous : le bloc if __name__ == "__main__": qui affiche un exemple
"""

MODULE_SOLUTION = """\
\"\"\"calculs_medicaux.py — calculs cliniques courants (exemples pédagogiques).\"\"\"
from datetime import datetime


def imc(poids_kg, taille_m):
    return round(poids_kg / taille_m ** 2, 1)


def clairance_cockcroft_gault(age, poids_kg, creatinine_mg_dl, femme):
    clairance = (140 - age) * poids_kg / (72 * creatinine_mg_dl)
    if femme:
        clairance *= 0.85
    return round(clairance, 1)


def duree_sejour_jours(entree, sortie):
    debut = datetime.strptime(entree, "%d/%m/%Y")
    fin = datetime.strptime(sortie, "%d/%m/%Y")
    return (fin - debut).days


if __name__ == "__main__":
    print("IMC :", imc(72, 1.80))
    print("Clairance :", clairance_cockcroft_gault(60, 70, 1.0, femme=False), "mL/min")
"""

MODULE_WRONG = [
    # l'exemple n'est pas protégé : il s'exécute à chaque import
    MODULE_SOLUTION.replace('if __name__ == "__main__":\n    print("IMC :", imc(72, 1.80))\n'
                            '    print("Clairance :", clairance_cockcroft_gault(60, 70, 1.0, '
                            'femme=False), "mL/min")\n',
                            'print("IMC :", imc(72, 1.80))\n'),
    # le format américain mois/jour
    MODULE_SOLUTION.replace('"%d/%m/%Y")\n    fin', '"%m/%d/%Y")\n    fin')
                   .replace('fin = datetime.strptime(sortie, "%d/%m/%Y")',
                            'fin = datetime.strptime(sortie, "%m/%d/%Y")'),
    # le facteur 0,85 appliqué à tout le monde
    MODULE_SOLUTION.replace("    if femme:\n        clairance *= 0.85\n", "    clairance *= 0.85\n"),
]


def _bloc_main(code):
    for noeud in ast.parse(code).body:
        if isinstance(noeud, ast.If) and "__name__" in ast.unparse(noeud.test) \
                and "__main__" in ast.unparse(noeud.test):
            return True
    return False


def check_module(student):
    assert _bloc_main(student.code), \
        'il manque le bloc if __name__ == "__main__": au niveau du module'
    assert not student.printed.strip(), (
        "l'import du module a affiché quelque chose : les exemples doivent être dans le "
        f"bloc if __name__ == \"__main__\":, affiché : {student.printed.strip()[:80]!r}"
    )
    imc = student.function("imc")
    clairance = student.function("clairance_cockcroft_gault")
    duree = student.function("duree_sejour_jours")
    _egal(imc(72, 1.80), 22.2, "imc(72, 1.80)")
    _egal(imc(95, 1.68), 33.7, "imc(95, 1.68)")
    for args, attendu in [((60, 70, 1.0, False), 77.8), ((60, 70, 1.0, True), 66.1),
                          ((85, 50, 1.4, True), 23.2), ((40, 80, 0.9, False), 123.5)]:
        _egal(clairance(*args), attendu, f"clairance_cockcroft_gault{args}")
    for (e, s), attendu in [(("09/10/2026", "15/10/2026"), 6),
                            (("28/02/2024", "01/03/2024"), 2),
                            (("31/12/2025", "02/01/2026"), 2)]:
        _egal(duree(e, s), attendu, f"duree_sejour_jours({e!r}, {s!r})")


class Env:
    def __init__(self):
        pass

    def exercises(self):
        return [
            # ---------------------------------------------- entraînement
            Exercise(
                key="classe-temperature", title="Une classe Temperature", points=0,
                starter=TEMPERATURE_STARTER,
                examples=["Temperature(38.6).est_fievre() == True",
                          "Temperature(37.0).fahrenheit() == 98.6"],
                check=check_temperature, solution=TEMPERATURE_SOLUTION, wrong=TEMPERATURE_WRONG,
            ),
            Exercise(
                key="lire-attributs-classe", kind="text",
                title="Lire du code : attributs de classe et d'instance", points=0,
                check=check_lire_attributs,
                solution="Cardiologie Réanimation Cardiologie\n2 2 14",
                wrong=["Réanimation Réanimation Réanimation\n2 2 14",
                       "Cardiologie Réanimation Cardiologie\n2 1 14"],
            ),
            Exercise(
                key="saturation-propriete", title="Une propriété : la saturation en oxygène",
                points=0, starter=SATURATION_STARTER,
                examples=["Saturation(97).valeur == 97", "Saturation(120)  # ValueError"],
                check=check_saturation, solution=SATURATION_SOLUTION, wrong=SATURATION_WRONG,
            ),
            Exercise(
                key="lire-egalite-identite", kind="text",
                title="Lire du code : égalité, identité et mutabilité", points=0,
                check=check_lire_egalite, solution="False True 39.2 38.5",
                wrong=["True True 39.2 38.5", "False True 39.2 39.2", "False False 39.2 38.5"],
            ),
            Exercise(
                key="heritage-medecin", title="Une classe fille : Medecin hérite de Soignant",
                points=0, starter=MEDECIN_STARTER,
                examples=['Medecin("Dr Martin", "cardiologie").presentation() == '
                          '"Je suis Dr Martin, médecin (cardiologie)"'],
                check=check_medecin, solution=MEDECIN_SOLUTION, wrong=MEDECIN_WRONG,
            ),
            Exercise(
                key="lire-polymorphisme", kind="text",
                title="Lire du code : isinstance et issubclass", points=0,
                check=check_lire_polymorphisme, solution="True False False",
                wrong=["True False True", "False False False"],
            ),
            Exercise(
                key="nom-non-importe", kind="choice",
                title="Après from statistics import mean, que fait median([1, 2, 3]) ?",
                points=0, choices=IMPORT_CHOICES, check=check_import,
                solution="NameError", wrong=["2", "ImportError"],
            ),
            Exercise(
                key="stats-glycemies", title="La bibliothèque standard : statistics", points=0,
                starter=STATS_STARTER,
                examples=['resume_glycemies([5.4, 6.1, 7.8, 5.9])["mediane"] == 6.0'],
                check=check_stats, solution=STATS_SOLUTION, wrong=STATS_WRONG,
            ),
            # ---------------------------------------------- notés
            Exercise(
                key="classe-patient", title="La classe Patient et sa méthode imc()", points=1,
                starter=PATIENT_STARTER,
                examples=['Patient("Durand", date(1958, 3, 14), 72, 1.80).imc() == 22.2'],
                check=check_patient, solution=PATIENT_SOLUTION, wrong=PATIENT_WRONG,
            ),
            Exercise(
                key="perfusion-self", title="Trouvez l'erreur : la classe Perfusion", points=1,
                starter=PERFUSION_STARTER, examples=["Perfusion(1000, 8).debit() == 125.0"],
                check=check_perfusion, solution=PERFUSION_SOLUTION, wrong=PERFUSION_WRONG,
            ),
            Exercise(
                key="age-et-poids", title="Un âge calculé et un poids protégé", points=2,
                starter=AGE_STARTER,
                examples=["Patient(\"Durand\", date(1980, 5, 20), 70, 1.75)"
                          ".age_au(date(2026, 5, 19)) == 45",
                          "p.poids_kg = -3  # ValueError"],
                check=check_age, solution=AGE_SOLUTION, wrong=AGE_WRONG,
            ),
            Exercise(
                key="mesure-unite", title="Une Mesure qui s'affiche et s'additionne", points=1,
                starter=MESURE_STARTER,
                examples=['str(Mesure(5.4, "mmol/L")) == "5.4 mmol/L"',
                          'repr(Mesure(5.4, "mmol/L")) == "Mesure(5.4, \'mmol/L\')"'],
                check=check_mesure, solution=MESURE_SOLUTION, wrong=MESURE_WRONG,
            ),
            Exercise(
                key="file-urgences", title="Trier la file des urgences", points=1,
                starter=URGENCES_STARTER,
                examples=["repr(PatientUrgence(\"Durand\", 3, datetime(2026, 10, 15, 8, 5)))"
                          " == \"PatientUrgence('Durand', tri=3)\""],
                check=check_urgences, solution=URGENCES_SOLUTION, wrong=URGENCES_WRONG,
            ),
            Exercise(
                key="ordonnance", title="Une ordonnance qui contient des médicaments", points=2,
                starter=ORDONNANCE_STARTER,
                examples=['Medicament.depuis_ligne("paracetamol;1000;3").dose_journaliere_mg == 3000',
                          '"paracetamol" in ordonnance'],
                check=check_ordonnance, solution=ORDONNANCE_SOLUTION, wrong=ORDONNANCE_WRONG,
            ),
            Exercise(
                key="examens-heritage", title="Héritage : les examens d'un dossier", points=1,
                starter=EXAMENS_STARTER,
                examples=['ExamenBiologique("P0002", "potassium", 4.1, "mmol/L", 3.5, 5.0)'
                          '.resume() == "P0002 — potassium : 4.1 mmol/L (normal)"'],
                check=check_examens, solution=EXAMENS_SOLUTION, wrong=EXAMENS_WRONG,
            ),
            Exercise(
                key="module-calculs", title="Un module de calculs cliniques", points=1,
                starter=MODULE_STARTER,
                examples=['duree_sejour_jours("09/10/2026", "15/10/2026") == 6'],
                check=check_module, solution=MODULE_SOLUTION, wrong=MODULE_WRONG,
            ),
        ]
