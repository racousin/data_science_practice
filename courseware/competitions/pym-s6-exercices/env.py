"""« Python pour la médecine » — séance 6, visualiser et analyser (exercisekit contract).

Converted from course 18 `python-medecine` séance 6
(`courseware/tools/notebooks/pym_s6.py`): each notebook exercise becomes one
`Exercise` — skeleton → `starter`, solution → `solution`, assert cell → `check`,
plus typical student mistakes as `wrong`. Practice exercises (points=0) come
first, in the order the lessons embed them, then the scored exercises of
`exercices-s6.md`.

The notebook reads `constantes_vitales.csv`, `covid_hospitalisations.csv.gz`
and `insuffisance_cardiaque.csv`; the runner has no data folder, so every check
builds a small DataFrame grader-side (`VITAUX`, `COVID`, `IC` below) and passes
it as an argument. scipy is not in the runner: the tests of the notebook's
exercise 10 become a reading question (kind `choice`).

Figures. The student function builds a Matplotlib figure and returns its Axes;
the Axes comes back as a proxy. What decodes to plain values (verified through
the real runner): `ax.get_title()` / `get_xlabel()` / `get_ylabel()` (str),
`get_xlim()` (tuple), `ax.get_legend_handles_labels()` (a tuple: a list of
proxies, then the list of label strings), `line.get_xydata()` (ndarray),
`line.get_ydata()` (ndarray, or a list for `axhline`), `patch.get_height()`,
`[t.get_text() for t in ax.get_xticklabels()]` (a real list of proxies), a
`plt.subplots` grid (an object ndarray of Axes proxies). `ax.get_lines()` and
`ax.patches` are matplotlib list classes, so they come back as proxies: the
check counts them with `.call("__len__")` and takes one with
`.call("__getitem__", i)` (helpers `_n_lines`, `_line_xy`, `_n_patches`).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from exercisekit import Exercise


# --------------------------------------------------------------------------- #
# Data, rebuilt grader-side (small, deterministic)
# --------------------------------------------------------------------------- #

def _vitaux() -> pd.DataFrame:
    """Long format, like constantes_vitales.csv: one row per patient and hour,
    rows ordered by hour then patient (filtering is required)."""
    series = {
        "R01": dict(fc=[78, 80, 79, 82, 81, 80], pas=[125, 122, 124, 121, 123, 126],
                    spo2=[97, 96, 97, 96, 95, 96], temp=[36.8, 36.9, 37.0, 36.9, 36.8, 36.9]),
        "R02": dict(fc=[88, 90, 95, 102, 110, 118], pas=[118, 112, 105, 98, 92, 88],
                    spo2=[95, 94, 93, 91, 89, 88], temp=[37.5, 37.9, 38.4, 38.8, 39.1, 39.3]),
        "R03": dict(fc=[70, 72, 71, 69, 70, 73], pas=[135, 138, 136, 140, 137, 139],
                    spo2=[94, 93, 92, 92, 93, 94], temp=[36.6, 36.7, 36.6, 36.8, 36.7, 36.6]),
        "R04": dict(fc=[84, 92, 99, 96, 90, 86], pas=[130, 124, 119, 121, 126, 128],
                    spo2=[96, 93, 90, 91, 94, 95], temp=[37.2, 37.6, 38.1, 37.9, 37.5, 37.3]),
    }
    rows = []
    for heure in range(6):
        for patient, s in series.items():
            rows.append({"id_patient": patient, "heure": heure,
                         "frequence_cardiaque": s["fc"][heure],
                         "pression_systolique": s["pas"][heure],
                         "spo2": s["spo2"][heure], "temperature": s["temp"][heure]})
    return pd.DataFrame(rows)


def _covid() -> pd.DataFrame:
    """Like covid_hospitalisations.csv.gz: one row per département and day;
    hosp / rea are stocks, dc a cumulative count."""
    jours = pd.date_range("2020-11-09", periods=10, freq="D")
    deps = {
        "75": dict(hosp=[900, 950, 1010, 1040, 1020, 990, 960, 930, 900, 880],
                   rea=[310, 320, 335, 340, 338, 330, 325, 318, 305, 300],
                   dc=[2000, 2030, 2065, 2100, 2131, 2160, 2186, 2210, 2232, 2250]),
        "13": dict(hosp=[1500, 1560, 1590, 1600, 1610, 1595, 1580, 1540, 1500, 1460],
                   rea=[200, 210, 220, 226, 230, 228, 224, 215, 205, 198],
                   dc=[1000, 1020, 1045, 1072, 1098, 1120, 1141, 1160, 1176, 1190]),
        "69": dict(hosp=[1700, 1720, 1760, 1790, 1830, 1810, 1760, 1700, 1650, 1600],
                   rea=[280, 290, 300, 310, 318, 312, 305, 296, 286, 275],
                   dc=[800, 830, 862, 897, 930, 960, 987, 1010, 1030, 1047]),
    }
    rows = []
    for i, jour in enumerate(jours):
        for dep, s in deps.items():
            rows.append({"dep": dep, "jour": jour, "hosp": s["hosp"][i],
                         "rea": s["rea"][i], "dc": s["dc"][i]})
    return pd.DataFrame(rows)


# Twelve patients in the shape of insuffisance_cardiaque.csv (a subset of the
# columns). Spearman: suivi_jours is the strongest association with deces in
# absolute value (−0.86), age the strongest positive one (0.66); with Pearson
# the outlier suivi_jours = 2500 hands the first place to fraction_ejection.
IC = pd.DataFrame({
    "id_patient": [f"P{i:02d}" for i in range(1, 13)],
    "age": [72, 65, 80, 58, 70, 61, 75, 69, 84, 55, 66, 63],
    "anemie": [1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0],
    "creatinine": [1.1, 0.9, 1.4, 1.0, 9.4, 0.8, 1.2, 1.3, 1.0, 0.9, 1.1, 1.0],
    "fraction_ejection": [30, 45, 25, 50, 20, 38, 35, 40, 30, 60, 38, 45],
    "sexe_homme": [1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0],
    "suivi_jours": [40, 200, 15, 2500, 10, 180, 120, 90, 30, 240, 25, 210],
    "deces": [1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0],
})


# --------------------------------------------------------------------------- #
# Helpers on the Axes proxy
# --------------------------------------------------------------------------- #

def _is_axes(student, ax, quoi: str) -> None:
    kind = student.typename(ax)
    assert kind == "Axes", (
        f"{quoi} doit renvoyer l'Axes du graphique (le `ax` de `fig, ax = plt.subplots()`), "
        f"pas un objet {kind}"
    )


def _n_lines(ax) -> int:
    return ax.get_lines().call("__len__")


def _line_xy(ax, i: int) -> np.ndarray:
    return np.asarray(ax.get_lines().call("__getitem__", i).get_xydata(), dtype=float)


def _n_patches(ax) -> int:
    return ax.patches.call("__len__")


def _xy(df: pd.DataFrame, x: str, y: str) -> np.ndarray:
    return df[[x, y]].to_numpy(dtype=float)


# =========================================================================== #
#                       PRACTICE (points=0), lesson order                     #
# =========================================================================== #

# --------------------------------------------------------------------------- #
# P1. matplotlib.md — une courbe de température
# --------------------------------------------------------------------------- #

TEMPERATURE_STARTER = """\
import matplotlib.pyplot as plt

def tracer_temperature(heures, temperatures):
    fig, ax = plt.subplots()
    # À vous : la courbe, l'axe x "Heure", l'axe y avec son unité (°C), un titre
    ...
    return ax
"""

TEMPERATURE_SOLUTION = """\
import matplotlib.pyplot as plt

def tracer_temperature(heures, temperatures):
    fig, ax = plt.subplots()
    ax.plot(heures, temperatures)
    ax.set_xlabel("Heure")
    ax.set_ylabel("Température (°C)")
    ax.set_title("Température du patient")
    return ax
"""

TEMPERATURE_WRONG = [
    # pas d'unité sur l'axe y
    "import matplotlib.pyplot as plt\n\ndef tracer_temperature(heures, temperatures):\n"
    "    fig, ax = plt.subplots()\n    ax.plot(heures, temperatures)\n"
    "    ax.set_xlabel(\"Heure\")\n    ax.set_ylabel(\"Température\")\n"
    "    ax.set_title(\"Température du patient\")\n    return ax\n",
    # un nuage de points au lieu d'une courbe
    "import matplotlib.pyplot as plt\n\ndef tracer_temperature(heures, temperatures):\n"
    "    fig, ax = plt.subplots()\n    ax.scatter(heures, temperatures)\n"
    "    ax.set(xlabel=\"Heure\", ylabel=\"Température (°C)\", title=\"T\")\n    return ax\n",
    # pyplot et objet mélangés : le titre va sur la figure courante, mais plt.figure() en crée une autre
    "import matplotlib.pyplot as plt\n\ndef tracer_temperature(heures, temperatures):\n"
    "    fig, ax = plt.subplots()\n    ax.plot(heures, temperatures)\n    plt.figure()\n"
    "    plt.xlabel(\"Heure\")\n    plt.ylabel(\"Température (°C)\")\n    plt.title(\"T\")\n"
    "    return ax\n",
]


def check_temperature(student):
    tracer = student.function("tracer_temperature")
    heures, temp = [0, 6, 12, 18, 24], [37.1, 38.4, 39.0, 38.2, 37.6]
    ax = tracer(heures, temp)
    _is_axes(student, ax, "tracer_temperature")
    n = _n_lines(ax)
    assert n == 1, f"il faut exactement une courbe (ax.plot), le graphique en contient {n}"
    xy = _line_xy(ax, 0)
    assert xy.shape == (5, 2) and np.allclose(xy, list(zip(heures, temp))), \
        f"heures {heures}, températures {temp} : la courbe doit passer par ces 5 points"
    assert ax.get_xlabel() == "Heure", f"l'axe x doit s'appeler \"Heure\", obtenu {ax.get_xlabel()!r}"
    assert "°C" in ax.get_ylabel(), f"l'axe y doit porter l'unité °C, obtenu {ax.get_ylabel()!r}"
    assert ax.get_title().strip(), "ajoutez un titre (ax.set_title)"
    ax2 = tracer([0, 1, 2], [36.5, 36.6, 36.8])
    assert np.allclose(_line_xy(ax2, 0), [[0, 36.5], [1, 36.6], [2, 36.8]]), \
        "heures [0, 1, 2], températures [36.5, 36.6, 36.8] : la courbe doit suivre les arguments"


# --------------------------------------------------------------------------- #
# P2. matplotlib.md — SpO2 de plusieurs patients, un seuil, une légende
# --------------------------------------------------------------------------- #

SPO2_STARTER = """\
import matplotlib.pyplot as plt

def tracer_spo2(heures, spo2, seuil):
    # spo2 : un dictionnaire {identifiant du patient: liste des SpO2}
    fig, ax = plt.subplots()
    # À vous : une courbe par patient (label=...), la ligne du seuil
    # (ax.axhline), puis la légende
    ...
    return ax
"""

SPO2_SOLUTION = """\
import matplotlib.pyplot as plt

def tracer_spo2(heures, spo2, seuil):
    fig, ax = plt.subplots()
    for patient, valeurs in spo2.items():
        ax.plot(heures, valeurs, label=patient)
    ax.axhline(seuil, color="grey", linestyle="--", label=f"Seuil {seuil} %")
    ax.set(xlabel="Heure", ylabel="SpO2 (%)", title="Saturation en oxygène")
    ax.legend()
    return ax
"""

SPO2_WRONG = [
    # oubli de la légende
    "import matplotlib.pyplot as plt\n\ndef tracer_spo2(heures, spo2, seuil):\n"
    "    fig, ax = plt.subplots()\n    for patient, valeurs in spo2.items():\n"
    "        ax.plot(heures, valeurs, label=patient)\n    ax.axhline(seuil, linestyle=\"--\")\n"
    "    return ax\n",
    # seuil écrit en dur
    "import matplotlib.pyplot as plt\n\ndef tracer_spo2(heures, spo2, seuil):\n"
    "    fig, ax = plt.subplots()\n    for patient, valeurs in spo2.items():\n"
    "        ax.plot(heures, valeurs, label=patient)\n    ax.axhline(92, linestyle=\"--\")\n"
    "    ax.legend()\n    return ax\n",
    # courbes sans label : la légende ne nomme pas les patients
    "import matplotlib.pyplot as plt\n\ndef tracer_spo2(heures, spo2, seuil):\n"
    "    fig, ax = plt.subplots()\n    for patient, valeurs in spo2.items():\n"
    "        ax.plot(heures, valeurs)\n    ax.axhline(seuil, linestyle=\"--\", label=\"seuil\")\n"
    "    ax.legend()\n    return ax\n",
]


def _has_threshold(ax, seuil: float) -> bool:
    for i in range(_n_lines(ax)):
        y = np.asarray(ax.get_lines().call("__getitem__", i).get_ydata(), dtype=float)
        if y.shape == (2,) and np.allclose(y, seuil):
            return True
    return False


def check_spo2(student):
    tracer = student.function("tracer_spo2")
    heures = [0, 1, 2, 3]
    spo2 = {"R01": [97, 96, 96, 95], "R02": [95, 93, 90, 88]}
    ax = tracer(heures, spo2, 92)
    _is_axes(student, ax, "tracer_spo2")
    n = _n_lines(ax)
    assert n == 3, f"2 patients : il faut 3 lignes (2 courbes + le seuil), le graphique en a {n}"
    assert _has_threshold(ax, 92), "seuil 92 : la ligne horizontale à 92 manque (ax.axhline(seuil))"
    assert student.typename(ax.get_legend()) == "Legend", "ajoutez une légende (ax.legend())"
    labels = ax.get_legend_handles_labels()[1]
    assert "R01" in labels and "R02" in labels, \
        f"la légende doit nommer les patients R01 et R02 (label=patient), elle contient {labels}"
    trois = {"R05": [96, 95, 94, 93], "R06": [91, 90, 89, 90], "R07": [98, 98, 97, 97]}
    ax = tracer(heures, trois, 90)
    assert _n_lines(ax) == 4, "3 patients : il faut 4 lignes (3 courbes + le seuil)"
    assert _has_threshold(ax, 90), "seuil 90 : la ligne doit être tracée au seuil donné, pas à 92"


# --------------------------------------------------------------------------- #
# P3. seaborn.md — un histogramme avec sns.histplot
# --------------------------------------------------------------------------- #

HISTO_STARTER = """\
import matplotlib.pyplot as plt
import seaborn as sns

def histogramme(df, colonne):
    fig, ax = plt.subplots()
    # À vous : sns.histplot sur la colonne demandée, dans ax
    ...
    return ax
"""

HISTO_SOLUTION = """\
import matplotlib.pyplot as plt
import seaborn as sns

def histogramme(df, colonne):
    fig, ax = plt.subplots()
    sns.histplot(data=df, x=colonne, ax=ax)
    return ax
"""

HISTO_WRONG = [
    # colonne écrite en dur
    "import matplotlib.pyplot as plt\nimport seaborn as sns\n\ndef histogramme(df, colonne):\n"
    "    fig, ax = plt.subplots()\n    sns.histplot(data=df, x=\"age\", ax=ax)\n    return ax\n",
    # y= au lieu de x= : histogramme horizontal
    "import matplotlib.pyplot as plt\nimport seaborn as sns\n\ndef histogramme(df, colonne):\n"
    "    fig, ax = plt.subplots()\n    sns.histplot(data=df, y=colonne, ax=ax)\n    return ax\n",
]


def check_histo(student):
    histogramme = student.function("histogramme")
    for colonne in ("fraction_ejection", "age"):
        ax = histogramme(IC, colonne)
        _is_axes(student, ax, "histogramme")
        assert ax.get_xlabel() == colonne, \
            f"histogramme(ic, {colonne!r}) : l'axe x doit être {colonne!r} (x=colonne), obtenu {ax.get_xlabel()!r}"
        n = _n_patches(ax)
        assert n > 0, f"histogramme(ic, {colonne!r}) : aucune barre tracée"
        total = sum(ax.patches.call("__getitem__", i).get_height() for i in range(n))
        assert total == len(IC), \
            f"histogramme(ic, {colonne!r}) : les barres doivent compter les {len(IC)} patients, elles en comptent {total}"


# --------------------------------------------------------------------------- #
# P4. seaborn.md — une boîte à moustaches par groupe
# --------------------------------------------------------------------------- #

BOITE_STARTER = """\
import matplotlib.pyplot as plt
import seaborn as sns

def boite_par_deces(df, colonne):
    fig, ax = plt.subplots()
    # À vous : sns.boxplot, une boîte par valeur de "deces" (axe x),
    # la colonne demandée sur l'axe y
    ...
    return ax
"""

BOITE_SOLUTION = """\
import matplotlib.pyplot as plt
import seaborn as sns

def boite_par_deces(df, colonne):
    fig, ax = plt.subplots()
    sns.boxplot(data=df, x="deces", y=colonne, ax=ax)
    return ax
"""

BOITE_WRONG = [
    # x et y inversés
    "import matplotlib.pyplot as plt\nimport seaborn as sns\n\ndef boite_par_deces(df, colonne):\n"
    "    fig, ax = plt.subplots()\n    sns.boxplot(data=df, x=colonne, y=\"deces\", ax=ax)\n    return ax\n",
    # un barplot : la moyenne seule, sans la dispersion
    "import matplotlib.pyplot as plt\nimport seaborn as sns\n\ndef boite_par_deces(df, colonne):\n"
    "    fig, ax = plt.subplots()\n    sns.barplot(data=df, x=\"deces\", y=colonne, ax=ax)\n    return ax\n",
]


def check_boite(student):
    boite = student.function("boite_par_deces")
    for colonne in ("fraction_ejection", "creatinine"):
        ax = boite(IC, colonne)
        _is_axes(student, ax, "boite_par_deces")
        assert ax.get_xlabel() == "deces", \
            f"boite_par_deces(ic, {colonne!r}) : l'axe x doit être \"deces\", obtenu {ax.get_xlabel()!r}"
        assert ax.get_ylabel() == colonne, \
            f"boite_par_deces(ic, {colonne!r}) : l'axe y doit être {colonne!r}, obtenu {ax.get_ylabel()!r}"
        ticks = [t.get_text() for t in ax.get_xticklabels()]
        assert ticks == ["0", "1"], f"deux boîtes attendues, deces = 0 et 1 ; graduations obtenues {ticks}"
        assert _n_lines(ax) >= 10, \
            "ce n'est pas une boîte à moustaches : il manque médianes et moustaches (sns.boxplot)"


# --------------------------------------------------------------------------- #
# P5. analyse-exploratoire.md — taux de décès par groupe
# --------------------------------------------------------------------------- #

TAUX_STARTER = """\
def taux_deces(df, colonne):
    # Renvoie la Series du taux de décès (entre 0 et 1) pour chaque valeur
    # de la colonne : groupby, puis la moyenne de "deces"
    ...
"""

TAUX_SOLUTION = """\
def taux_deces(df, colonne):
    return df.groupby(colonne)["deces"].mean()
"""

TAUX_WRONG = [
    # le nombre de décès, pas la proportion
    "def taux_deces(df, colonne):\n    return df.groupby(colonne)[\"deces\"].sum()\n",
    # groupes et variable inversés
    "def taux_deces(df, colonne):\n    return df.groupby(\"deces\")[colonne].mean()\n",
]


def check_taux(student):
    taux_deces = student.function("taux_deces")
    res = taux_deces(IC, "anemie")
    assert isinstance(res, pd.Series), f"taux_deces doit renvoyer une Series pandas, pas {student.typename(res)}"
    assert sorted(res.index.tolist()) == [0, 1], "taux_deces(ic, \"anemie\") : un taux pour anemie = 0 et un pour anemie = 1"
    assert math.isclose(res[1], 4 / 5) and math.isclose(res[0], 1 / 7), (
        f"taux_deces(ic, \"anemie\") : 4 décès sur 5 anémiques (0.8) et 1 sur 7 (≈ 0.143), "
        f"obtenu {res.round(3).to_dict()}"
    )
    res = taux_deces(IC, "sexe_homme")
    attendu = IC.groupby("sexe_homme")["deces"].mean()
    assert np.allclose(res.sort_index().to_numpy(float), attendu.to_numpy(float)), \
        f"taux_deces(ic, \"sexe_homme\") : attendu {attendu.round(3).to_dict()}, obtenu {res.round(3).to_dict()}"


# --------------------------------------------------------------------------- #
# P6. analyse-exploratoire.md — un biais (kind choice)
# --------------------------------------------------------------------------- #

BIAIS_CHOICES = [
    "Un suivi court protège : il faut raccourcir le suivi des patients.",
    "Le suivi s'arrête au décès : un suivi court est une conséquence de l'issue, pas une cause.",
    "La corrélation est due au hasard : la p-valeur est trop grande.",
    "Les patients décédés ont été inclus plus tard dans l'étude.",
]


def check_biais(answer: str):
    assert answer == BIAIS_CHOICES[1], (
        "un patient décédé au 10e jour a, par construction, un suivi de 10 jours : "
        "suivi_jours est une conséquence du décès"
    )


# =========================================================================== #
#                     SCORED (points > 0), exercices-s6.md                    #
# =========================================================================== #

# --------------------------------------------------------------------------- #
# 1. La fréquence cardiaque d'un patient (notebook exercice 1)
# --------------------------------------------------------------------------- #

FC_STARTER = """\
import matplotlib.pyplot as plt

def tracer_fc(vitaux, patient):
    p = ...            # les lignes du patient
    fig, ax = plt.subplots(figsize=(9, 3.5))
    # À vous : la courbe heure → frequence_cardiaque, l'axe x "Heure",
    # l'axe y avec son unité (bpm), un titre qui nomme le patient
    ...
    return ax
"""

FC_SOLUTION = """\
import matplotlib.pyplot as plt

def tracer_fc(vitaux, patient):
    p = vitaux[vitaux["id_patient"] == patient]
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(p["heure"], p["frequence_cardiaque"])
    ax.set_xlabel("Heure")
    ax.set_ylabel("Fréquence cardiaque (bpm)")
    ax.set_title(f"Patient {patient} — fréquence cardiaque")
    return ax
"""

FC_WRONG = [
    # oubli du filtre : tous les patients sur une seule courbe
    "import matplotlib.pyplot as plt\n\ndef tracer_fc(vitaux, patient):\n"
    "    fig, ax = plt.subplots()\n    ax.plot(vitaux[\"heure\"], vitaux[\"frequence_cardiaque\"])\n"
    "    ax.set(xlabel=\"Heure\", ylabel=\"Fréquence cardiaque (bpm)\", title=f\"Patient {patient}\")\n"
    "    return ax\n",
    # pas d'unité sur l'axe y
    "import matplotlib.pyplot as plt\n\ndef tracer_fc(vitaux, patient):\n"
    "    p = vitaux[vitaux[\"id_patient\"] == patient]\n    fig, ax = plt.subplots()\n"
    "    ax.plot(p[\"heure\"], p[\"frequence_cardiaque\"])\n"
    "    ax.set(xlabel=\"Heure\", ylabel=\"Fréquence cardiaque\", title=f\"Patient {patient}\")\n"
    "    return ax\n",
    # titre écrit en dur pour R01
    "import matplotlib.pyplot as plt\n\ndef tracer_fc(vitaux, patient):\n"
    "    p = vitaux[vitaux[\"id_patient\"] == patient]\n    fig, ax = plt.subplots()\n"
    "    ax.plot(p[\"heure\"], p[\"frequence_cardiaque\"])\n"
    "    ax.set(xlabel=\"Heure\", ylabel=\"Fréquence cardiaque (bpm)\", title=\"Patient R01\")\n"
    "    return ax\n",
]


def check_fc(student):
    tracer_fc = student.function("tracer_fc")
    vitaux = _vitaux()
    for patient in ("R01", "R02"):
        ax = tracer_fc(vitaux, patient)
        _is_axes(student, ax, "tracer_fc")
        n = _n_lines(ax)
        assert n == 1, f"tracer_fc(vitaux, {patient!r}) : il faut exactement une courbe, le graphique en a {n}"
        attendu = _xy(vitaux[vitaux["id_patient"] == patient], "heure", "frequence_cardiaque")
        xy = _line_xy(ax, 0)
        assert xy.shape == attendu.shape and np.allclose(xy, attendu), (
            f"tracer_fc(vitaux, {patient!r}) : la courbe doit suivre les {len(attendu)} mesures de {patient} "
            f"(filtrez sur id_patient), elle a {len(xy)} points"
        )
        assert ax.get_xlabel() == "Heure", f"l'axe x doit s'appeler \"Heure\", obtenu {ax.get_xlabel()!r}"
        assert "bpm" in ax.get_ylabel(), f"l'axe y doit porter l'unité (bpm), obtenu {ax.get_ylabel()!r}"
        assert patient in ax.get_title(), \
            f"tracer_fc(vitaux, {patient!r}) : le titre doit nommer le patient, obtenu {ax.get_title()!r}"


# --------------------------------------------------------------------------- #
# 2. Les quatre constantes d'un patient (notebook exercice 2) — 2 points
# --------------------------------------------------------------------------- #

CONSTANTES_HEADER = """\
import matplotlib.pyplot as plt

CONSTANTES = {
    "frequence_cardiaque": "Fréquence cardiaque (bpm)",
    "pression_systolique": "Pression systolique (mmHg)",
    "spo2": "SpO2 (%)",
    "temperature": "Température (°C)",
}
"""

CONSTANTES_STARTER = CONSTANTES_HEADER + """
def tracer_constantes(vitaux, patient):
    # À vous : filtrer le patient, plt.subplots(2, 2, sharex=True), une
    # boucle sur zip(axes.flat, CONSTANTES.items()), fig.suptitle(...)
    ...
    return fig, axes
"""

CONSTANTES_SOLUTION = CONSTANTES_HEADER + """
def tracer_constantes(vitaux, patient):
    p = vitaux[vitaux["id_patient"] == patient]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    for ax, (colonne, nom) in zip(axes.flat, CONSTANTES.items()):
        ax.plot(p["heure"], p[colonne])
        ax.set_title(nom)
    for ax in axes[1]:
        ax.set_xlabel("Heure")
    fig.suptitle(f"Constantes vitales du patient {patient}")
    fig.tight_layout()
    return fig, axes
"""

CONSTANTES_WRONG = [
    # les quatre courbes dans la première case
    CONSTANTES_HEADER + "\ndef tracer_constantes(vitaux, patient):\n"
    "    p = vitaux[vitaux[\"id_patient\"] == patient]\n"
    "    fig, axes = plt.subplots(2, 2, sharex=True)\n"
    "    for colonne, nom in CONSTANTES.items():\n"
    "        axes[0, 0].plot(p[\"heure\"], p[colonne])\n        axes[0, 0].set_title(nom)\n"
    "    fig.suptitle(f\"Patient {patient}\")\n    return fig, axes\n",
    # pas de titre général
    CONSTANTES_HEADER + "\ndef tracer_constantes(vitaux, patient):\n"
    "    p = vitaux[vitaux[\"id_patient\"] == patient]\n"
    "    fig, axes = plt.subplots(2, 2, sharex=True)\n"
    "    for ax, (colonne, nom) in zip(axes.flat, CONSTANTES.items()):\n"
    "        ax.plot(p[\"heure\"], p[colonne])\n        ax.set_title(nom)\n"
    "    return fig, axes\n",
    # le nom sur l'axe y au lieu du titre de la case
    CONSTANTES_HEADER + "\ndef tracer_constantes(vitaux, patient):\n"
    "    p = vitaux[vitaux[\"id_patient\"] == patient]\n"
    "    fig, axes = plt.subplots(2, 2, sharex=True)\n"
    "    for ax, (colonne, nom) in zip(axes.flat, CONSTANTES.items()):\n"
    "        ax.plot(p[\"heure\"], p[colonne])\n        ax.set_ylabel(nom)\n"
    "    fig.suptitle(f\"Patient {patient}\")\n    return fig, axes\n",
]

ORDRE_CONSTANTES = ["frequence_cardiaque", "pression_systolique", "spo2", "temperature"]


def check_constantes(student):
    tracer = student.function("tracer_constantes")
    vitaux = _vitaux()
    for patient in ("R02", "R04"):
        res = tracer(vitaux, patient)
        assert isinstance(res, (tuple, list)) and len(res) == 2, \
            "tracer_constantes doit renvoyer deux objets : return fig, axes"
        fig, axes = res
        assert isinstance(axes, np.ndarray) and axes.shape == (2, 2), \
            "axes doit être la grille 2 × 2 renvoyée par plt.subplots(2, 2)"
        p = vitaux[vitaux["id_patient"] == patient]
        titres = []
        for i, (ax, colonne) in enumerate(zip(axes.flat, ORDRE_CONSTANTES)):
            n = _n_lines(ax)
            assert n == 1, f"{patient} : la case {i} (axes.flat[{i}]) doit contenir une courbe, elle en a {n}"
            attendu = _xy(p, "heure", colonne)
            assert np.allclose(_line_xy(ax, 0), attendu), (
                f"{patient} : la case {i} doit tracer {colonne} en fonction de l'heure "
                f"(dans l'ordre de CONSTANTES)"
            )
            titres.append(ax.get_title())
        assert all(t.strip() for t in titres) and len(set(titres)) == 4, \
            f"chaque case a un titre, le nom de sa constante ; titres obtenus {titres}"
        suptitle = fig.get_suptitle()
        assert patient in suptitle, \
            f"tracer_constantes(vitaux, {patient!r}) : le titre général (fig.suptitle) doit nommer le patient, obtenu {suptitle!r}"


# --------------------------------------------------------------------------- #
# 3. Les patients qui se dégradent (notebook exercice 3, partie calcul)
# --------------------------------------------------------------------------- #

DETERIORES_STARTER = """\
def patients_deteriores(vitaux, seuil=92):
    # La liste triée des patients dont la SpO2 est descendue
    # strictement sous le seuil au moins une fois.
    ...
"""

DETERIORES_SOLUTION = """\
def patients_deteriores(vitaux, seuil=92):
    spo2_min = vitaux.groupby("id_patient")["spo2"].min()
    return sorted(spo2_min[spo2_min < seuil].index)
"""

DETERIORES_WRONG = [
    # <= au lieu de < : un patient à 92 % pile n'est pas « sous » 92 %
    "def patients_deteriores(vitaux, seuil=92):\n"
    "    spo2_min = vitaux.groupby(\"id_patient\")[\"spo2\"].min()\n"
    "    return sorted(spo2_min[spo2_min <= seuil].index)\n",
    # la moyenne au lieu du minimum
    "def patients_deteriores(vitaux, seuil=92):\n"
    "    spo2_moy = vitaux.groupby(\"id_patient\")[\"spo2\"].mean()\n"
    "    return sorted(spo2_moy[spo2_moy < seuil].index)\n",
    # seuil écrit en dur
    "def patients_deteriores(vitaux, seuil=92):\n"
    "    spo2_min = vitaux.groupby(\"id_patient\")[\"spo2\"].min()\n"
    "    return sorted(spo2_min[spo2_min < 92].index)\n",
]


def check_deteriores(student):
    patients_deteriores = student.function("patients_deteriores")
    vitaux = _vitaux()
    res = patients_deteriores(vitaux)
    assert isinstance(res, list), f"patients_deteriores doit renvoyer une liste, pas {student.typename(res)}"
    assert res == ["R02", "R04"], (
        f"seuil 92 : R02 (minimum 88) et R04 (minimum 90) ; R03 descend à 92 pile, ce n'est pas "
        f"« sous » 92. Obtenu {res}"
    )
    res = patients_deteriores(vitaux, seuil=90)
    assert res == ["R02"], f"seuil 90 : seul R02 descend sous 90 (R04 touche 90 pile), obtenu {res}"
    res = patients_deteriores(vitaux, seuil=85)
    assert res == [], f"seuil 85 : aucun patient, une liste vide ; obtenu {res}"


# --------------------------------------------------------------------------- #
# 4. Trouvez l'erreur : un tableau d'Axes (notebook exercice 4)
# --------------------------------------------------------------------------- #

ERREUR_STARTER = """\
import matplotlib.pyplot as plt

def fc_et_temperature(p):
    # p : les lignes d'un seul patient. Ce code plante : corrigez-le,
    # en gardant plt.subplots(1, 2).
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax.plot(p["heure"], p["frequence_cardiaque"])
    ax.plot(p["heure"], p["temperature"])
    ax.set_xlabel("Heure")
    return ax
"""

ERREUR_SOLUTION = """\
import matplotlib.pyplot as plt

def fc_et_temperature(p):
    # plt.subplots(1, 2) renvoie un tableau de deux Axes : on indexe chaque case
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(p["heure"], p["frequence_cardiaque"])
    ax[0].set(xlabel="Heure", ylabel="Fréquence cardiaque (bpm)")
    ax[1].plot(p["heure"], p["temperature"])
    ax[1].set(xlabel="Heure", ylabel="Température (°C)")
    fig.tight_layout()
    return ax
"""

ERREUR_WRONG = [
    ERREUR_STARTER,
    # les deux courbes dans la même case
    "import matplotlib.pyplot as plt\n\ndef fc_et_temperature(p):\n"
    "    fig, ax = plt.subplots(1, 2)\n    ax[0].plot(p[\"heure\"], p[\"frequence_cardiaque\"])\n"
    "    ax[0].plot(p[\"heure\"], p[\"temperature\"])\n"
    "    ax[0].set_xlabel(\"Heure\")\n    ax[1].set_xlabel(\"Heure\")\n    return ax\n",
    # l'axe x nommé dans une seule case
    "import matplotlib.pyplot as plt\n\ndef fc_et_temperature(p):\n"
    "    fig, ax = plt.subplots(1, 2)\n    ax[0].plot(p[\"heure\"], p[\"frequence_cardiaque\"])\n"
    "    ax[1].plot(p[\"heure\"], p[\"temperature\"])\n    ax[0].set_xlabel(\"Heure\")\n    return ax\n",
]


def check_erreur(student):
    fc_et_temperature = student.function("fc_et_temperature")
    vitaux = _vitaux()
    for patient in ("R04", "R01"):
        p = vitaux[vitaux["id_patient"] == patient]
        axes = fc_et_temperature(p)
        assert isinstance(axes, np.ndarray) and axes.shape == (2,), \
            "fc_et_temperature doit renvoyer le tableau des deux Axes de plt.subplots(1, 2)"
        for ax, colonne in zip(axes, ("frequence_cardiaque", "temperature")):
            n = _n_lines(ax)
            assert n == 1, f"patient {patient} : une courbe par case, une case en contient {n}"
            assert np.allclose(_line_xy(ax, 0), _xy(p, "heure", colonne)), \
                f"patient {patient} : la case de gauche trace frequence_cardiaque, celle de droite temperature"
            assert ax.get_xlabel() == "Heure", \
                f"nommez l'axe x \"Heure\" dans les deux cases, obtenu {ax.get_xlabel()!r}"


# --------------------------------------------------------------------------- #
# 5. La courbe nationale COVID-19 (notebook exercice 5, partie calcul)
# --------------------------------------------------------------------------- #

NATIONAL_STARTER = """\
def national_par_jour(covid):
    # Un DataFrame indexé par jour, colonnes hosp et rea :
    # la somme sur tous les départements
    ...


def jour_du_pic(national):
    # Le jour (l'étiquette de la ligne) où hosp est maximal
    ...
"""

NATIONAL_SOLUTION = """\
def national_par_jour(covid):
    return covid.groupby("jour")[["hosp", "rea"]].sum()


def jour_du_pic(national):
    return national["hosp"].idxmax()
"""

NATIONAL_WRONG = [
    # groupé par département au lieu du jour
    "def national_par_jour(covid):\n    return covid.groupby(\"dep\")[[\"hosp\", \"rea\"]].sum()\n\n\n"
    "def jour_du_pic(national):\n    return national[\"hosp\"].idxmax()\n",
    # la moyenne au lieu de la somme
    "def national_par_jour(covid):\n    return covid.groupby(\"jour\")[[\"hosp\", \"rea\"]].mean()\n\n\n"
    "def jour_du_pic(national):\n    return national[\"hosp\"].idxmax()\n",
    # max() donne la valeur du pic, pas son jour
    "def national_par_jour(covid):\n    return covid.groupby(\"jour\")[[\"hosp\", \"rea\"]].sum()\n\n\n"
    "def jour_du_pic(national):\n    return national[\"hosp\"].max()\n",
]


def check_national(student):
    national_par_jour = student.function("national_par_jour")
    jour_du_pic = student.function("jour_du_pic")
    covid = _covid()
    attendu = covid.groupby("jour")[["hosp", "rea"]].sum()
    res = national_par_jour(covid)
    assert isinstance(res, pd.DataFrame), f"national_par_jour doit renvoyer un DataFrame, pas {student.typename(res)}"
    assert len(res) == 10 and res.index.equals(attendu.index), \
        f"10 jours dans les données : une ligne par jour, indexée par jour ; obtenu {len(res)} lignes"
    assert {"hosp", "rea"} <= set(res.columns), f"colonnes hosp et rea attendues, obtenu {list(res.columns)}"
    assert np.array_equal(res["hosp"].to_numpy(), attendu["hosp"].to_numpy()), (
        f"le 2020-11-09, 900 + 1500 + 1700 = 4100 patients hospitalisés ; "
        f"obtenu {res['hosp'].iloc[0]:g} (une somme sur les départements)"
    )
    assert np.array_equal(res["rea"].to_numpy(), attendu["rea"].to_numpy()), \
        "rea : la somme des trois départements chaque jour"
    pic = jour_du_pic(attendu)
    assert isinstance(pic, pd.Timestamp), \
        f"jour_du_pic doit renvoyer le jour du maximum (idxmax), pas sa valeur : obtenu {pic!r}"
    assert pic == pd.Timestamp("2020-11-13"), f"le maximum national de hosp est le 2020-11-13, obtenu {pic}"
    autre = pd.DataFrame({"hosp": [120, 340, 310, 200], "rea": [10, 40, 45, 30]},
                         index=pd.date_range("2021-04-01", periods=4, freq="D"))
    pic = jour_du_pic(autre)
    assert pic == pd.Timestamp("2021-04-02"), \
        f"hosp = [120, 340, 310, 200] du 1er au 4 avril 2021 : le pic est le 2021-04-02, obtenu {pic}"


# --------------------------------------------------------------------------- #
# 6. Décès quotidiens et moyenne glissante (notebook exercice 7)
# --------------------------------------------------------------------------- #

GLISSANTS_STARTER = """\
def deces_glissants(covid, fenetre=7):
    # dc est un cumul. 1. la somme nationale de dc par jour ; 2. les décès
    # du jour (diff) ; 3. la moyenne glissante sur `fenetre` jours (rolling)
    ...
"""

GLISSANTS_SOLUTION = """\
def deces_glissants(covid, fenetre=7):
    deces_jour = covid.groupby("jour")["dc"].sum().diff()
    return deces_jour.rolling(fenetre).mean()
"""

GLISSANTS_WRONG = [
    # moyenne glissante du cumul, sans diff
    "def deces_glissants(covid, fenetre=7):\n"
    "    return covid.groupby(\"jour\")[\"dc\"].sum().rolling(fenetre).mean()\n",
    # somme glissante au lieu de la moyenne
    "def deces_glissants(covid, fenetre=7):\n"
    "    return covid.groupby(\"jour\")[\"dc\"].sum().diff().rolling(fenetre).sum()\n",
    # fenêtre écrite en dur
    "def deces_glissants(covid, fenetre=7):\n"
    "    return covid.groupby(\"jour\")[\"dc\"].sum().diff().rolling(7).mean()\n",
]


def check_glissants(student):
    deces_glissants = student.function("deces_glissants")
    covid = _covid()
    for fenetre in (7, 3):
        attendu = covid.groupby("jour")["dc"].sum().diff().rolling(fenetre).mean()
        res = deces_glissants(covid, fenetre) if fenetre != 7 else deces_glissants(covid)
        assert isinstance(res, pd.Series), f"deces_glissants doit renvoyer une Series, pas {student.typename(res)}"
        assert len(res) == 10, f"10 jours : une valeur par jour, obtenu {len(res)} (groupby(\"jour\") ?)"
        n_nan = int(res.isna().sum())
        assert n_nan == fenetre, (
            f"fenetre={fenetre} : {fenetre} valeurs manquantes au début attendues "
            f"(1 pour diff + {fenetre - 1} pour rolling), obtenu {n_nan}"
        )
        assert np.allclose(res.to_numpy(float), attendu.to_numpy(float), equal_nan=True), (
            f"fenetre={fenetre} : dernière valeur attendue {attendu.iloc[-1]:.2f} décès par jour, "
            f"obtenu {float(res.iloc[-1]):.2f} (diff, puis rolling(fenetre).mean())"
        )


# --------------------------------------------------------------------------- #
# 7. La variable la plus corrélée au décès (notebook exercice 9)
# --------------------------------------------------------------------------- #

CORR_STARTER = """\
def variable_la_plus_correlee(ic):
    # 1. la matrice de Spearman sans id_patient (une colonne de texte)
    # 2. la colonne "deces", sans deces lui-même
    # 3. le nom de la variable la plus corrélée en valeur absolue
    ...
"""

CORR_SOLUTION = """\
def variable_la_plus_correlee(ic):
    corr = ic.drop(columns="id_patient").corr(method="spearman")
    return corr["deces"].drop("deces").abs().idxmax()
"""

CORR_WRONG = [
    # sans valeur absolue : la plus forte corrélation positive
    "def variable_la_plus_correlee(ic):\n"
    "    corr = ic.drop(columns=\"id_patient\").corr(method=\"spearman\")\n"
    "    return corr[\"deces\"].drop(\"deces\").idxmax()\n",
    # Pearson (la méthode par défaut), sensible à la valeur extrême
    "def variable_la_plus_correlee(ic):\n"
    "    corr = ic.drop(columns=\"id_patient\").corr()\n"
    "    return corr[\"deces\"].drop(\"deces\").abs().idxmax()\n",
    # deces lui-même reste dans la liste (corrélation 1)
    "def variable_la_plus_correlee(ic):\n"
    "    corr = ic.drop(columns=\"id_patient\").corr(method=\"spearman\")\n"
    "    return corr[\"deces\"].abs().idxmax()\n",
]


def check_corr(student):
    f = student.function("variable_la_plus_correlee")
    res = f(IC)
    assert res == "suivi_jours", (
        f"sur les 12 patients : suivi_jours (Spearman −0.86) est la plus corrélée en valeur absolue ; "
        f"obtenu {res!r} (valeur absolue ? Spearman ? deces exclu ?)"
    )
    sans_suivi = IC.drop(columns="suivi_jours")
    res = f(sans_suivi)
    assert res == "fraction_ejection", (
        f"les mêmes patients sans suivi_jours : fraction_ejection (−0.79), obtenu {res!r}"
    )


# --------------------------------------------------------------------------- #
# 8. Lire une p-valeur (notebook exercice 10, l'interprétation) — kind choice
# --------------------------------------------------------------------------- #

PVALEUR_CHOICES = [
    "L'anémie n'a pas d'effet sur la mortalité.",
    "Les données ne permettent pas de conclure à une différence de mortalité selon l'anémie.",
    "Il y a 31 % de chances que l'anémie soit sans effet.",
    "L'anémie augmente la mortalité de 31 %.",
]


def check_pvaleur(answer: str):
    assert answer == PVALEUR_CHOICES[1], (
        "p ≈ 0,31 : un écart de cette taille est fréquent sous l'hypothèse nulle. On ne peut pas "
        "conclure, mais ce n'est pas une preuve d'absence d'effet, et une p-valeur n'est pas la "
        "probabilité que H0 soit vraie"
    )


class Env:
    def __init__(self):
        pass

    def exercises(self):
        return [
            # ---- practice, in lesson order
            Exercise(
                key="courbe-temperature", title="Une courbe de température", points=0,
                starter=TEMPERATURE_STARTER,
                examples=['tracer_temperature([0, 6, 12], [37.1, 38.4, 39.0]).get_xlabel() == "Heure"'],
                check=check_temperature, solution=TEMPERATURE_SOLUTION, wrong=TEMPERATURE_WRONG,
            ),
            Exercise(
                key="seuil-spo2", title="SpO2 de plusieurs patients, un seuil, une légende", points=0,
                starter=SPO2_STARTER,
                examples=['tracer_spo2([0, 1], {"R01": [97, 96], "R02": [93, 90]}, 92)  # 3 lignes'],
                check=check_spo2, solution=SPO2_SOLUTION, wrong=SPO2_WRONG,
            ),
            Exercise(
                key="histogramme-colonne", title="Un histogramme avec sns.histplot", points=0,
                starter=HISTO_STARTER,
                examples=['histogramme(ic, "age").get_xlabel() == "age"'],
                check=check_histo, solution=HISTO_SOLUTION, wrong=HISTO_WRONG,
            ),
            Exercise(
                key="boite-par-deces", title="Une boîte à moustaches par groupe", points=0,
                starter=BOITE_STARTER,
                examples=['boite_par_deces(ic, "fraction_ejection").get_ylabel() == "fraction_ejection"'],
                check=check_boite, solution=BOITE_SOLUTION, wrong=BOITE_WRONG,
            ),
            Exercise(
                key="taux-deces-groupe", title="Le taux de décès par groupe", points=0,
                starter=TAUX_STARTER,
                examples=['taux_deces(ic, "anemie")  # anemie 0 → 0.143, 1 → 0.8'],
                check=check_taux, solution=TAUX_SOLUTION, wrong=TAUX_WRONG,
            ),
            Exercise(
                key="biais-suivi", kind="choice",
                title="suivi_jours est très corrélé au décès : pourquoi n'est-ce pas un facteur de risque ?",
                points=0, choices=BIAIS_CHOICES, check=check_biais,
                solution=BIAIS_CHOICES[1], wrong=[BIAIS_CHOICES[0], BIAIS_CHOICES[2]],
            ),
            # ---- scored, exercices-s6.md
            Exercise(
                key="courbe-fc", title="La fréquence cardiaque d'un patient", points=1,
                starter=FC_STARTER,
                examples=['tracer_fc(vitaux, "R01").get_title()  # contient "R01"'],
                check=check_fc, solution=FC_SOLUTION, wrong=FC_WRONG,
            ),
            Exercise(
                key="constantes-grille", title="Les quatre constantes d'un patient sur une grille 2 × 2",
                points=2, starter=CONSTANTES_STARTER,
                examples=['fig, axes = tracer_constantes(vitaux, "R02")  # axes.shape == (2, 2)'],
                check=check_constantes, solution=CONSTANTES_SOLUTION, wrong=CONSTANTES_WRONG,
            ),
            Exercise(
                key="spo2-deteriores", title="Les patients dont la SpO2 passe sous le seuil", points=1,
                starter=DETERIORES_STARTER,
                examples=['patients_deteriores(vitaux) == ["R02", "R04"]'],
                check=check_deteriores, solution=DETERIORES_SOLUTION, wrong=DETERIORES_WRONG,
            ),
            Exercise(
                key="erreur-subplots", title="Trouvez l'erreur : un tableau d'Axes", points=1,
                starter=ERREUR_STARTER,
                examples=["fc_et_temperature(p).shape == (2,)"],
                check=check_erreur, solution=ERREUR_SOLUTION, wrong=ERREUR_WRONG,
            ),
            Exercise(
                key="covid-national", title="COVID-19 : la courbe nationale et son pic", points=1,
                starter=NATIONAL_STARTER,
                examples=['national_par_jour(covid)["hosp"].iloc[0] == 4100'],
                check=check_national, solution=NATIONAL_SOLUTION, wrong=NATIONAL_WRONG,
            ),
            Exercise(
                key="deces-glissants", title="Décès quotidiens et moyenne glissante", points=1,
                starter=GLISSANTS_STARTER,
                examples=["deces_glissants(covid).isna().sum() == 7"],
                check=check_glissants, solution=GLISSANTS_SOLUTION, wrong=GLISSANTS_WRONG,
            ),
            Exercise(
                key="correlation-deces", title="La variable la plus corrélée au décès (Spearman)",
                points=1, starter=CORR_STARTER,
                examples=['variable_la_plus_correlee(ic)  # un nom de colonne, par exemple "age"'],
                check=check_corr, solution=CORR_SOLUTION, wrong=CORR_WRONG,
            ),
            Exercise(
                key="p-valeur-anemie", kind="choice",
                title="Anémie et décès : χ², p ≈ 0,31. Que conclure ?", points=1,
                choices=PVALEUR_CHOICES, check=check_pvaleur, solution=PVALEUR_CHOICES[1],
                wrong=[PVALEUR_CHOICES[0], PVALEUR_CHOICES[2], PVALEUR_CHOICES[3]],
            ),
        ]
