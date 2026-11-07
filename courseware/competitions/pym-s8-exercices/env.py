"""« Python pour la médecine », séance 8 — projet Puissance 4 : the grid helpers (exercisekit).

Source: Lab 2 of `courseware/tools/notebooks/pym_s8.py` (exercises 1, 2, 3 and 6:
`vers_grille`, `coups_valides`, `ligne_libre`, `est_gagnant`), on the board
representation of challenge 198's agent (`competitions/pym-puissance-4/`): the
observation is a `(6, 7, 2)` array, channel 0 = the player's own tokens,
channel 1 = the opponent's, row 0 at the TOP. Lab 2 turns it into a 6 x 7 grid
of ints, 0 = empty, 1 = me (MOI), 2 = the opponent (ADV).

Every exercise is scored; they are embedded in the Lab 2 lesson
(`lab-2-agent-a-regles.md`, a `kind: exercise` lesson). The checks build the
grids grader-side from text drawings and pass them as NumPy arrays.
"""
from __future__ import annotations

import numpy as np

from exercisekit import Exercise

VIDE, MOI, ADV = 0, 1, 2

CONSTANTES = """\
import numpy as np

LIGNES, COLONNES = 6, 7
VIDE, MOI, ADV = 0, 1, 2
"""


def grille(texte: str) -> np.ndarray:
    """A grid from 6 lines of text: X = me, O = the opponent, . = empty."""
    symboles = {".": VIDE, "X": MOI, "O": ADV}
    lignes = [ligne.split() for ligne in texte.strip().splitlines()]
    g = np.array([[symboles[s] for s in ligne] for ligne in lignes], dtype=int)
    assert g.shape == (6, 7)
    return g


def dessin(g) -> str:
    """The grid as text, for an assert message."""
    symboles = {VIDE: ".", MOI: "X", ADV: "O"}
    return "\n" + "\n".join(" ".join(symboles[int(v)] for v in ligne) for ligne in g)


# --------------------------------------------------------------------------- #
# 1. vers_grille : de l'observation (6, 7, 2) à la grille (Lab 2, exercice 1)
# --------------------------------------------------------------------------- #

VERS_GRILLE_STARTER = CONSTANTES + """

def vers_grille(observation):
    # observation : tableau (6, 7, 2) de 0 et 1 ; canal 0 = mes pions,
    # canal 1 = ceux de l'adversaire. Renvoyez la grille 6 x 7 d'entiers :
    # 0 = vide, 1 = moi, 2 = l'adversaire, en une opération NumPy.
    obs = np.asarray(observation)
    return ...
"""

VERS_GRILLE_SOLUTION = CONSTANTES + """

def vers_grille(observation):
    obs = np.asarray(observation)
    return (obs[:, :, 0] + 2 * obs[:, :, 1]).astype(int)
"""

VERS_GRILLE_WRONG = [
    # l'adversaire compté comme 1 : on ne distingue plus les joueurs
    CONSTANTES + "\n\ndef vers_grille(observation):\n    obs = np.asarray(observation)\n"
    "    return (obs[:, :, 0] + obs[:, :, 1]).astype(int)\n",
    # canaux inversés
    CONSTANTES + "\n\ndef vers_grille(observation):\n    obs = np.asarray(observation)\n"
    "    return (2 * obs[:, :, 0] + obs[:, :, 1]).astype(int)\n",
]


def _observation(g: np.ndarray) -> np.ndarray:
    return np.stack([g == MOI, g == ADV], axis=-1).astype(np.int8)


def check_vers_grille(student):
    vers_grille = student.function("vers_grille")
    essai = np.zeros((6, 7, 2), dtype=np.int8)
    essai[5, 3, 0] = 1
    essai[4, 3, 1] = 1
    g = vers_grille(essai)
    assert isinstance(g, np.ndarray), f"vers_grille doit renvoyer un tableau NumPy, obtenu {type(g).__name__}"
    assert g.shape == (6, 7), f"la grille doit être de forme (6, 7), obtenu {g.shape}"
    assert g[5, 3] == MOI and g[4, 3] == ADV and g.sum() == 3, (
        "un pion à moi en bas de la colonne 3 (canal 0) et un pion adverse juste au-dessus (canal 1) : "
        f"attendu grille[5, 3] == 1 et grille[4, 3] == 2, obtenu {int(g[5, 3])} et {int(g[4, 3])}"
    )
    attendu = grille("""
        . . . . . . .
        . . . . . . .
        . . . X . . .
        . . O O . . .
        . X O X . . .
        X O O X X . O
    """)
    g = vers_grille(_observation(attendu))
    assert isinstance(g, np.ndarray) and g.shape == (6, 7) and (g == attendu).all(), \
        f"sur cette position, grille attendue :{dessin(attendu)}"
    g = vers_grille(_observation(attendu).tolist())
    assert isinstance(g, np.ndarray) and (g == attendu).all(), \
        "l'observation peut arriver en liste de listes : np.asarray la convertit"


# --------------------------------------------------------------------------- #
# 2. coups_valides (Lab 2, exercice 2)
# --------------------------------------------------------------------------- #

COUPS_STARTER = CONSTANTES + """

def coups_valides(grille):
    # La liste des colonnes jouables, dans l'ordre : celles dont la case
    # du HAUT (ligne 0) est vide.
    ...
"""

COUPS_SOLUTION = CONSTANTES + """

def coups_valides(grille):
    return [col for col in range(COLONNES) if grille[0, col] == VIDE]
"""

COUPS_WRONG = [
    # la ligne du bas au lieu de celle du haut
    CONSTANTES + "\n\ndef coups_valides(grille):\n"
    "    return [col for col in range(COLONNES) if grille[5, col] == VIDE]\n",
    # les valeurs de la ligne du haut au lieu des indices des colonnes
    CONSTANTES + "\n\ndef coups_valides(grille):\n"
    "    return [v for v in grille[0] if v == VIDE]\n",
]


def _int_list(r):
    if isinstance(r, np.ndarray):
        r = r.tolist()
    return r


def check_coups(student):
    coups_valides = student.function("coups_valides")
    vide = np.zeros((6, 7), dtype=int)
    r = _int_list(coups_valides(vide))
    assert isinstance(r, list), f"coups_valides doit renvoyer une liste, obtenu {type(r).__name__}"
    assert r == [0, 1, 2, 3, 4, 5, 6], f"grille vide : toutes les colonnes, [0, 1, ..., 6] ; obtenu {r}"
    pleines = np.zeros((6, 7), dtype=int)
    pleines[:, 0] = [MOI, ADV] * 3
    pleines[:, 6] = [ADV, MOI] * 3
    r = _int_list(coups_valides(pleines))
    assert r == [1, 2, 3, 4, 5], f"colonnes 0 et 6 pleines : [1, 2, 3, 4, 5] attendu, obtenu {r}"
    g = grille("""
        . X . O . . X
        . O . X . . O
        O X . O . . X
        X O . X . . O
        O X X O . O X
        X O O X X O X
    """)
    r = _int_list(coups_valides(g))
    assert r == [0, 2, 4, 5], f"sur cette position :{dessin(g)}\nattendu [0, 2, 4, 5], obtenu {r}"


# --------------------------------------------------------------------------- #
# 3. ligne_libre : où tombe le pion (Lab 2, exercice 3)
# --------------------------------------------------------------------------- #

LIGNE_STARTER = CONSTANTES + """

def ligne_libre(grille, col):
    # La ligne où tombe un pion lâché dans col : la case vide la plus BASSE.
    # Parcourez les lignes de 5 à 0 ; renvoyez None si la colonne est pleine.
    ...
"""

LIGNE_SOLUTION = CONSTANTES + """

def ligne_libre(grille, col):
    for ligne in range(LIGNES - 1, -1, -1):
        if grille[ligne, col] == VIDE:
            return ligne
    return None
"""

LIGNE_WRONG = [
    # du haut vers le bas : la première case vide, pas la plus basse
    CONSTANTES + "\n\ndef ligne_libre(grille, col):\n"
    "    for ligne in range(LIGNES):\n"
    "        if grille[ligne, col] == VIDE:\n            return ligne\n    return None\n",
    # range(LIGNES - 1, 0, -1) s'arrête avant la ligne 0
    CONSTANTES + "\n\ndef ligne_libre(grille, col):\n"
    "    for ligne in range(LIGNES - 1, 0, -1):\n"
    "        if grille[ligne, col] == VIDE:\n            return ligne\n    return None\n",
    # -1 au lieu de None pour une colonne pleine
    CONSTANTES + "\n\ndef ligne_libre(grille, col):\n"
    "    for ligne in range(LIGNES - 1, -1, -1):\n"
    "        if grille[ligne, col] == VIDE:\n            return ligne\n    return -1\n",
]


def check_ligne(student):
    ligne_libre = student.function("ligne_libre")
    vide = np.zeros((6, 7), dtype=int)
    r = ligne_libre(vide, 3)
    assert r == 5, f"grille vide, colonne 3 : le pion tombe tout en bas, ligne 5 ; obtenu {r!r}"
    g = grille("""
        . . . . . . X
        . . . . . . O
        . . . . . . X
        . . . . . . O
        . . . O . . X
        . . O X X . O
    """)
    for col, attendu in ((3, 3), (2, 4), (0, 5), (4, 4), (6, None)):
        r = ligne_libre(g, col)
        assert r == attendu, f"sur cette position :{dessin(g)}\ncolonne {col} : attendu {attendu!r}, obtenu {r!r}"
    presque = grille("""
        . . . . . . .
        X . . . . . .
        O . . . . . .
        X . . . . . .
        O . . . . . .
        X . . . . . .
    """)
    r = ligne_libre(presque, 0)
    assert r == 0, f"colonne 0 avec cinq pions : il reste la ligne 0, tout en haut ; obtenu {r!r}"


# --------------------------------------------------------------------------- #
# 4. est_gagnant : quatre pions alignés (Lab 2, exercices 5 et 6) — 1 point
# --------------------------------------------------------------------------- #

GAGNANT_STARTER = CONSTANTES + """

def est_gagnant(grille, joueur):
    # True si joueur a quatre pions alignés quelque part sur la grille :
    # horizontalement, verticalement ou dans l'une des deux diagonales.
    # Sinon False.
    ...
"""

GAGNANT_SOLUTION = CONSTANTES + """

def construire_fenetres():
    fenetres = []
    for ligne in range(LIGNES):
        for col in range(COLONNES):
            for dl, dc in [(0, 1), (1, 0), (1, 1), (-1, 1)]:
                cases = [(ligne + k * dl, col + k * dc) for k in range(4)]
                if all(0 <= l < LIGNES and 0 <= c < COLONNES for l, c in cases):
                    fenetres.append(cases)
    return fenetres


FENETRES = construire_fenetres()


def est_gagnant(grille, joueur):
    for fenetre in FENETRES:
        if all(grille[l, c] == joueur for l, c in fenetre):
            return True
    return False
"""


def _gagnant_wrong(directions: str, plage_col: str = "range(COLONNES)") -> str:
    return CONSTANTES + (
        "\n\ndef est_gagnant(grille, joueur):\n"
        "    for ligne in range(LIGNES):\n"
        f"        for col in {plage_col}:\n"
        f"            for dl, dc in {directions}:\n"
        "                cases = [(ligne + k * dl, col + k * dc) for k in range(4)]\n"
        "                if all(0 <= l < LIGNES and 0 <= c < COLONNES for l, c in cases):\n"
        "                    if all(grille[l, c] == joueur for l, c in cases):\n"
        "                        return True\n"
        "    return False\n"
    )


GAGNANT_WRONG = [
    # sans les diagonales
    _gagnant_wrong("[(0, 1), (1, 0)]"),
    # une seule diagonale
    _gagnant_wrong("[(0, 1), (1, 0), (1, 1)]"),
    # les départs s'arrêtent trop tôt : range(COLONNES - 4) oublie la colonne 3
    _gagnant_wrong("[(0, 1), (1, 0), (1, 1), (-1, 1)]", "range(COLONNES - 4)"),
    # la grille aplatie : quatre pions qui « continuent » sur la ligne suivante
    CONSTANTES + "\n\ndef est_gagnant(grille, joueur):\n"
    "    cases = list(grille.flatten())\n"
    "    for i in range(len(cases) - 3):\n"
    "        if cases[i:i + 4] == [joueur] * 4:\n            return True\n"
    "    for col in range(COLONNES):\n"
    "        for ligne in range(LIGNES - 3):\n"
    "            if all(grille[ligne + k, col] == joueur for k in range(4)):\n"
    "                return True\n"
    "    return False\n",
]

POSITIONS = {
    "horizontale": ("""
        . . . . . . .
        . . . . . . .
        . . . . . . .
        . . . . . . .
        . O O O . . .
        . X X X X . .
    """, True, False),
    "verticale": ("""
        . . . . . . .
        . . . . . . .
        . . . . . O .
        . . . . . O .
        . X X . . O .
        . X X . X O .
    """, False, True),
    "diagonale ↗": ("""
        . . . . . . .
        . . . . . . .
        . . . X . . .
        . . X O . . .
        . X O O . . .
        X O O X . . .
    """, True, False),
    "diagonale ↘": ("""
        . . . . . . .
        . . . . . . .
        O . . . . . .
        X O . . . . .
        X X O . . . .
        X O X O . . .
    """, False, True),
    "horizontale au bord droit, en haut": ("""
        . . . O O O O
        . . . X X X O
        . . . O X X X
        . . . X O O X
        . . . O X X O
        . . . X O X X
    """, False, True),
    "diagonale ↘ qui finit en bas à droite": ("""
        . . . . . . .
        . . . . . . .
        . . . X . . .
        . . . O X . .
        . . . O O X .
        . . O O X O X
    """, True, False),
    "trois seulement, et un faux alignement à cheval sur deux lignes": ("""
        . . . . . . .
        . . . . . . .
        . . . . . . .
        . . . . . . .
        O . . . . X X
        X X O X X X O
    """, False, False),
    "aucun alignement, grille presque pleine": ("""
        . O X X O X X
        O O X O X O O
        O X O X O O X
        O X O O X X X
        X O X X X O O
        X O O O X X O
    """, False, False),
}


def check_gagnant(student):
    est_gagnant = student.function("est_gagnant")
    r = est_gagnant(np.zeros((6, 7), dtype=int), MOI)
    assert r is False, f"grille vide : personne n'a gagné, False attendu, obtenu {r!r}"
    for nom, (texte, moi, adv) in POSITIONS.items():
        g = grille(texte)
        for joueur, attendu, qui in ((MOI, moi, "X (MOI)"), (ADV, adv, "O (ADV)")):
            r = est_gagnant(g, joueur)
            assert r is attendu, (
                f"position « {nom} » :{dessin(g)}\nest_gagnant(grille, {joueur}) pour {qui} : "
                f"attendu {attendu}, obtenu {r!r}"
            )


class Env:
    def __init__(self):
        pass

    def exercises(self):
        return [
            Exercise(
                key="vers-grille", title="vers_grille : de l'observation à la grille", points=1,
                starter=VERS_GRILLE_STARTER,
                examples=["vers_grille(observation)[5, 3] == 1  # un de mes pions en bas de la colonne 3"],
                check=check_vers_grille, solution=VERS_GRILLE_SOLUTION, wrong=VERS_GRILLE_WRONG,
            ),
            Exercise(
                key="coups-valides", title="coups_valides : les colonnes jouables", points=1,
                starter=COUPS_STARTER,
                examples=["coups_valides(np.zeros((6, 7), dtype=int)) == [0, 1, 2, 3, 4, 5, 6]"],
                check=check_coups, solution=COUPS_SOLUTION, wrong=COUPS_WRONG,
            ),
            Exercise(
                key="ligne-de-chute", title="ligne_libre : où tombe le pion", points=1,
                starter=LIGNE_STARTER,
                examples=["ligne_libre(np.zeros((6, 7), dtype=int), 3) == 5"],
                check=check_ligne, solution=LIGNE_SOLUTION, wrong=LIGNE_WRONG,
            ),
            Exercise(
                key="est-gagnant", title="est_gagnant : quatre pions alignés", points=1,
                starter=GAGNANT_STARTER,
                examples=["est_gagnant(np.zeros((6, 7), dtype=int), MOI) is False"],
                check=check_gagnant, solution=GAGNANT_SOLUTION, wrong=GAGNANT_WRONG,
            ),
        ]
