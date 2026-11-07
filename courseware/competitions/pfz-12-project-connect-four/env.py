"""Python from Zero — Module 12 (Project: Connect Four): the module's exercise_v1 set.

The project itself is the course's Connect Four tournament (a flex_v1 challenge,
competitions/pfz-connect-four/, a copy of challenge 65 PettingZoo
connect_four_v3). This set holds the practice exercises of the four project
lessons and the scored check on the game helpers (`valid-moves`, `drop-row`,
`is-winning`, docs/plan_python_course.md row 12, plus `play-move` and
`winning-move`), embedded in check.md.

Every helper works on the board exactly as the tournament agent receives it:
the observation, a NumPy array of shape (6, 7, 2) and dtype int8;
`observation[:, :, 0]` holds the tokens of the player to move ("me"),
`observation[:, :, 1]` the opponent's; row 0 is the top row, row 5 the bottom.
Boards are drawn as six strings of seven characters (`X` = channel 0,
`O` = channel 1, `.` = empty) and built grader-side by `board()`; the array is
sent to the student's function and an array result comes back as an ndarray.
"""
from __future__ import annotations

import numpy as np

from exercisekit import Exercise

ROWS, COLS = 6, 7


def board(*rows: str) -> np.ndarray:
    """The (6, 7, 2) int8 observation drawn by six rows of seven characters."""
    assert len(rows) == ROWS and all(len(r) == COLS for r in rows), "a board is 6 rows of 7"
    obs = np.zeros((ROWS, COLS, 2), dtype=np.int8)
    for r, line in enumerate(rows):
        for c, ch in enumerate(line):
            if ch == "X":
                obs[r, c, 0] = 1
            elif ch == "O":
                obs[r, c, 1] = 1
    return obs


def drawn(obs: np.ndarray) -> str:
    """The board as text, for messages: one line per row, row 0 first."""
    lines = []
    for r in range(ROWS):
        lines.append("".join("X" if obs[r, c, 0] else "O" if obs[r, c, 1] else "."
                             for c in range(COLS)))
    return "\n" + "\n".join(lines) + "\n"


def _as_int_list(student, got, what: str) -> list:
    """A list (or 1-D array) of ints, as a plain list."""
    if isinstance(got, np.ndarray):
        got = got.tolist()
    assert isinstance(got, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in got), (
        f"{what}: return a list of column numbers (ints), got {student.typename(got)} {got!r:.120}"
    )
    return got


EMPTY = board(".......", ".......", ".......", ".......", ".......", ".......")

# Midgame position used in several checks (X to move).
MIDGAME = board(
    ".......",
    "...O...",
    "...X...",
    "..OX...",
    "..XO.O.",
    ".XOXXO.",
)

# Columns 1 and 4 full, the others free.
TWO_FULL = board(
    ".X..O..",
    ".O..X..",
    ".X..O..",
    ".O..X..",
    ".X..O..",
    ".O..X.X",
)

FULL_BOARD = board(
    "XOXOXOX",
    "XOXOXOX",
    "OXOXOXO",
    "OXOXOXO",
    "XOXOXOX",
    "XOXOXOX",
)


# =========================================================================== #
#  Practice — lesson "The Game"
# =========================================================================== #

# --------------------------------------------------------------------------- #
# P1. From the observation to a grid of 0 / 1 / 2
# --------------------------------------------------------------------------- #

TO_GRID_STARTER = """\
import numpy as np


def to_grid(observation):
    # observation: array of shape (6, 7, 2)
    # Return a 6 x 7 grid (list of lists or array): 0 = empty,
    # 1 = my token (channel 0), 2 = opponent's token (channel 1).
    ...
"""

TO_GRID_SOLUTION = """\
import numpy as np


def to_grid(observation):
    return observation[:, :, 0] + 2 * observation[:, :, 1]
"""

TO_GRID_WRONG = [
    # channels swapped
    "import numpy as np\n\n\ndef to_grid(observation):\n"
    "    return 2 * observation[:, :, 0] + observation[:, :, 1]\n",
    # only my tokens
    "import numpy as np\n\n\ndef to_grid(observation):\n    return observation[:, :, 0]\n",
    # rows and columns swapped
    "import numpy as np\n\n\ndef to_grid(observation):\n"
    "    return (observation[:, :, 0] + 2 * observation[:, :, 1]).T\n",
]


def _grid(obs):
    return (obs[:, :, 0] + 2 * obs[:, :, 1]).astype(int)


def check_to_grid(student):
    to_grid = student.function("to_grid")
    for obs, name in ((MIDGAME, "a midgame board"), (TWO_FULL, "a board with two full columns"),
                      (EMPTY, "the empty board")):
        got = to_grid(obs)
        assert isinstance(got, (list, np.ndarray)), (
            f"to_grid of {name}: return a list of lists or an array, got {student.typename(got)}"
        )
        got = np.array(got, dtype=object)
        expected = _grid(obs)
        assert got.shape == (ROWS, COLS), (
            f"to_grid of {name}: expected 6 rows of 7 values, got shape {got.shape}"
        )
        assert (got == expected).all(), (
            f"to_grid of {name}:{drawn(obs)}expected {expected.tolist()}\ngot {got.tolist()}"
        )


# --------------------------------------------------------------------------- #
# P2. Where does a token land? (kind choice)
# --------------------------------------------------------------------------- #

ROW_CHOICES = ["row 0", "row 3", "row 5", "row 6"]


def check_landing_row(answer: str):
    assert answer == "row 5", (
        "row 0 is the top of the board and row 5 the bottom: in an empty column the "
        "token falls to row 5"
    )


# =========================================================================== #
#  Practice — lesson "A Rule-Based Agent"
# =========================================================================== #

# --------------------------------------------------------------------------- #
# P3. Prefer the centre
# --------------------------------------------------------------------------- #

CENTER_STARTER = """\
def prefer_center(moves):
    # moves: a non-empty list of playable columns (ints from 0 to 6)
    # Return the one closest to the centre column 3; between two columns
    # at the same distance, the smaller one.
    ...
"""

CENTER_SOLUTION = """\
def prefer_center(moves):
    return min(moves, key=lambda col: (abs(col - 3), col))
"""

CENTER_WRONG = [
    # the middle of the list, not the column closest to 3
    "def prefer_center(moves):\n    return moves[len(moves) // 2]\n",
    # ties broken towards the larger column
    "def prefer_center(moves):\n    return min(moves, key=lambda col: (abs(col - 3), -col))\n",
    # closest to the centre without abs: always the largest column below 3
    "def prefer_center(moves):\n    return min(moves, key=lambda col: 3 - col if col <= 3 else 9)\n",
]


def check_center(student):
    prefer_center = student.function("prefer_center")
    cases = [
        ([0, 1, 2, 3, 4, 5, 6], 3),
        ([0, 1, 2, 4, 5, 6], 2),
        ([5, 6], 5),
        ([0, 1, 5, 6], 1),
        ([6], 6),
        ([4, 6, 0], 4),
    ]
    for moves, expected in cases:
        got = prefer_center(moves)
        assert got == expected, f"prefer_center({moves}): expected {expected}, got {got!r}"


# --------------------------------------------------------------------------- #
# P4. Win or block? (kind choice)
# --------------------------------------------------------------------------- #

WIN_BLOCK_CHOICES = ["2", "5", "3", "any of them"]


def check_win_or_block(answer: str):
    assert answer == "2", (
        "winning now ends the game: column 2. Blocking column 5 only matters if the game "
        "goes on, and it does not after a win."
    )


# =========================================================================== #
#  Practice — lesson "Testing the Agent"
# =========================================================================== #

# --------------------------------------------------------------------------- #
# P5. Tests that catch broken versions of drop_row (exercise type "test")
# --------------------------------------------------------------------------- #

DROP_ROW_REFERENCE = """\
def drop_row(observation, col):
    for row in range(5, -1, -1):
        if observation[row, col, 0] == 0 and observation[row, col, 1] == 0:
            return row
    return None
"""

DROP_ROW_MUTANTS = [
    # scans from the top: the first empty cell from above
    "def drop_row(observation, col):\n    for row in range(6):\n"
    "        if observation[row, col, 0] == 0 and observation[row, col, 1] == 0:\n"
    "            return row\n    return None\n",
    # looks at my tokens only: an opponent's token is seen as empty
    "def drop_row(observation, col):\n    for row in range(5, -1, -1):\n"
    "        if observation[row, col, 0] == 0:\n            return row\n    return None\n",
    # off by one: row 0 is never checked
    "def drop_row(observation, col):\n    for row in range(5, 0, -1):\n"
    "        if observation[row, col, 0] == 0 and observation[row, col, 1] == 0:\n"
    "            return row\n    return None\n",
]

DROP_TESTS_STARTER = """\
import numpy as np


def empty_board():
    return np.zeros((6, 7, 2), dtype=np.int8)


def test_empty_column():
    board = empty_board()
    assert drop_row(board, 3) == 5


# Add test_ functions: a column holding tokens of both players,
# a column with a single free cell at the top, a full column.
"""

DROP_TESTS_SOLUTION = """\
import numpy as np


def empty_board():
    return np.zeros((6, 7, 2), dtype=np.int8)


def test_empty_column():
    board = empty_board()
    assert drop_row(board, 3) == 5


def test_tokens_of_both_players():
    board = empty_board()
    board[5, 2, 0] = 1
    board[4, 2, 1] = 1
    assert drop_row(board, 2) == 3


def test_one_free_cell_at_the_top():
    board = empty_board()
    for row in range(1, 6):
        board[row, 0, row % 2] = 1
    assert drop_row(board, 0) == 0


def test_full_column():
    board = empty_board()
    for row in range(6):
        board[row, 6, row % 2] = 1
    assert drop_row(board, 6) is None
"""

DROP_TESTS_WRONG = [
    # only the given test: catches the top-down scan, nothing else
    DROP_TESTS_STARTER,
    # a wrong expectation: fails on the correct drop_row
    "import numpy as np\n\n\ndef test_empty_column():\n"
    "    board = np.zeros((6, 7, 2), dtype=np.int8)\n    assert drop_row(board, 3) == 0\n",
    # my tokens only: misses the mutant that ignores the opponent
    "import numpy as np\n\n\ndef test_column():\n"
    "    board = np.zeros((6, 7, 2), dtype=np.int8)\n    assert drop_row(board, 3) == 5\n"
    "    for row in range(1, 6):\n        board[row, 3, 0] = 1\n"
    "    assert drop_row(board, 3) == 0\n    board[0, 3, 0] = 1\n"
    "    assert drop_row(board, 3) is None\n",
]

DROP_MUTANT_HINTS = [
    "a drop_row that scans from the top (it answers 0 for an empty column)",
    "a drop_row that only looks at channel 0 and treats the opponent's tokens as empty cells",
    "a drop_row whose loop is range(5, 0, -1): it never checks row 0",
]


def check_drop_tests(student):
    ref = student.run_tests(impl=DROP_ROW_REFERENCE)
    assert ref.names, "write at least one function whose name starts with test_"
    failing = [f"{r.name}: {r.message or r.outcome}" for r in ref.results if r.outcome != "passed"]
    assert ref.all_passed, (
        "your tests must pass on a correct drop_row, but these fail: " + "; ".join(failing)
    )
    for mutant, hint in zip(DROP_ROW_MUTANTS, DROP_MUTANT_HINTS):
        assert student.run_tests(impl=mutant).any_failed, (
            f"your tests all pass on a broken version: {hint}. Add a test that catches it."
        )


# =========================================================================== #
#  Practice — lesson "Looking Ahead: Search"
# =========================================================================== #

# --------------------------------------------------------------------------- #
# P6. Minimax on a tree of nested lists
# --------------------------------------------------------------------------- #

MINIMAX_STARTER = """\
def minimax(node, maximizing):
    # node: a number (a final position's value) or a list of child nodes
    # maximizing: True if the player to move at this node takes the max,
    # False if they take the min. The players alternate at each level.
    ...
"""

MINIMAX_SOLUTION = """\
def minimax(node, maximizing):
    if not isinstance(node, list):
        return node
    values = [minimax(child, not maximizing) for child in node]
    return max(values) if maximizing else min(values)
"""

MINIMAX_WRONG = [
    # the players do not alternate: max at every level
    "def minimax(node, maximizing):\n    if not isinstance(node, list):\n        return node\n"
    "    values = [minimax(child, maximizing) for child in node]\n"
    "    return max(values) if maximizing else min(values)\n",
    # max and min swapped
    "def minimax(node, maximizing):\n    if not isinstance(node, list):\n        return node\n"
    "    values = [minimax(child, not maximizing) for child in node]\n"
    "    return min(values) if maximizing else max(values)\n",
]


def check_minimax(student):
    minimax = student.function("minimax")
    cases = [
        ([[3, 5], [2, 9]], True, 3),
        ([[3, 5], [2, 9]], False, 5),
        (7, True, 7),
        ([[[1, 8], [4]], [[6, 2], [9, 0]]], True, 6),
        ([4, -2, 10], False, -2),
    ]
    for tree, maximizing, expected in cases:
        got = minimax(tree, maximizing)
        assert got == expected, f"minimax({tree}, {maximizing}): expected {expected}, got {got!r}"


# --------------------------------------------------------------------------- #
# P7. Predict a minimax value (kind text)
# --------------------------------------------------------------------------- #

def check_minimax_value(answer: str):
    assert answer.strip().rstrip(".") == "5", (
        "the opponent takes the min of each branch: 4, 1 and 5; then you take the max of "
        "those: 5"
    )


# =========================================================================== #
#  Scored check (check.md)
# =========================================================================== #

# --------------------------------------------------------------------------- #
# 1. valid-moves
# --------------------------------------------------------------------------- #

VALID_STARTER = """\
import numpy as np


def valid_moves(observation):
    # observation: array of shape (6, 7, 2), row 0 at the top
    # Return the list of columns (ints, in increasing order) where a
    # token can still be dropped: the top cell is empty in both channels.
    ...
"""

VALID_SOLUTION = """\
import numpy as np


def valid_moves(observation):
    moves = []
    for col in range(7):
        if observation[0, col, 0] == 0 and observation[0, col, 1] == 0:
            moves.append(col)
    return moves
"""

VALID_WRONG = [
    # the 0 / 1 flags, not the column numbers
    "import numpy as np\n\n\ndef valid_moves(observation):\n"
    "    return [int(observation[0, c, 0] == 0 and observation[0, c, 1] == 0) for c in range(7)]\n",
    # looks at my tokens only
    "import numpy as np\n\n\ndef valid_moves(observation):\n"
    "    return [c for c in range(7) if observation[0, c, 0] == 0]\n",
    # looks at the bottom row instead of the top row
    "import numpy as np\n\n\ndef valid_moves(observation):\n"
    "    return [c for c in range(7) if observation[5, c, 0] == 0 and observation[5, c, 1] == 0]\n",
]


def check_valid_moves(student):
    valid_moves = student.function("valid_moves")
    cases = [
        (EMPTY, [0, 1, 2, 3, 4, 5, 6], "the empty board"),
        (TWO_FULL, [0, 2, 3, 5, 6], "a board where columns 1 and 4 are full"),
        (MIDGAME, [0, 1, 2, 3, 4, 5, 6], "a midgame board"),
        (board("XOX.OXO", "OXO.XOX", "XOX.OXO", "OXOXXOX", "XOXOOXO", "OXOXXOX"), [3],
         "a board where only column 3 is free"),
        (FULL_BOARD, [], "a full board"),
    ]
    for obs, expected, name in cases:
        got = _as_int_list(student, valid_moves(obs), f"valid_moves of {name}")
        assert got == expected, f"valid_moves of {name}:{drawn(obs)}expected {expected}, got {got}"


# --------------------------------------------------------------------------- #
# 2. drop-row
# --------------------------------------------------------------------------- #

DROP_STARTER = """\
import numpy as np


def drop_row(observation, col):
    # Return the row where a token dropped in column col lands: the
    # lowest empty cell of that column (rows go from 0 at the top to
    # 5 at the bottom). Return None if the column is full.
    ...
"""

DROP_SOLUTION = DROP_ROW_REFERENCE


def check_drop_row(student):
    drop_row = student.function("drop_row")
    cases = [
        (EMPTY, 3, 5, "the empty board"),
        (MIDGAME, 3, 0, "the midgame board: column 3 has one free cell left, at the top"),
        (MIDGAME, 2, 2, "the midgame board: column 2 holds tokens of both players"),
        (MIDGAME, 5, 3, "the midgame board"),
        (MIDGAME, 6, 5, "the midgame board: column 6 is empty"),
        (TWO_FULL, 1, None, "a board whose column 1 is full"),
    ]
    for obs, col, expected, name in cases:
        got = drop_row(obs, col)
        assert got == expected and (got is None) == (expected is None), (
            f"drop_row(board, {col}) with {name}:{drawn(obs)}expected {expected}, got {got!r}"
        )


DROP_WRONG = DROP_ROW_MUTANTS


# --------------------------------------------------------------------------- #
# 3. play-move
# --------------------------------------------------------------------------- #

PLAY_STARTER = """\
import numpy as np


def drop_row(observation, col):
    # your drop_row from the exercise above
    ...


def play_move(observation, col, channel):
    # Return a NEW array: a copy of observation with one token of
    # channel (0 = me, 1 = opponent) added where it lands in column col.
    # Do not modify observation. Raise ValueError if the column is full.
    ...
"""

PLAY_SOLUTION = DROP_ROW_REFERENCE + """

def play_move(observation, col, channel):
    row = drop_row(observation, col)
    if row is None:
        raise ValueError(f"column {col} is full")
    new = observation.copy()
    new[row, col, channel] = 1
    return new
"""

PLAY_WRONG = [
    # the token is placed at the top of the column
    DROP_ROW_REFERENCE + "\n\ndef play_move(observation, col, channel):\n"
    "    if drop_row(observation, col) is None:\n        raise ValueError(\"full\")\n"
    "    new = observation.copy()\n    new[0, col, channel] = 1\n    return new\n",
    # both channels set
    DROP_ROW_REFERENCE + "\n\ndef play_move(observation, col, channel):\n"
    "    row = drop_row(observation, col)\n    if row is None:\n        raise ValueError(\"full\")\n"
    "    new = observation.copy()\n    new[row, col] = 1\n    return new\n",
    # a full column is silently ignored
    DROP_ROW_REFERENCE + "\n\ndef play_move(observation, col, channel):\n"
    "    new = observation.copy()\n    row = drop_row(observation, col)\n"
    "    if row is not None:\n        new[row, col, channel] = 1\n    return new\n",
]


def _play(obs, col, channel):
    row = max(r for r in range(ROWS) if obs[r, col, 0] == 0 and obs[r, col, 1] == 0)
    new = obs.copy()
    new[row, col, channel] = 1
    return new


def check_play_move(student):
    play_move = student.function("play_move")
    cases = [
        (EMPTY, 3, 0, "the empty board, column 3, channel 0"),
        (MIDGAME, 2, 1, "the midgame board, column 2, channel 1"),
        (MIDGAME, 3, 0, "the midgame board, column 3 (one free cell), channel 0"),
        (TWO_FULL, 6, 1, "a board with one token in column 6, column 6, channel 1"),
    ]
    for obs, col, channel, name in cases:
        got = play_move(obs, col, channel)
        expected = _play(obs, col, channel)
        assert isinstance(got, np.ndarray) and got.shape == (ROWS, COLS, 2), (
            f"play_move({name}): return an array of shape (6, 7, 2), got "
            f"{student.typename(got)} {getattr(got, 'shape', '')}"
        )
        assert (got == expected).all(), (
            f"play_move({name}):{drawn(obs)}expected{drawn(expected)}got{drawn(got)}"
            + ("" if ((got == 0) | (got == 1)).all() and not (got.sum(axis=2) > 1).any()
               else "(some cell holds a token in both channels, or a value other than 0 / 1)")
        )
    try:
        with student.raises(ValueError):
            play_move(TWO_FULL, 4, 0)
    except AssertionError:
        raise AssertionError(
            f"play_move(board, 4, 0) on a board whose column 4 is full:{drawn(TWO_FULL)}"
            "expected a ValueError to be raised"
        ) from None


# --------------------------------------------------------------------------- #
# 4. is-winning (2 points)
# --------------------------------------------------------------------------- #

WIN_STARTER = """\
import numpy as np


def is_winning(observation, channel):
    # Return True if the tokens of channel (0 = me, 1 = opponent) contain
    # four in a row: horizontally, vertically or on either diagonal.
    # Return False otherwise.
    ...
"""

WIN_SOLUTION = """\
import numpy as np


def is_winning(observation, channel):
    grid = observation[:, :, channel]
    for row in range(6):
        for col in range(7):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                end_row, end_col = row + 3 * dr, col + 3 * dc
                if 0 <= end_row < 6 and 0 <= end_col < 7:
                    if all(grid[row + i * dr, col + i * dc] == 1 for i in range(4)):
                        return True
    return False
"""

WIN_WRONG = [
    # the second diagonal (going down to the left) is forgotten
    WIN_SOLUTION.replace("(1, 1), (1, -1)", "(1, 1)"),
    # bounds off by one: a line ending in the last column or row is missed
    WIN_SOLUTION.replace("0 <= end_row < 6 and 0 <= end_col < 7",
                         "0 <= end_row < 5 and 0 <= end_col < 6"),
    # the channel is ignored: any token counts
    WIN_SOLUTION.replace("grid = observation[:, :, channel]",
                         "grid = observation[:, :, 0] + observation[:, :, 1]"),
]

WIN_CASES = [
    (board(".......", ".......", ".......", ".......", ".......", "...XXXX"), 0, True,
     "four X in the bottom row, ending in the last column"),
    (board(".......", ".......", "O......", "O......", "O..X...", "OXXX..."), 1, True,
     "four O in column 0"),
    (board(".......", ".......", "...X...", "..XO...", ".XOO...", "XOOX..."), 0, True,
     "four X on a diagonal going up to the right"),
    (board(".......", ".......", "...O...", "...XO..", "...XXO.", "..XXOXO"), 1, True,
     "four O on a diagonal going down to the right"),
    (board(".......", ".......", ".......", "XXX....", "OOO....", "XOXO..."), 0, False,
     "three X in a row only"),
    (board(".......", ".......", ".......", ".......", ".......", "XXOX..."), 0, False,
     "XXOX: four tokens in a row, not all X"),
    (board(".......", ".......", ".......", ".......", ".......", "...XXXX"), 1, False,
     "four X in a row, asked for channel 1 (O)"),
    (board("...O...", "..O....", ".O.....", "O......", "XX.....", "XXX...."), 1, True,
     "four O on a diagonal touching the top row"),
    (EMPTY, 0, False, "the empty board"),
]


def check_is_winning(student):
    is_winning = student.function("is_winning")
    for obs, channel, expected, name in WIN_CASES:
        got = is_winning(obs, channel)
        assert isinstance(got, bool), (
            f"is_winning: return True or False, got {student.typename(got)} {got!r:.80}"
        )
        assert got is expected, (
            f"is_winning(board, {channel}) with {name}:{drawn(obs)}expected {expected}, got {got}"
        )


# --------------------------------------------------------------------------- #
# 5. winning-move (2 points)
# --------------------------------------------------------------------------- #

WMOVE_STARTER = """\
import numpy as np

# Copy here your valid_moves, drop_row, play_move and is_winning
# from the exercises above.


def winning_move(observation, channel):
    # Return the smallest column where dropping a token of channel wins
    # the game at once, or None if no column wins.
    ...
"""

HELPERS = VALID_SOLUTION + "\n\n" + DROP_ROW_REFERENCE + PLAY_SOLUTION[len(DROP_ROW_REFERENCE):] \
    + "\n\n" + WIN_SOLUTION.replace("import numpy as np\n\n\n", "")

WMOVE_SOLUTION = HELPERS + """

def winning_move(observation, channel):
    for col in valid_moves(observation):
        if is_winning(play_move(observation, col, channel), channel):
            return col
    return None
"""

WMOVE_WRONG = [
    # the first playable column, without testing the win
    HELPERS + "\n\ndef winning_move(observation, channel):\n"
    "    moves = valid_moves(observation)\n    return moves[0] if moves else None\n",
    # the largest winning column instead of the smallest
    HELPERS + "\n\ndef winning_move(observation, channel):\n    found = None\n"
    "    for col in valid_moves(observation):\n"
    "        if is_winning(play_move(observation, col, channel), channel):\n"
    "            found = col\n    return found\n",
    # always plays and tests channel 0
    HELPERS + "\n\ndef winning_move(observation, channel):\n"
    "    for col in valid_moves(observation):\n"
    "        if is_winning(play_move(observation, col, 0), 0):\n"
    "            return col\n    return None\n",
    # play_move without .copy(): every column tried leaves its token on the board
    HELPERS.replace("    new = observation.copy()\n", "    new = observation\n")
    + "\n\ndef winning_move(observation, channel):\n"
    "    for col in valid_moves(observation):\n"
    "        if is_winning(play_move(observation, col, channel), channel):\n"
    "            return col\n    return None\n",
]

WMOVE_CASES = [
    (board(".......", ".......", ".......", ".......", "OOO....", "XXX...."), 0, 3,
     "X has three in the bottom row"),
    (board(".......", ".......", ".......", ".......", "OOO....", "XXX...."), 1, None,
     "O has three in row 4, but column 3 is empty: a token there falls to row 5"),
    (board(".......", ".......", ".......", "O......", "O.....X", "O....XX"), 1, 0,
     "O has three in column 0"),
    (board(".......", ".......", ".......", ".......", ".......", ".XX.X.."), 0, 3,
     "X wins only in column 3"),
    (board(".......", ".......", ".......", ".......", ".......", "XX.X.XX"), 0, 2,
     "X wins in column 2 and in column 4: the smallest is 2"),
    (board(".......", ".......", ".......", ".......", ".......", "XX....."), 0, None,
     "X has only two in the bottom row, so no column wins (if your play_move changes "
     "the board it receives instead of a copy, the tokens of the columns tried before "
     "stay on it)"),
    (MIDGAME, 0, None, "the midgame board (no immediate win for X)"),
]


def _winning_move(obs, channel):
    for col in range(COLS):
        if obs[0, col, 0] == 0 and obs[0, col, 1] == 0:
            new = _play(obs, col, channel)
            if _is_win(new[:, :, channel]):
                return col
    return None


def _is_win(grid) -> bool:
    for r in range(ROWS):
        for c in range(COLS):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                if 0 <= r + 3 * dr < ROWS and 0 <= c + 3 * dc < COLS:
                    if all(grid[r + i * dr, c + i * dc] for i in range(4)):
                        return True
    return False


def check_winning_move(student):
    winning_move = student.function("winning_move")
    for obs, channel, expected, name in WMOVE_CASES:
        assert _winning_move(obs, channel) == expected, f"bad case {name}"  # the check's own data
        got = winning_move(obs, channel)
        assert got == expected and (got is None) == (expected is None), (
            f"winning_move(board, {channel}), {name}:{drawn(obs)}expected {expected}, got {got!r}"
        )


class Env:
    def __init__(self):
        pass

    def exercises(self):
        return [
            # -- practice: The Game --
            Exercise(
                key="to-grid", title="From the observation to a grid of 0, 1 and 2", points=0,
                starter=TO_GRID_STARTER,
                examples=["to_grid(observation)[5]  # bottom row, e.g. [0, 1, 2, 1, 1, 2, 0]"],
                check=check_to_grid, solution=TO_GRID_SOLUTION, wrong=TO_GRID_WRONG,
            ),
            Exercise(
                key="landing-row", kind="choice", points=0,
                title="In an empty column, in which row does a dropped token land?",
                choices=ROW_CHOICES, check=check_landing_row,
                solution="row 5", wrong=["row 0", "row 6"],
            ),
            # -- practice: A Rule-Based Agent --
            Exercise(
                key="prefer-center", title="Prefer the centre column", points=0,
                starter=CENTER_STARTER,
                examples=["prefer_center([0, 1, 2, 4, 5, 6]) == 2"],
                check=check_center, solution=CENTER_SOLUTION, wrong=CENTER_WRONG,
            ),
            Exercise(
                key="win-or-block", kind="choice", points=0,
                title="You can win in column 2; the opponent threatens column 5. Play?",
                choices=WIN_BLOCK_CHOICES, check=check_win_or_block,
                solution="2", wrong=["5", "any of them"],
            ),
            # -- practice: Testing the Agent --
            Exercise(
                key="test-drop-row", title="Write tests that catch a broken drop_row", points=0,
                starter=DROP_TESTS_STARTER,
                examples=["def test_full_column(): ...  # drop_row(board, col) is None"],
                check=check_drop_tests, solution=DROP_TESTS_SOLUTION, wrong=DROP_TESTS_WRONG,
            ),
            # -- practice: Looking Ahead: Search --
            Exercise(
                key="minimax-tree", title="Minimax on a small game tree", points=0,
                starter=MINIMAX_STARTER,
                examples=["minimax([[3, 5], [2, 9]], True) == 3"],
                check=check_minimax, solution=MINIMAX_SOLUTION, wrong=MINIMAX_WRONG,
            ),
            Exercise(
                key="minimax-value", kind="text", points=0,
                title="Predict: the minimax value of [[4, 8], [6, 1], [7, 5]]",
                check=check_minimax_value, solution="5", wrong=["8", "1", "4"],
            ),
            # -- scored check --
            Exercise(
                key="valid-moves", title="valid_moves: the playable columns", points=1,
                starter=VALID_STARTER,
                examples=["valid_moves(empty_board) == [0, 1, 2, 3, 4, 5, 6]"],
                check=check_valid_moves, solution=VALID_SOLUTION, wrong=VALID_WRONG,
            ),
            Exercise(
                key="drop-row", title="drop_row: where the token lands", points=1,
                starter=DROP_STARTER,
                examples=["drop_row(empty_board, 3) == 5"],
                check=check_drop_row, solution=DROP_SOLUTION, wrong=DROP_WRONG,
            ),
            Exercise(
                key="play-move", title="play_move: a new board with one more token", points=1,
                starter=PLAY_STARTER,
                examples=["play_move(empty_board, 3, 0)[5, 3, 0] == 1"],
                check=check_play_move, solution=PLAY_SOLUTION, wrong=PLAY_WRONG,
            ),
            Exercise(
                key="is-winning", title="is_winning: four in a row", points=2,
                starter=WIN_STARTER,
                examples=["is_winning(board_with_XXXX_in_bottom_row, 0) is True"],
                check=check_is_winning, solution=WIN_SOLUTION, wrong=WIN_WRONG,
            ),
            Exercise(
                key="winning-move", title="winning_move: a column that wins now", points=2,
                starter=WMOVE_STARTER,
                examples=["winning_move(board, 0)  # 3 when X has XXX. in the bottom row"],
                check=check_winning_move, solution=WMOVE_SOLUTION, wrong=WMOVE_WRONG,
            ),
        ]
