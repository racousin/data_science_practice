"""Python from Zero — Module 4 (Lists and Tuples): the module's exercise set (exercisekit contract).

Practice exercises (points=0) are embedded in the four content lessons right after
the concept they practise; the scored check (`moving-average`, `second-largest`,
`rotate`, `flatten-once`, `top-n`, `aliasing`, docs/plan_python_course.md row 4)
is embedded in `pfz-04-lists-and-tuples/check.md`. The list below is in lesson order.

The checks run in the grader; the student's code runs in the runner. A student's
function is a proxy: each call is an RPC and its result comes back as a plain value
(lists stay lists; a tuple comes back as a tuple, so the checks compare `list(r)`).
Every check tries at least three inputs, one of them an edge case and one not shown
in `examples`, so a hard-coded answer fails.
"""
from __future__ import annotations

import ast
import math

from exercisekit import Exercise, StudentError, forbid


def _close_list(got, expected):
    """`got` is a list of numbers each close to the one in `expected`."""
    return (isinstance(got, (list, tuple)) and len(got) == len(expected)
            and all(isinstance(g, (int, float)) and math.isclose(g, e, abs_tol=1e-9)
                    for g, e in zip(got, expected)))


def _call(fn, call: str, *args):
    """`fn(*args)`; an exception in the student's code fails the attempt with
    the call that raised it (a beginner's edge-case crash names its input)."""
    try:
        return fn(*args)
    except StudentError as error:
        if error.error_type != "runtime_error":
            raise
        raise AssertionError(f"{call} crashed with {error.message}") from None


_MUTATING_METHODS = {"append", "extend", "insert", "remove", "pop", "clear", "sort", "reverse"}


def _changes_parameter(code: str, func: str) -> bool:
    """The `def func` of `code` changes its first parameter in place: calls a
    list method that mutates it, assigns or deletes one of its items. A
    function that first rebinds the name (`items = items[:]`) works on a copy
    and is not flagged."""
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.FunctionDef) and node.name == func and node.args.args:
            param = node.args.args[0].arg
            if any(isinstance(sub, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == param for t in sub.targets)
                   for sub in ast.walk(node)):
                return False
            for sub in ast.walk(node):
                if (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute)
                        and isinstance(sub.func.value, ast.Name) and sub.func.value.id == param
                        and sub.func.attr in _MUTATING_METHODS):
                    return True
                if (isinstance(sub, (ast.Assign, ast.AugAssign, ast.Delete))
                        and any(isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name)
                                and t.value.id == param
                                for t in (sub.targets if not isinstance(sub, ast.AugAssign)
                                          else [sub.target]))):
                    return True
    return False


# --------------------------------------------------------------------------- #
# Lesson "Indexing and Slicing" — practice: the first and the last item
# --------------------------------------------------------------------------- #

ENDS_STARTER = """\
def ends(items):
    # Return a tuple (first item, last item).
    ...
"""

ENDS_SOLUTION = """\
def ends(items):
    return (items[0], items[-1])
"""

ENDS_WRONG = [
    # counting from 1
    "def ends(items):\n    return (items[1], items[-1])\n",
    # the second-to-last item
    "def ends(items):\n    return (items[0], items[len(items) - 2])\n",
]


def check_ends(student):
    ends = student.function("ends")
    for items, expected in [
        ([12, 15, 9, 21], [12, 21]),
        (["Mon", "Tue", "Wed"], ["Mon", "Wed"]),
        ([7], [7, 7]),
    ]:
        got = ends(items)
        assert got is not None, "ends returns nothing: is `return` missing?"
        assert isinstance(got, (list, tuple)) and list(got) == expected, \
            f"ends({items!r}): expected {tuple(expected)!r}, got {got!r}"


# --------------------------------------------------------------------------- #
# Lesson "Indexing and Slicing" — practice: predict two slices (text)
# --------------------------------------------------------------------------- #

def check_predict_slice(answer: str):
    flat = answer.replace(" ", "").replace("\n", "")
    assert flat == "[15,9][21,18]", (
        "temps[1:3] takes positions 1 and 2 (the end, 3, is excluded): [15, 9]; "
        "temps[-2:] takes the last two items: [21, 18]"
    )


# --------------------------------------------------------------------------- #
# Lesson "List Methods and Mutability" — practice: remove every occurrence
# --------------------------------------------------------------------------- #

REMOVE_ALL_STARTER = """\
def remove_all(items, value):
    # Return a NEW list: items without any occurrence of value.
    result = []
    ...
    return result
"""

REMOVE_ALL_SOLUTION = """\
def remove_all(items, value):
    result = []
    for item in items:
        if item != value:
            result.append(item)
    return result
"""

REMOVE_ALL_WRONG = [
    # .remove deletes the first occurrence only
    "def remove_all(items, value):\n    items.remove(value)\n    return items\n",
    # removing while looping over the same list skips items
    "def remove_all(items, value):\n    for item in items:\n        if item == value:\n"
    "            items.remove(item)\n    return items\n",
    # the right items, but the caller's list is changed
    "def remove_all(items, value):\n    while value in items:\n        items.remove(value)\n"
    "    return items\n",
]


def check_remove_all(student):
    remove_all = student.function("remove_all")
    for items, value, expected in [
        ([3, 1, 4, 1, 5], 1, [3, 4, 5]),
        (["tea", "milk", "milk", "eggs"], "milk", ["tea", "eggs"]),
        ([2, 2, 2], 2, []),
        ([1, 2, 3], 9, [1, 2, 3]),
    ]:
        got = remove_all(items, value)
        assert got == expected, f"remove_all({items!r}, {value!r}): expected {expected!r}, got {got!r}"
    assert not _changes_parameter(student.code, "remove_all"), (
        "remove_all changes the list items it receives (remove, pop, append ... "
        "on items): the caller's list must stay as it was. Start from an empty "
        "list and append the items you keep."
    )


# --------------------------------------------------------------------------- #
# Lesson "List Methods and Mutability" — practice: what does sort() return? (choice)
# --------------------------------------------------------------------------- #

SORT_CHOICES = ["The sorted list", "A new sorted copy", "None", "An error"]


def check_sort_returns(answer: str):
    assert answer == "None", (
        "list.sort() sorts the list in place and returns None; "
        "sorted(prices) is the one that returns a new list"
    )


# --------------------------------------------------------------------------- #
# Lesson "Comprehensions" — practice: squares of the even numbers, no loop statement
# --------------------------------------------------------------------------- #

EVEN_SQUARES_STARTER = """\
def even_squares(nums):
    # One list comprehension, no `for` statement.
    return ...
"""

EVEN_SQUARES_SOLUTION = """\
def even_squares(nums):
    return [n * n for n in nums if n % 2 == 0]
"""

EVEN_SQUARES_WRONG = [
    # the filter is missing
    "def even_squares(nums):\n    return [n * n for n in nums]\n",
    # a loop statement instead of a comprehension
    "def even_squares(nums):\n    out = []\n    for n in nums:\n        if n % 2 == 0:\n"
    "            out.append(n * n)\n    return out\n",
    # the odd numbers instead
    "def even_squares(nums):\n    return [n * n for n in nums if n % 2 == 1]\n",
]


def check_even_squares(student):
    forbid(student.code, "For", "While")
    even_squares = student.function("even_squares")
    for nums, expected in [
        ([1, 2, 3, 4], [4, 16]),
        ([0, -2, 5, 6], [0, 4, 36]),
        ([1, 3, 5], []),
        ([], []),
    ]:
        got = even_squares(nums)
        assert isinstance(got, list), f"even_squares({nums!r}) must return a list, got {got!r}"
        assert got == expected, f"even_squares({nums!r}): expected {expected!r}, got {got!r}"


# --------------------------------------------------------------------------- #
# Lesson "Sorting, enumerate and zip" — practice: a numbered list with enumerate
# --------------------------------------------------------------------------- #

NUMBERED_STARTER = """\
def numbered(names):
    # ["Ana", "Ben"] -> ["1. Ana", "2. Ben"]
    ...
"""

NUMBERED_SOLUTION = """\
def numbered(names):
    return [f"{i}. {name}" for i, name in enumerate(names, start=1)]
"""

NUMBERED_WRONG = [
    # enumerate starts at 0
    "def numbered(names):\n    return [f\"{i}. {n}\" for i, n in enumerate(names)]\n",
    # no space after the dot
    "def numbered(names):\n    return [f\"{i}.{n}\" for i, n in enumerate(names, start=1)]\n",
]


def check_numbered(student):
    numbered = student.function("numbered")
    for names, expected in [
        (["Ana", "Ben"], ["1. Ana", "2. Ben"]),
        (["bread", "milk", "eggs"], ["1. bread", "2. milk", "3. eggs"]),
        ([], []),
    ]:
        got = numbered(names)
        assert got == expected, f"numbered({names!r}): expected {expected!r}, got {got!r}"


# --------------------------------------------------------------------------- #
# Lesson "Sorting, enumerate and zip" — practice: an order total with zip
# --------------------------------------------------------------------------- #

ORDER_TOTAL_STARTER = """\
def order_total(prices, quantities):
    # prices[i] is the unit price of item i, quantities[i] how many are bought.
    total = 0
    ...
    return total
"""

ORDER_TOTAL_SOLUTION = """\
def order_total(prices, quantities):
    total = 0
    for price, qty in zip(prices, quantities):
        total += price * qty
    return total
"""

ORDER_TOTAL_WRONG = [
    # multiplies the two sums
    "def order_total(prices, quantities):\n    return sum(prices) * sum(quantities)\n",
    # forgets the quantities
    "def order_total(prices, quantities):\n    return sum(prices)\n",
]


def check_order_total(student):
    order_total = student.function("order_total")
    for prices, quantities, expected in [
        ([2.5, 1.0, 4.0], [2, 3, 1], 12.0),
        ([0.99], [10], 9.9),
        ([3.0, 5.0], [0, 2], 10.0),
        ([], [], 0),
    ]:
        got = order_total(prices, quantities)
        assert isinstance(got, (int, float)) and math.isclose(got, expected, abs_tol=1e-9), \
            f"order_total({prices!r}, {quantities!r}): expected {expected}, got {got!r}"


# --------------------------------------------------------------------------- #
# Check 1 — moving-average
# --------------------------------------------------------------------------- #

MOVING_AVERAGE_STARTER = """\
def moving_average(values, k):
    # The average of every window of k consecutive values, in order.
    ...
"""

MOVING_AVERAGE_SOLUTION = """\
def moving_average(values, k):
    result = []
    for i in range(len(values) - k + 1):
        window = values[i:i + k]
        result.append(sum(window) / k)
    return result
"""

MOVING_AVERAGE_WRONG = [
    # off by one: the last window is missing
    "def moving_average(values, k):\n    result = []\n    for i in range(len(values) - k):\n"
    "        result.append(sum(values[i:i + k]) / k)\n    return result\n",
    # integer division
    "def moving_average(values, k):\n    result = []\n    for i in range(len(values) - k + 1):\n"
    "        result.append(sum(values[i:i + k]) // k)\n    return result\n",
    # divides by the length of the whole list
    "def moving_average(values, k):\n    result = []\n    for i in range(len(values) - k + 1):\n"
    "        result.append(sum(values[i:i + k]) / len(values))\n    return result\n",
]


def check_moving_average(student):
    moving_average = student.function("moving_average")
    for values, k, expected in [
        ([1, 2, 3, 4, 5], 2, [1.5, 2.5, 3.5, 4.5]),
        ([12, 15, 9, 21, 18, 14], 3, [12.0, 15.0, 16.0, 17.666666666666668]),
        ([10, 20, 30], 3, [20.0]),
        ([4, 8], 1, [4.0, 8.0]),
        ([1, 2], 3, []),
    ]:
        got = _call(moving_average, f"moving_average({values!r}, {k})", values, k)
        assert got is not None, "moving_average returns nothing: is `return` missing?"
        assert _close_list(got, expected), \
            f"moving_average({values!r}, {k}): expected {expected!r}, got {got!r}"


# --------------------------------------------------------------------------- #
# Check 2 — second-largest
# --------------------------------------------------------------------------- #

SECOND_LARGEST_STARTER = """\
def second_largest(nums):
    # The second largest DISTINCT value, or None if there is none.
    ...
"""

SECOND_LARGEST_SOLUTION = """\
def second_largest(nums):
    if len(nums) == 0:
        return None
    largest = max(nums)
    others = [n for n in nums if n != largest]
    if len(others) == 0:
        return None
    return max(others)
"""

SECOND_LARGEST_WRONG = [
    # duplicates of the maximum are not skipped
    "def second_largest(nums):\n    if len(nums) < 2:\n        return None\n"
    "    return sorted(nums)[-2]\n",
    # crashes when there are fewer than two distinct values
    "def second_largest(nums):\n    return sorted(set(nums))[-2]\n",
    # the second smallest
    "def second_largest(nums):\n    d = sorted(set(nums))\n    if len(d) < 2:\n        return None\n"
    "    return d[1]\n",
]


def check_second_largest(student):
    second_largest = student.function("second_largest")
    for nums, expected in [
        ([3, 9, 4, 7], 7),
        ([5, 9, 9, 2], 5),
        ([-4, -1, -7], -4),
        ([8, 8, 8], None),
        ([42], None),
        ([], None),
    ]:
        got = _call(second_largest, f"second_largest({nums!r})", nums)
        assert got == expected, f"second_largest({nums!r}): expected {expected!r}, got {got!r}"


# --------------------------------------------------------------------------- #
# Check 3 — rotate
# --------------------------------------------------------------------------- #

ROTATE_STARTER = """\
def rotate(items, k):
    # Move the last k items to the front; k may be larger than len(items).
    ...
"""

ROTATE_SOLUTION = """\
def rotate(items, k):
    if len(items) == 0:
        return []
    k = k % len(items)
    return items[len(items) - k:] + items[:len(items) - k]
"""

ROTATE_WRONG = [
    # rotates to the left
    "def rotate(items, k):\n    if not items:\n        return []\n    k = k % len(items)\n"
    "    return items[k:] + items[:k]\n",
    # no modulo: a k larger than the list is wrong
    "def rotate(items, k):\n    return items[-k:] + items[:-k]\n",
]


def check_rotate(student):
    rotate = student.function("rotate")
    for items, k, expected in [
        ([1, 2, 3, 4, 5], 2, [4, 5, 1, 2, 3]),
        (["a", "b", "c"], 1, ["c", "a", "b"]),
        ([1, 2, 3, 4], 0, [1, 2, 3, 4]),
        ([1, 2, 3], 7, [3, 1, 2]),
        ([1, 2, 3], 3, [1, 2, 3]),
        ([], 4, []),
    ]:
        got = _call(rotate, f"rotate({items!r}, {k})", items, k)
        assert got == expected, f"rotate({items!r}, {k}): expected {expected!r}, got {got!r}"


# --------------------------------------------------------------------------- #
# Check 4 — flatten-once
# --------------------------------------------------------------------------- #

FLATTEN_STARTER = """\
def flatten_once(nested):
    # [[1, 2], [3], []] -> [1, 2, 3]: remove ONE level of nesting.
    ...
"""

FLATTEN_SOLUTION = """\
def flatten_once(nested):
    result = []
    for inner in nested:
        result.extend(inner)
    return result
"""

FLATTEN_WRONG = [
    # append adds each inner list as one item
    "def flatten_once(nested):\n    result = []\n    for inner in nested:\n"
    "        result.append(inner)\n    return result\n",
    # flattens every level, not only one
    "def flatten_once(nested):\n    result = []\n    for x in nested:\n"
    "        if isinstance(x, list):\n            result.extend(flatten_once(x))\n"
    "        else:\n            result.append(x)\n    return result\n",
]


def check_flatten_once(student):
    flatten_once = student.function("flatten_once")
    for nested, expected in [
        ([[1, 2], [3], []], [1, 2, 3]),
        ([["Mon", "Tue"], ["Wed"]], ["Mon", "Tue", "Wed"]),
        ([[1, [2, 3]], [4]], [1, [2, 3], 4]),
        ([[], []], []),
        ([], []),
    ]:
        got = _call(flatten_once, f"flatten_once({nested!r})", nested)
        assert got == expected, f"flatten_once({nested!r}): expected {expected!r}, got {got!r}"


# --------------------------------------------------------------------------- #
# Check 5 — top-n (sort with a key)
# --------------------------------------------------------------------------- #

TOP_N_STARTER = """\
def top_n(scores, n):
    # scores: a list of (name, score) pairs.
    # Return the names of the n best, highest score first;
    # equal scores in alphabetical order of name.
    ...
"""

TOP_N_SOLUTION = """\
def top_n(scores, n):
    ranked = sorted(scores, key=lambda pair: (-pair[1], pair[0]))
    return [name for name, score in ranked[:n]]
"""

TOP_N_WRONG = [
    # ties keep the input order instead of the alphabetical one
    "def top_n(scores, n):\n    ranked = sorted(scores, key=lambda p: p[1], reverse=True)\n"
    "    return [name for name, score in ranked[:n]]\n",
    # sorts by name, not by score
    "def top_n(scores, n):\n    ranked = sorted(scores, reverse=True)\n"
    "    return [name for name, score in ranked[:n]]\n",
    # lowest scores first
    "def top_n(scores, n):\n    ranked = sorted(scores, key=lambda p: (p[1], p[0]))\n"
    "    return [name for name, score in ranked[:n]]\n",
]

TOP_N_BOARD = [("Ben", 12), ("Ana", 17), ("Eva", 15), ("Dan", 17), ("Cy", 9)]


def check_top_n(student):
    top_n = student.function("top_n")
    for scores, n, expected in [
        ([("Ana", 12), ("Ben", 18), ("Cy", 15)], 2, ["Ben", "Cy"]),
        (TOP_N_BOARD, 3, ["Ana", "Dan", "Eva"]),
        (TOP_N_BOARD, 1, ["Ana"]),
        ([("Zoe", 10), ("Max", 10)], 5, ["Max", "Zoe"]),
        ([], 3, []),
    ]:
        got = _call(top_n, f"top_n({scores!r}, {n})", scores, n)
        assert got == expected, (
            f"top_n({scores!r}, {n}): expected {expected!r}, got {got!r} "
            "(highest score first, equal scores by name)"
        )


# --------------------------------------------------------------------------- #
# Check 6 — aliasing (text: predict the output)
# --------------------------------------------------------------------------- #

def check_aliasing(answer: str):
    flat = answer.replace(" ", "").replace("\n", "")
    assert flat == "[1,2,3,4]5", (
        "Not quite. Does b = a make a copy or give the same list a second name? "
        "And c = a[:]? Follow a, b and c line by line, then type the output "
        "as print shows it, for example [1, 2] 3."
    )


class Env:
    def __init__(self):
        pass

    def exercises(self):
        return [
            # --- practice, in lesson order ---------------------------------
            Exercise(
                key="ends", title="The first and the last item", points=0,
                starter=ENDS_STARTER, examples=["ends([12, 15, 9, 21]) == (12, 21)"],
                check=check_ends, solution=ENDS_SOLUTION, wrong=ENDS_WRONG,
            ),
            Exercise(
                key="predict-slice", kind="text", points=0,
                title="What does print(temps[1:3], temps[-2:]) print?",
                check=check_predict_slice, solution="[15, 9] [21, 18]",
                wrong=["[15, 9, 21] [21, 18]", "[12, 15, 9] [18]"],
            ),
            Exercise(
                key="remove-all", title="Remove every occurrence", points=0,
                starter=REMOVE_ALL_STARTER,
                examples=["remove_all([3, 1, 4, 1, 5], 1) == [3, 4, 5]"],
                check=check_remove_all, solution=REMOVE_ALL_SOLUTION, wrong=REMOVE_ALL_WRONG,
            ),
            Exercise(
                key="sort-returns", kind="choice", points=0,
                title="What does prices.sort() return?",
                choices=SORT_CHOICES, check=check_sort_returns, solution="None",
                wrong=["The sorted list", "A new sorted copy"],
            ),
            Exercise(
                key="even-squares", title="Squares of the even numbers, in one line", points=0,
                starter=EVEN_SQUARES_STARTER, examples=["even_squares([1, 2, 3, 4]) == [4, 16]"],
                check=check_even_squares, solution=EVEN_SQUARES_SOLUTION,
                wrong=EVEN_SQUARES_WRONG,
            ),
            Exercise(
                key="numbered", title="A numbered list with enumerate", points=0,
                starter=NUMBERED_STARTER, examples=['numbered(["Ana", "Ben"]) == ["1. Ana", "2. Ben"]'],
                check=check_numbered, solution=NUMBERED_SOLUTION, wrong=NUMBERED_WRONG,
            ),
            Exercise(
                key="order-total", title="An order total with zip", points=0,
                starter=ORDER_TOTAL_STARTER,
                examples=["order_total([2.5, 1.0, 4.0], [2, 3, 1]) == 12.0"],
                check=check_order_total, solution=ORDER_TOTAL_SOLUTION, wrong=ORDER_TOTAL_WRONG,
            ),
            # --- scored check ----------------------------------------------
            Exercise(
                key="moving-average", title="Moving average", points=1,
                starter=MOVING_AVERAGE_STARTER,
                examples=["moving_average([1, 2, 3, 4, 5], 2) == [1.5, 2.5, 3.5, 4.5]"],
                check=check_moving_average, solution=MOVING_AVERAGE_SOLUTION,
                wrong=MOVING_AVERAGE_WRONG,
            ),
            Exercise(
                key="second-largest", title="Second largest value", points=1,
                starter=SECOND_LARGEST_STARTER,
                examples=["second_largest([3, 9, 4, 7]) == 7", "second_largest([8, 8]) is None"],
                check=check_second_largest, solution=SECOND_LARGEST_SOLUTION,
                wrong=SECOND_LARGEST_WRONG,
            ),
            Exercise(
                key="rotate", title="Rotate a list", points=1,
                starter=ROTATE_STARTER, examples=["rotate([1, 2, 3, 4, 5], 2) == [4, 5, 1, 2, 3]"],
                check=check_rotate, solution=ROTATE_SOLUTION, wrong=ROTATE_WRONG,
            ),
            Exercise(
                key="flatten-once", title="Flatten one level", points=1,
                starter=FLATTEN_STARTER, examples=["flatten_once([[1, 2], [3], []]) == [1, 2, 3]"],
                check=check_flatten_once, solution=FLATTEN_SOLUTION, wrong=FLATTEN_WRONG,
            ),
            Exercise(
                key="top-n", title="Top n by score (sort with a key)", points=2,
                starter=TOP_N_STARTER,
                examples=['top_n([("Ana", 12), ("Ben", 18), ("Cy", 15)], 2) == ["Ben", "Cy"]'],
                check=check_top_n, solution=TOP_N_SOLUTION, wrong=TOP_N_WRONG,
            ),
            Exercise(
                key="aliasing", kind="text", points=1,
                title="Aliasing: what does print(a, len(c)) print?",
                check=check_aliasing, solution="[1, 2, 3, 4] 5",
                wrong=["[1, 2, 3] 4", "[1, 2, 3, 4, 5] 5", "[1, 2, 3, 4] 4"],
            ),
        ]
