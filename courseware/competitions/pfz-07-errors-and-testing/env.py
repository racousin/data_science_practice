"""Python from Zero — Module 7 (errors, debugging, testing): the exercise set.

Practice exercises (points=0) are embedded in the module's lessons right after
the concept they practise; the scored ones (points >= 1) in its check lesson
(`content/python-from-zero/pfz-07-errors-and-testing/check.md`). Keys are the
lesson directives' `key=`.

The checks run in the grader: `student.function(...)` hands back a proxy whose
calls run in the student's process. `student.raises(...)` asserts that a call
raises, `student.run_tests(impl=...)` runs the student's `test_*` functions
against a given implementation (the reference, then broken "mutants").
"""
from __future__ import annotations

import ast

from exercisekit import Exercise


def require_node(code: str, node_name: str, message: str) -> None:
    """Fail with `message` unless the code uses the AST node `node_name`."""
    cls = getattr(ast, node_name)
    assert any(isinstance(n, cls) for n in ast.walk(ast.parse(code))), message


def failing(report) -> str:
    """The failed / errored tests of a TestReport, for a feedback message."""
    bad = [r for r in report.results if r.outcome != "passed"]
    return "; ".join(f"{r.name}: {r.message or r.outcome}" for r in bad)


# --------------------------------------------------------------------------- #
# Practice 1 (exceptions): which exception? — choice
# --------------------------------------------------------------------------- #

WHICH_EXCEPTION_CHOICES = ["ValueError", "TypeError", "NameError", "ZeroDivisionError"]


def check_which_exception(answer: str):
    assert answer == "ValueError", (
        'int("twelve") gets a str, the right type, but a value it cannot convert: '
        "that is a ValueError"
    )


# --------------------------------------------------------------------------- #
# Practice 2 (exceptions): safe_get with try/except IndexError
# --------------------------------------------------------------------------- #

SAFE_GET_STARTER = """\
def safe_get(items, index):
    # Return items[index], or None when the index is out of range.
    # Use try / except IndexError.
    ...
"""

SAFE_GET_SOLUTION = """\
def safe_get(items, index):
    try:
        return items[index]
    except IndexError:
        return None
"""

SAFE_GET_WRONG = [
    # catches the wrong exception: the IndexError escapes
    "def safe_get(items, index):\n    try:\n        return items[index]\n"
    "    except KeyError:\n        return None\n",
    # returns an empty string instead of None
    "def safe_get(items, index):\n    try:\n        return items[index]\n"
    "    except IndexError:\n        return ''\n",
]


def check_safe_get(student):
    require_node(student.code, "Try", "Use try / except IndexError in safe_get.")
    safe_get = student.function("safe_get")
    fruits = ["apple", "pear", "plum"]
    r = safe_get(fruits, 1)
    assert r == "pear", f"safe_get({fruits!r}, 1): expected 'pear', got {r!r}"
    r = safe_get(fruits, 5)
    assert r is None, f"safe_get({fruits!r}, 5): expected None, got {r!r}"
    r = safe_get(fruits, -1)
    assert r == "plum", f"safe_get({fruits!r}, -1): expected 'plum', got {r!r}"
    r = safe_get([], 0)
    assert r is None, f"safe_get([], 0): expected None, got {r!r}"


# --------------------------------------------------------------------------- #
# Practice 3 (reading a traceback): which line? — text
# --------------------------------------------------------------------------- #

def check_traceback_line(answer: str):
    words = answer.lower().replace("line", " ").split()
    assert words == ["4"], (
        "Read the frame just above the last line: the error happened in "
        "unit_price, at line 4 of report.py"
    )


# --------------------------------------------------------------------------- #
# Practice 4 (reading a traceback): fix a TypeError
# --------------------------------------------------------------------------- #

RECEIPT_STARTER = """\
def receipt_line(item, price):
    # receipt_line("coffee", 2.5) should return "coffee: 2.5 EUR"
    return item + ": " + price + " EUR"
"""

RECEIPT_SOLUTION = """\
def receipt_line(item, price):
    return f"{item}: {price} EUR"
"""

RECEIPT_WRONG = [
    RECEIPT_STARTER,
    # converted, but the space before EUR is lost
    "def receipt_line(item, price):\n    return item + ': ' + str(price) + 'EUR'\n",
]


def check_receipt(student):
    receipt_line = student.function("receipt_line")
    r = receipt_line("coffee", 2.5)
    assert r == "coffee: 2.5 EUR", f"receipt_line('coffee', 2.5): expected 'coffee: 2.5 EUR', got {r!r}"
    r = receipt_line("bread", 1)
    assert r == "bread: 1 EUR", f"receipt_line('bread', 1): expected 'bread: 1 EUR', got {r!r}"
    r = receipt_line("tea", 0.75)
    assert r == "tea: 0.75 EUR", f"receipt_line('tea', 0.75): expected 'tea: 0.75 EUR', got {r!r}"


# --------------------------------------------------------------------------- #
# Practice 5 (writing tests): tests for max_of_three
# --------------------------------------------------------------------------- #

MAX3_REFERENCE = """\
def max_of_three(a, b, c):
    return max(a, b, c)
"""

MAX3_MUTANTS = [
    # ignores c
    "def max_of_three(a, b, c):\n    return a if a > b else b\n",
    # strict comparisons: a tie at the top falls through to c
    "def max_of_three(a, b, c):\n    if a > b and a > c:\n        return a\n"
    "    if b > a and b > c:\n        return b\n    return c\n",
]
MAX3_HINTS = [
    "the largest number is the third one",
    "two numbers tie for the largest, e.g. max_of_three(5, 5, 1)",
]

MAX3_STARTER = """\
# max_of_three(a, b, c) is given by the checker: do not write it.
# Write test_ functions that call it and assert what it must return.

def test_first_is_largest():
    assert max_of_three(9, 2, 4) == 9
"""

MAX3_SOLUTION = """\
def test_first_is_largest():
    assert max_of_three(9, 2, 4) == 9

def test_last_is_largest():
    assert max_of_three(1, 2, 3) == 3

def test_tie():
    assert max_of_three(5, 5, 1) == 5
"""

MAX3_WRONG = [
    # only the first position: misses both mutants
    MAX3_STARTER,
    # a wrong expectation: fails on the correct function
    MAX3_SOLUTION + "\ndef test_negative():\n    assert max_of_three(-1, -2, -3) == -3\n",
]


def check_max3_tests(student):
    ref = student.run_tests(impl=MAX3_REFERENCE)
    assert ref.names, "Write at least one function whose name starts with test_."
    assert ref.all_passed, f"Some tests fail on a correct max_of_three: {failing(ref)}"
    for i, (mutant, hint) in enumerate(zip(MAX3_MUTANTS, MAX3_HINTS), start=1):
        assert student.run_tests(impl=mutant).any_failed, (
            f"Your tests pass on broken version #{i}. Add a test where {hint}."
        )


# --------------------------------------------------------------------------- #
# Scored 1: safe_divide
# --------------------------------------------------------------------------- #

SAFE_DIVIDE_STARTER = """\
def safe_divide(a, b):
    # Return a / b, or None when b is 0. Use try / except.
    ...
"""

SAFE_DIVIDE_SOLUTION = """\
def safe_divide(a, b):
    try:
        return a / b
    except ZeroDivisionError:
        return None
"""

SAFE_DIVIDE_WRONG = [
    # the wrong exception: ZeroDivisionError escapes
    "def safe_divide(a, b):\n    try:\n        return a / b\n"
    "    except ValueError:\n        return None\n",
    # 0 instead of None
    "def safe_divide(a, b):\n    try:\n        return a / b\n"
    "    except ZeroDivisionError:\n        return 0\n",
    # no try at all
    "def safe_divide(a, b):\n    if b == 0:\n        return None\n    return a / b\n",
]


def check_safe_divide(student):
    require_node(student.code, "Try", "Use try / except ZeroDivisionError in safe_divide.")
    safe_divide = student.function("safe_divide")
    r = safe_divide(10, 4)
    assert r == 2.5, f"safe_divide(10, 4): expected 2.5, got {r!r}"
    r = safe_divide(7, 0)
    assert r is None, f"safe_divide(7, 0): expected None, got {r!r}"
    r = safe_divide(-9, 3)
    assert r == -3.0, f"safe_divide(-9, 3): expected -3.0, got {r!r}"
    r = safe_divide(0, 5)
    assert r == 0.0, f"safe_divide(0, 5): expected 0.0, got {r!r}"


# --------------------------------------------------------------------------- #
# Scored 2: parse_int_or_none
# --------------------------------------------------------------------------- #

PARSE_INT_STARTER = """\
def parse_int_or_none(text):
    # Return the whole number written in text, or None if it is not one.
    ...
"""

PARSE_INT_SOLUTION = """\
def parse_int_or_none(text):
    try:
        return int(text)
    except ValueError:
        return None
"""

PARSE_INT_WRONG = [
    # isdigit() refuses "-7" and " 42 "
    "def parse_int_or_none(text):\n    if text.isdigit():\n        return int(text)\n"
    "    return None\n",
    # 0 instead of None
    "def parse_int_or_none(text):\n    try:\n        return int(text)\n"
    "    except ValueError:\n        return 0\n",
    # accepts decimals by truncating them
    "def parse_int_or_none(text):\n    try:\n        return int(float(text))\n"
    "    except ValueError:\n        return None\n",
]


def check_parse_int(student):
    parse = student.function("parse_int_or_none")
    cases = [("42", 42), (" -7 ", -7), ("0", 0), ("3.5", None), ("abc", None), ("", None)]
    for text, expected in cases:
        r = parse(text)
        assert r == expected and type(r) is type(expected), (
            f"parse_int_or_none({text!r}): expected {expected!r}, got {r!r}"
        )


# --------------------------------------------------------------------------- #
# Scored 3: a custom exception, OutOfStockError
# --------------------------------------------------------------------------- #

STOCK_STARTER = """\
class OutOfStockError(Exception):
    ...


def remove_from_stock(stock, item, quantity):
    # stock is a dict {item: quantity}. Take quantity units of item out,
    # return what is left; raise OutOfStockError if there are not enough.
    ...
"""

STOCK_SOLUTION = """\
class OutOfStockError(Exception):
    pass


def remove_from_stock(stock, item, quantity):
    available = stock.get(item, 0)
    if quantity > available:
        raise OutOfStockError(f"only {available} {item} left")
    stock[item] = available - quantity
    return stock[item]
"""

STOCK_WRONG = [
    # a ValueError instead of the custom exception
    "class OutOfStockError(Exception):\n    pass\n\n\n"
    "def remove_from_stock(stock, item, quantity):\n"
    "    available = stock.get(item, 0)\n    if quantity > available:\n"
    "        raise ValueError(f'only {available} {item} left')\n"
    "    stock[item] = available - quantity\n    return stock[item]\n",
    # >= : taking exactly what is left is refused
    "class OutOfStockError(Exception):\n    pass\n\n\n"
    "def remove_from_stock(stock, item, quantity):\n"
    "    available = stock.get(item, 0)\n    if quantity >= available:\n"
    "        raise OutOfStockError(f'only {available} {item} left')\n"
    "    stock[item] = available - quantity\n    return stock[item]\n",
    # an unknown item raises KeyError
    "class OutOfStockError(Exception):\n    pass\n\n\n"
    "def remove_from_stock(stock, item, quantity):\n"
    "    available = stock[item]\n    if quantity > available:\n"
    "        raise OutOfStockError(f'only {available} {item} left')\n"
    "    stock[item] = available - quantity\n    return stock[item]\n",
]


def check_stock(student):
    student.cls("OutOfStockError")
    remove = student.function("remove_from_stock")
    r = remove({"apple": 5, "pear": 2}, "apple", 3)
    assert r == 2, f"remove_from_stock({{'apple': 5, 'pear': 2}}, 'apple', 3): expected 2, got {r!r}"
    r = remove({"pear": 2}, "pear", 2)
    assert r == 0, f"remove_from_stock({{'pear': 2}}, 'pear', 2): expected 0 (taking all is allowed), got {r!r}"
    for stock, item, qty in [({"pear": 2}, "pear", 3), ({"apple": 5}, "kiwi", 1)]:
        try:
            with student.raises("Exception") as raised:
                remove(stock, item, qty)
        except AssertionError:
            raise AssertionError(
                f"remove_from_stock({stock!r}, {item!r}, {qty}): there are not enough units, "
                "so it must raise OutOfStockError, but it raised nothing"
            )
        assert raised.error.exc_type == "OutOfStockError", (
            f"remove_from_stock({stock!r}, {item!r}, {qty}): expected OutOfStockError, "
            f"got {raised.error.exc_type}"
        )
        assert item in raised.error.message, (
            f"remove_from_stock({stock!r}, {item!r}, {qty}): the error message should name "
            f"the item {item!r}, got {raised.error.message!r}"
        )


# --------------------------------------------------------------------------- #
# Scored 4: fix average_grade (two bugs)
# --------------------------------------------------------------------------- #

AVERAGE_STARTER = """\
def average_grade(grades):
    # The mean of the grades, or None for an empty list.
    # This code has two bugs: find and fix them.
    total = 0
    for grade in grades:
        total = grade
    return total / len(grades)
"""

AVERAGE_SOLUTION = """\
def average_grade(grades):
    if not grades:
        return None
    total = 0
    for grade in grades:
        total += grade
    return total / len(grades)
"""

AVERAGE_WRONG = [
    AVERAGE_STARTER,
    # only the sum fixed: an empty list still crashes
    "def average_grade(grades):\n    total = 0\n    for grade in grades:\n"
    "        total += grade\n    return total / len(grades)\n",
    # only the empty case fixed
    "def average_grade(grades):\n    if not grades:\n        return None\n    total = 0\n"
    "    for grade in grades:\n        total = grade\n    return total / len(grades)\n",
]


def check_average(student):
    average_grade = student.function("average_grade")
    for grades, expected in [([12, 15, 18], 15.0), ([10], 10.0), ([9.5, 10.5, 14, 6], 10.0)]:
        r = average_grade(grades)
        assert r == expected, f"average_grade({grades!r}): expected {expected}, got {r!r}"
    r = average_grade([])
    assert r is None, f"average_grade([]): expected None, got {r!r}"


# --------------------------------------------------------------------------- #
# Scored 5: fix cheapest (a crash and a logic bug)
# --------------------------------------------------------------------------- #

CHEAPEST_STARTER = """\
def cheapest(prices):
    # The name of the cheapest item in a dict {name: price},
    # or None for an empty dict. This code has two bugs.
    best_name = None
    best_price = 0
    for name, price in prices.items:
        if price < best_price:
            best_name = name
            best_price = price
    return best_name
"""

CHEAPEST_SOLUTION = """\
def cheapest(prices):
    best_name = None
    best_price = None
    for name, price in prices.items():
        if best_price is None or price < best_price:
            best_name = name
            best_price = price
    return best_name
"""

CHEAPEST_WRONG = [
    CHEAPEST_STARTER,
    # crash fixed, but best_price starts at 0: nothing is ever cheaper
    CHEAPEST_STARTER.replace("prices.items:", "prices.items():"),
    # a large starting price instead of the first item's: fails above it
    CHEAPEST_STARTER.replace("prices.items:", "prices.items():").replace(
        "best_price = 0", "best_price = 100"),
]


def check_cheapest(student):
    cheapest = student.function("cheapest")
    cases = [
        ({"tea": 3.5, "coffee": 2.8, "juice": 4.0}, "coffee"),
        ({"bread": 1.2}, "bread"),
        ({"tv": 499.0, "radio": 150.0, "laptop": 899.0}, "radio"),
        ({"pen": 2, "pencil": 2}, "pen"),
        ({}, None),
    ]
    for prices, expected in cases:
        r = cheapest(prices)
        assert r == expected, f"cheapest({prices!r}): expected {expected!r}, got {r!r}"


# --------------------------------------------------------------------------- #
# Scored 6 (2 points): write the tests for ticket_price, caught on 3 mutants
# --------------------------------------------------------------------------- #

TICKET_REFERENCE = """\
def ticket_price(age):
    if age < 0:
        raise ValueError("age cannot be negative")
    if age < 12:
        return 5
    if age >= 65:
        return 7
    return 10
"""

TICKET_MUTANTS = [
    # a 12-year-old still pays the child price
    TICKET_REFERENCE.replace("age < 12", "age <= 12"),
    # a 65-year-old pays the full price
    TICKET_REFERENCE.replace("age >= 65", "age > 65"),
    # a negative age is accepted
    TICKET_REFERENCE.replace(
        '    if age < 0:\n        raise ValueError("age cannot be negative")\n', ""),
]
TICKET_HINTS = [
    "test the ages on both sides of the boundary between the child and the full price",
    "test the ages on both sides of the boundary between the full and the senior price",
    "test that an age that is not valid is refused with a ValueError",
]

TICKET_STARTER = """\
# ticket_price(age) is given by the checker: do not write it.
# Write test_ functions that call it and assert what it must do.

def test_child():
    assert ticket_price(5) == 5
"""

TICKET_SOLUTION = """\
def test_child():
    assert ticket_price(5) == 5
    assert ticket_price(11) == 5

def test_adult():
    assert ticket_price(12) == 10
    assert ticket_price(64) == 10

def test_senior():
    assert ticket_price(65) == 7
    assert ticket_price(80) == 7

def test_negative_age():
    try:
        ticket_price(-1)
    except ValueError:
        return
    assert False, "ticket_price(-1) should raise ValueError"
"""

TICKET_WRONG = [
    # typical ages only: no boundary, no error case
    "def test_prices():\n    assert ticket_price(5) == 5\n"
    "    assert ticket_price(30) == 10\n    assert ticket_price(80) == 7\n",
    # boundaries but no error case
    TICKET_SOLUTION.split("def test_negative_age")[0],
    # a wrong expectation: 12 is not a child price
    TICKET_SOLUTION + "\ndef test_twelve():\n    assert ticket_price(12) == 5\n",
]


def check_ticket_tests(student):
    ref = student.run_tests(impl=TICKET_REFERENCE)
    assert ref.names, "Write at least one function whose name starts with test_."
    assert ref.all_passed, f"Some tests fail on a correct ticket_price: {failing(ref)}"
    for i, (mutant, hint) in enumerate(zip(TICKET_MUTANTS, TICKET_HINTS), start=1):
        assert student.run_tests(impl=mutant).any_failed, (
            f"Your tests pass on broken version #{i} of ticket_price ({hint})."
        )


class Env:
    def __init__(self):
        pass

    def exercises(self):
        return [
            # --- practice, in lesson order -------------------------------------
            Exercise(
                key="which-exception", kind="choice", points=0,
                title='Which exception does int("twelve") raise?',
                choices=WHICH_EXCEPTION_CHOICES, check=check_which_exception,
                solution="ValueError", wrong=["TypeError", "NameError"],
            ),
            Exercise(
                key="safe-get", title="safe_get: an index that may be out of range", points=0,
                starter=SAFE_GET_STARTER,
                examples=['safe_get(["a", "b"], 1) == "b"', 'safe_get(["a", "b"], 9) is None'],
                check=check_safe_get, solution=SAFE_GET_SOLUTION, wrong=SAFE_GET_WRONG,
            ),
            Exercise(
                key="traceback-line", kind="text", points=0,
                title="On which line of report.py did the error happen?",
                check=check_traceback_line, solution="4", wrong=["9", "1", "ZeroDivisionError"],
            ),
            Exercise(
                key="fix-receipt-line", title="Fix a TypeError: receipt_line", points=0,
                starter=RECEIPT_STARTER, examples=['receipt_line("coffee", 2.5) == "coffee: 2.5 EUR"'],
                check=check_receipt, solution=RECEIPT_SOLUTION, wrong=RECEIPT_WRONG,
            ),
            Exercise(
                key="tests-max-of-three", title="Write tests for max_of_three", points=0,
                starter=MAX3_STARTER, examples=["max_of_three(9, 2, 4) == 9"],
                check=check_max3_tests, solution=MAX3_SOLUTION, wrong=MAX3_WRONG,
            ),
            # --- scored check ----------------------------------------------------
            Exercise(
                key="safe-divide", title="safe_divide: None instead of a crash", points=1,
                starter=SAFE_DIVIDE_STARTER,
                examples=["safe_divide(10, 4) == 2.5", "safe_divide(7, 0) is None"],
                check=check_safe_divide, solution=SAFE_DIVIDE_SOLUTION, wrong=SAFE_DIVIDE_WRONG,
            ),
            Exercise(
                key="parse-int-or-none", title="parse_int_or_none: read a whole number", points=1,
                starter=PARSE_INT_STARTER,
                examples=['parse_int_or_none("42") == 42', 'parse_int_or_none("abc") is None'],
                check=check_parse_int, solution=PARSE_INT_SOLUTION, wrong=PARSE_INT_WRONG,
            ),
            Exercise(
                key="out-of-stock", title="A custom exception: OutOfStockError", points=1,
                starter=STOCK_STARTER,
                examples=['remove_from_stock({"apple": 5}, "apple", 3) == 2'],
                check=check_stock, solution=STOCK_SOLUTION, wrong=STOCK_WRONG,
            ),
            Exercise(
                key="fix-average", title="Fix average_grade (two bugs)", points=1,
                starter=AVERAGE_STARTER,
                examples=["average_grade([12, 15, 18]) == 15.0", "average_grade([]) is None"],
                check=check_average, solution=AVERAGE_SOLUTION, wrong=AVERAGE_WRONG,
            ),
            Exercise(
                key="fix-cheapest", title="Fix cheapest (a crash and a logic bug)", points=1,
                starter=CHEAPEST_STARTER,
                examples=['cheapest({"tea": 3.5, "coffee": 2.8}) == "coffee"'],
                check=check_cheapest, solution=CHEAPEST_SOLUTION, wrong=CHEAPEST_WRONG,
            ),
            Exercise(
                key="test-ticket-price", title="Write the tests that catch a broken ticket_price",
                points=2, starter=TICKET_STARTER, examples=["ticket_price(5) == 5"],
                check=check_ticket_tests, solution=TICKET_SOLUTION, wrong=TICKET_WRONG,
            ),
        ]
