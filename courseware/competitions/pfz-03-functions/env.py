"""Python from Zero — module 3 (Functions): the exercise set (exercisekit contract).

Practice exercises (points=0) are embedded in the module's four lessons, right
after the concept they practise; the scored check (`clamp`, `bmi-category`,
`min-max-mean`, `apply-discount`, `fix-mutable-default`, `predict-scope`) is
embedded in `check.md`. The list below follows lesson order.

Lists proper come in module 4; the lesson "Return Values" gives a first look
at them (literal, `len`, `sum`, `min`, `max`, `for`, `append`), which
`min-max-mean` and `fix-mutable-default` need. A tuple returned by the student
comes back to the check as a tuple.

Checks run in the grader; a student value comes back as a plain value. Every
value is type-checked before arithmetic, so a surprising answer fails the
attempt instead of crashing the check.
"""
from __future__ import annotations

import math

from exercisekit import Exercise, StudentError, forbid


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _tokens(answer: str) -> list[str]:
    """A predicted output as words: commas, quotes and brackets ignored."""
    for ch in ",()[]'\"":
        answer = answer.replace(ch, " ")
    return answer.split()


def _must_raise(student, fn, call: str, *args):
    """`fn(*args)` must raise ValueError in the student's process."""
    try:
        with student.raises(ValueError):
            fn(*args)
    except AssertionError:
        raise AssertionError(f"{call} must raise ValueError; it returned normally.") from None
    except StudentError as error:
        if error.error_type != "runtime_error":
            raise
        raise AssertionError(
            f"{call} must raise ValueError; it raised {error.exc_type} instead "
            "(write raise ValueError(...))."
        ) from None


# --------------------------------------------------------------------------- #
# Lesson "Parameters and Defaults" — practice: a default value
# --------------------------------------------------------------------------- #

GREET_STARTER = """\
def greet(name, greeting):
    # make greeting optional, with "Hello" as its default value
    return f"{greeting}, {name}!"
"""

GREET_SOLUTION = """\
def greet(name, greeting="Hello"):
    return f"{greeting}, {name}!"
"""

GREET_WRONG = [
    # the starter: greet("Ada") is a TypeError
    GREET_STARTER,
    # the default is used, but the parameter is ignored
    'def greet(name, greeting="Hello"):\n    return f"Hello, {name}!"\n',
    # a parameter without default after one with a default
    'def greet(greeting="Hello", name):\n    return f"{greeting}, {name}!"\n',
]


def check_greet(student):
    greet = student.function("greet")
    r = greet("Ada")
    assert r == "Hello, Ada!", f'greet("Ada"): expected "Hello, Ada!", got {r!r}.'
    r = greet("Ada", "Welcome")
    assert r == "Welcome, Ada!", (
        f'greet("Ada", "Welcome"): expected "Welcome, Ada!", got {r!r}.'
    )
    r = greet(greeting="Hi", name="Bo")
    assert r == "Hi, Bo!", f'greet(greeting="Hi", name="Bo"): expected "Hi, Bo!", got {r!r}.'
    r = greet("Linus")
    assert r == "Hello, Linus!", f'greet("Linus"): expected "Hello, Linus!", got {r!r}.'


# --------------------------------------------------------------------------- #
# Lesson "Parameters and Defaults" — practice: keyword arguments (text)
# --------------------------------------------------------------------------- #

def check_predict_keyword(answer: str):
    assert _tokens(answer) == ["1", "kg", "of", "rice"], (
        "qty was not given, so it keeps its default 1; unit was given by name "
        "as kg: the result is 1 kg of rice."
    )


# --------------------------------------------------------------------------- #
# Lesson "Return Values" — practice: print is not return (choice)
# --------------------------------------------------------------------------- #

NONE_CHOICES = ["5", "None", "an error", "nothing"]


def check_predict_none(answer: str):
    assert answer == "None", (
        "show_total prints 5 but has no return, so it gives back None; "
        "result holds None, and print(result) shows None."
    )


# --------------------------------------------------------------------------- #
# Lesson "Return Values" — practice: return two values
# --------------------------------------------------------------------------- #

HM_STARTER = """\
def to_hours_minutes(minutes):
    # to_hours_minutes(135) -> (2, 15)
    return ...
"""

HM_SOLUTION = """\
def to_hours_minutes(minutes):
    return minutes // 60, minutes % 60
"""

HM_WRONG = [
    # / gives a float number of hours
    "def to_hours_minutes(minutes):\n    return minutes / 60, minutes % 60\n",
    # a string instead of two values
    'def to_hours_minutes(minutes):\n    return f"{minutes // 60}:{minutes % 60}"\n',
    # only the hours
    "def to_hours_minutes(minutes):\n    return minutes // 60\n",
]


def check_hours_minutes(student):
    to_hours_minutes = student.function("to_hours_minutes")
    for minutes, expected in [(135, (2, 15)), (59, (0, 59)), (0, (0, 0)),
                              (600, (10, 0)), (61, (1, 1))]:
        r = to_hours_minutes(minutes)
        assert isinstance(r, tuple) and len(r) == 2, (
            f"to_hours_minutes({minutes}) must return two values "
            f"(return hours, minutes), got {r!r}."
        )
        assert r == expected, (
            f"to_hours_minutes({minutes}): expected {expected}, got {r!r}."
        )


# --------------------------------------------------------------------------- #
# Lesson "Scope" — practice: a local variable (choice)
# --------------------------------------------------------------------------- #

LOCAL_CHOICES = ["0.2", "None", "NameError"]


def check_predict_local(answer: str):
    assert answer == "NameError", (
        "rate is created inside set_rate: it is local and disappears when the "
        "function ends. Outside, the name rate does not exist: NameError."
    )


# --------------------------------------------------------------------------- #
# Lesson "Scope" — practice: a parameter instead of a global
# --------------------------------------------------------------------------- #

TAX_STARTER = """\
tax_rate = 0.2

def price_with_tax(price):
    # change this function: take the rate as a second parameter, rate,
    # with 0.2 as its default value, and stop using tax_rate
    return price * (1 + tax_rate)
"""

TAX_SOLUTION = """\
def price_with_tax(price, rate=0.2):
    return price * (1 + rate)
"""

TAX_WRONG = [
    # the starter: no rate parameter
    TAX_STARTER,
    # the parameter exists but the global is still used
    "tax_rate = 0.2\n\ndef price_with_tax(price, rate=0.2):\n"
    "    return price * (1 + tax_rate)\n",
    # rate without a default
    "def price_with_tax(price, rate):\n    return price * (1 + rate)\n",
]


def check_tax(student):
    price_with_tax = student.function("price_with_tax")
    for args, kwargs, expected in [((100,), {}, 120.0), ((100, 0.055), {}, 105.5),
                                   ((50,), {"rate": 0}, 50.0), ((80, 0.1), {}, 88.0)]:
        call = f"price_with_tax({', '.join([repr(a) for a in args] + [f'{k}={v!r}' for k, v in kwargs.items()])})"
        r = price_with_tax(*args, **kwargs)
        assert _is_number(r), f"{call} must return a number, got {r!r}."
        assert math.isclose(r, expected), f"{call}: expected {expected}, got {r!r}."


# --------------------------------------------------------------------------- #
# Lesson "Raising Errors and lambda" — practice: raise ValueError
# --------------------------------------------------------------------------- #

PERCENT_STARTER = """\
def check_percentage(p):
    # return p when 0 <= p <= 100, otherwise raise ValueError
    ...
"""

PERCENT_SOLUTION = """\
def check_percentage(p):
    if p < 0 or p > 100:
        raise ValueError(f"a percentage is between 0 and 100, got {p}")
    return p
"""

PERCENT_WRONG = [
    # prints a message instead of raising
    "def check_percentage(p):\n    if p < 0 or p > 100:\n"
    '        print("invalid percentage")\n    return p\n',
    # 0 and 100 are refused
    "def check_percentage(p):\n    if p <= 0 or p >= 100:\n"
    '        raise ValueError("invalid percentage")\n    return p\n',
    # the wrong kind of error
    "def check_percentage(p):\n    if p < 0 or p > 100:\n"
    '        raise TypeError("invalid percentage")\n    return p\n',
]


def check_percent(student):
    check_percentage = student.function("check_percentage")
    for p in (50, 0, 100, 12.5):
        try:
            r = check_percentage(p)
        except StudentError as error:
            if error.error_type != "runtime_error":
                raise
            raise AssertionError(
                f"check_percentage({p}) raised {error.exc_type}, but {p} is a valid "
                "percentage (0 and 100 are included): it must return it."
            ) from None
        assert r == p, f"check_percentage({p}): expected {p} back, got {r!r}."
    for p in (-1, 101, 250, -0.5):
        _must_raise(student, check_percentage, f"check_percentage({p})", p)


# --------------------------------------------------------------------------- #
# Lesson "Raising Errors and lambda" — practice: a lambda
# --------------------------------------------------------------------------- #

LAMBDA_STARTER = """\
# a lambda that adds 20 % tax to a price, rounded to 2 decimals
add_tax = ...
"""

LAMBDA_SOLUTION = """\
add_tax = lambda price: round(price * 1.2, 2)
"""

LAMBDA_WRONG = [
    # a def, not a lambda
    "def add_tax(price):\n    return round(price * 1.2, 2)\n",
    # the tax alone
    "add_tax = lambda price: round(price * 0.2, 2)\n",
    # not rounded
    "add_tax = lambda price: price * 1.2\n",
]


def check_lambda(student):
    try:
        forbid(student.code, "FunctionDef")
    except AssertionError:
        raise AssertionError(
            "add_tax must be a lambda, not a def: write add_tax = lambda price: ... "
            "on one line."
        ) from None
    add_tax = student.function("add_tax")
    for price, expected in [(10, 12.0), (19.99, 23.99), (0, 0.0), (7.5, 9.0)]:
        r = add_tax(price)
        assert r == expected, f"add_tax({price}): expected {expected}, got {r!r}."


# --------------------------------------------------------------------------- #
# Check 1 — clamp
# --------------------------------------------------------------------------- #

CLAMP_STARTER = """\
def clamp(value, low, high):
    ...
"""

CLAMP_SOLUTION = """\
def clamp(value, low, high):
    if value < low:
        return low
    if value > high:
        return high
    return value
"""

CLAMP_WRONG = [
    # the in-range case returns nothing
    "def clamp(value, low, high):\n    if value < low:\n        return low\n"
    "    if value > high:\n        return high\n",
    # bounds swapped
    "def clamp(value, low, high):\n    if value < low:\n        return high\n"
    "    if value > high:\n        return low\n    return value\n",
    # min and max the wrong way round
    "def clamp(value, low, high):\n    return min(low, max(value, high))\n",
]


def check_clamp(student):
    clamp = student.function("clamp")
    for args, expected in [((5, 0, 10), 5), ((-3, 0, 10), 0), ((15, 0, 10), 10),
                           ((0, 0, 10), 0), ((10, 0, 10), 10),
                           ((2.5, 1.0, 2.0), 2.0), ((-7, -5, 5), -5)]:
        r = clamp(*args)
        assert r == expected, f"clamp{args!r}: expected {expected}, got {r!r}."


# --------------------------------------------------------------------------- #
# Check 2 — bmi-category: categories and ValueError
# --------------------------------------------------------------------------- #

BMI_STARTER = """\
def bmi_category(weight_kg, height_m):
    ...
"""

BMI_SOLUTION = """\
def bmi_category(weight_kg, height_m):
    if weight_kg <= 0 or height_m <= 0:
        raise ValueError("weight and height must be positive")
    bmi = weight_kg / height_m ** 2
    if bmi < 18.5:
        return "underweight"
    elif bmi < 25:
        return "normal"
    elif bmi < 30:
        return "overweight"
    else:
        return "obese"
"""

_BMI_BODY = """\
    bmi = weight_kg / height_m ** 2
    if bmi < 18.5:
        return "underweight"
    elif bmi < 25:
        return "normal"
    elif bmi < 30:
        return "overweight"
    else:
        return "obese"
"""

BMI_WRONG = [
    # no validation
    "def bmi_category(weight_kg, height_m):\n" + _BMI_BODY,
    # returns a message instead of raising
    "def bmi_category(weight_kg, height_m):\n    if weight_kg <= 0 or height_m <= 0:\n"
    '        return "invalid"\n' + _BMI_BODY,
    # <= at the boundaries: a BMI of exactly 25 counts as normal
    "def bmi_category(weight_kg, height_m):\n    if weight_kg <= 0 or height_m <= 0:\n"
    '        raise ValueError("bad input")\n'
    + _BMI_BODY.replace("< 18.5", "<= 18.5").replace("< 25", "<= 25").replace("< 30", "<= 30"),
]


def check_bmi(student):
    bmi_category = student.function("bmi_category")
    for args, expected, bmi in [((70, 1.75), "normal", "22.9"),
                                ((50, 1.80), "underweight", "15.4"),
                                ((85, 1.75), "overweight", "27.8"),
                                ((110, 1.70), "obese", "38.1"),
                                ((74, 2.0), "normal", "exactly 18.5"),
                                ((100, 2.0), "overweight", "exactly 25"),
                                ((120, 2.0), "obese", "exactly 30")]:
        r = bmi_category(*args)
        assert r == expected, (
            f"bmi_category{args!r} (BMI {bmi}): expected {expected!r}, got {r!r}."
        )
    for args in [(0, 1.70), (70, 0), (-70, 1.75), (70, -1.75)]:
        _must_raise(student, bmi_category, f"bmi_category{args!r}", *args)


# --------------------------------------------------------------------------- #
# Check 3 — min-max-mean: return a tuple
# --------------------------------------------------------------------------- #

MMM_STARTER = """\
def min_max_mean(values):
    # values: a list of at least one number
    ...
"""

MMM_SOLUTION = """\
def min_max_mean(values):
    return min(values), max(values), sum(values) / len(values)
"""

MMM_WRONG = [
    # floor division in the mean
    "def min_max_mean(values):\n    return min(values), max(values), sum(values) // len(values)\n",
    # order of the three values
    "def min_max_mean(values):\n    return max(values), min(values), sum(values) / len(values)\n",
    # only the mean comes back
    "def min_max_mean(values):\n    smallest = min(values)\n    largest = max(values)\n"
    "    return sum(values) / len(values)\n",
]


def check_mmm(student):
    min_max_mean = student.function("min_max_mean")
    for values, (lo, hi, mean) in [([3, 1, 4, 1, 5], (1, 5, 2.8)), ([7], (7, 7, 7.0)),
                                   ([-2, 2], (-2, 2, 0.0)),
                                   ([2.5, 3.5, 1.0], (1.0, 3.5, 7 / 3)),
                                   ([10, 20, 30, 45], (10, 45, 26.25))]:
        r = min_max_mean(values)
        assert isinstance(r, tuple) and len(r) == 3, (
            f"min_max_mean({values}) must return three values "
            f"(return smallest, largest, mean), got {r!r}."
        )
        assert r[0] == lo and r[1] == hi, (
            f"min_max_mean({values}): expected the smallest {lo} then the "
            f"largest {hi}, got {r[0]!r} and {r[1]!r}."
        )
        assert _is_number(r[2]) and math.isclose(r[2], mean), (
            f"min_max_mean({values}): expected the mean {mean}, got {r[2]!r}."
        )


# --------------------------------------------------------------------------- #
# Check 4 — apply-discount: a default parameter
# --------------------------------------------------------------------------- #

DISCOUNT_STARTER = """\
def apply_discount(price, pct):
    # pct is a percentage (10 means 10 %); make it optional with default 10
    ...
"""

DISCOUNT_SOLUTION = """\
def apply_discount(price, pct=10):
    return round(price * (1 - pct / 100), 2)
"""

DISCOUNT_WRONG = [
    # no default
    "def apply_discount(price, pct):\n    return round(price * (1 - pct / 100), 2)\n",
    # pct used as a fraction
    "def apply_discount(price, pct=10):\n    return round(price * (1 - pct), 2)\n",
    # not rounded
    "def apply_discount(price, pct=10):\n    return price * (1 - pct / 100)\n",
]


def check_discount(student):
    apply_discount = student.function("apply_discount")
    for args, kwargs, expected in [((50,), {}, 45.0), ((80, 25), {}, 60.0),
                                   ((19.99,), {}, 17.99), ((100,), {"pct": 0}, 100.0),
                                   ((12.5, 50), {}, 6.25), ((30, 33), {}, 20.1)]:
        call = f"apply_discount({', '.join([repr(a) for a in args] + [f'{k}={v!r}' for k, v in kwargs.items()])})"
        r = apply_discount(*args, **kwargs)
        assert _is_number(r), f"{call} must return a number, got {r!r}."
        assert r == expected, f"{call}: expected {expected}, got {r!r}."


# --------------------------------------------------------------------------- #
# Check 5 — fix-mutable-default
# --------------------------------------------------------------------------- #

BASKET_STARTER = """\
def add_item(item, basket=[]):
    # add item to basket and return it; without a basket, start a new one.
    # Bug: the second call without a basket still holds the first item.
    basket.append(item)
    return basket
"""

BASKET_SOLUTION = """\
def add_item(item, basket=None):
    if basket is None:
        basket = []
    basket.append(item)
    return basket
"""

BASKET_WRONG = [
    # the starter, unchanged
    BASKET_STARTER,
    # always a new list: the given basket is ignored
    "def add_item(item, basket=None):\n    basket = []\n    basket.append(item)\n"
    "    return basket\n",
    # None, but no new list
    "def add_item(item, basket=None):\n    basket.append(item)\n    return basket\n",
]


def check_basket(student):
    add_item = student.function("add_item")
    r = add_item("apple")
    assert r == ["apple"], f'add_item("apple"): expected ["apple"], got {r!r}.'
    r = add_item("pear")
    assert r == ["pear"], (
        f'a second call add_item("pear") must start a new basket: expected '
        f'["pear"], got {r!r}.'
    )
    r = add_item("milk", ["bread"])
    assert r == ["bread", "milk"], (
        f'add_item("milk", ["bread"]): expected ["bread", "milk"], got {r!r}.'
    )
    r = add_item("tea")
    assert r == ["tea"], f'add_item("tea") after the others: expected ["tea"], got {r!r}.'


# --------------------------------------------------------------------------- #
# Check 6 — predict-scope (text)
# --------------------------------------------------------------------------- #

def check_predict_scope(answer: str):
    words = _tokens(answer)
    assert len(words) == 2, "print shows two values: write both, separated by a space."
    assert words[0] == "10", (
        "The first value is wrong: inside bump, count is the parameter, a local "
        "name. Does assigning to it change the global count?"
    )
    assert words[1] == "11", (
        "The second value is wrong: result is what bump returns, the value it "
        "received plus 1."
    )


class Env:
    def __init__(self):
        pass

    def exercises(self):
        return [
            # --- practice, in lesson order -----------------------------------
            Exercise(
                key="greet-default", title="A default value: greet", points=0,
                starter=GREET_STARTER,
                examples=['greet("Ada") == "Hello, Ada!"',
                          'greet("Ada", "Welcome") == "Welcome, Ada!"'],
                check=check_greet, solution=GREET_SOLUTION, wrong=GREET_WRONG,
            ),
            Exercise(
                key="predict-keyword-args", kind="text",
                title="Defaults and keyword arguments: predict the output", points=0,
                check=check_predict_keyword, solution="1 kg of rice",
                wrong=["kg 1 of rice", "1 pcs of rice", "rice kg of 1"],
            ),
            Exercise(
                key="predict-none", kind="choice",
                title="A function that prints: what does print(result) show?",
                points=0, choices=NONE_CHOICES, check=check_predict_none,
                solution="None", wrong=["5", "nothing"],
            ),
            Exercise(
                key="hours-minutes", title="Return two values: hours and minutes",
                points=0, starter=HM_STARTER,
                examples=["to_hours_minutes(135) == (2, 15)"],
                check=check_hours_minutes, solution=HM_SOLUTION, wrong=HM_WRONG,
            ),
            Exercise(
                key="predict-local", kind="choice",
                title="A variable created inside a function: what happens?",
                points=0, choices=LOCAL_CHOICES, check=check_predict_local,
                solution="NameError", wrong=["0.2", "None"],
            ),
            Exercise(
                key="tax-parameter", title="A parameter instead of a global", points=0,
                starter=TAX_STARTER,
                examples=["price_with_tax(100) == 120.0",
                          "price_with_tax(100, 0.055) == 105.5"],
                check=check_tax, solution=TAX_SOLUTION, wrong=TAX_WRONG,
            ),
            Exercise(
                key="validate-percent", title="raise ValueError on a bad percentage",
                points=0, starter=PERCENT_STARTER,
                examples=["check_percentage(40) == 40",
                          "check_percentage(120)  # raises ValueError"],
                check=check_percent, solution=PERCENT_SOLUTION, wrong=PERCENT_WRONG,
            ),
            Exercise(
                key="lambda-tax", title="A lambda: add 20 % tax", points=0,
                starter=LAMBDA_STARTER, examples=["add_tax(10) == 12.0"],
                check=check_lambda, solution=LAMBDA_SOLUTION, wrong=LAMBDA_WRONG,
            ),
            # --- scored check (check.md) --------------------------------------
            Exercise(
                key="clamp", title="Clamp a value between two bounds", points=1,
                starter=CLAMP_STARTER,
                examples=["clamp(15, 0, 10) == 10", "clamp(5, 0, 10) == 5"],
                check=check_clamp, solution=CLAMP_SOLUTION, wrong=CLAMP_WRONG,
            ),
            Exercise(
                key="bmi-category", title="BMI category, with ValueError on bad input",
                points=2, starter=BMI_STARTER,
                examples=['bmi_category(70, 1.75) == "normal"',
                          "bmi_category(70, 0)  # raises ValueError"],
                check=check_bmi, solution=BMI_SOLUTION, wrong=BMI_WRONG,
            ),
            Exercise(
                key="min-max-mean", title="Smallest, largest and mean in one return",
                points=1, starter=MMM_STARTER,
                examples=["min_max_mean([3, 1, 4, 1, 5]) == (1, 5, 2.8)"],
                check=check_mmm, solution=MMM_SOLUTION, wrong=MMM_WRONG,
            ),
            Exercise(
                key="apply-discount", title="A discount with a default percentage",
                points=1, starter=DISCOUNT_STARTER,
                examples=["apply_discount(50) == 45.0", "apply_discount(80, 25) == 60.0"],
                check=check_discount, solution=DISCOUNT_SOLUTION, wrong=DISCOUNT_WRONG,
            ),
            Exercise(
                key="fix-mutable-default", title="Fix the bug: a shared default list",
                points=1, starter=BASKET_STARTER,
                examples=['add_item("apple") == ["apple"]',
                          'add_item("pear") == ["pear"]  # a new basket'],
                check=check_basket, solution=BASKET_SOLUTION, wrong=BASKET_WRONG,
            ),
            Exercise(
                key="predict-scope", kind="text",
                title="Scope: what does print(count, result) show?", points=1,
                check=check_predict_scope, solution="10 11",
                wrong=["11 11", "10 10", "11 10"],
            ),
        ]
