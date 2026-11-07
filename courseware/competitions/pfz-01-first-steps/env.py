"""Python from Zero — module 1 (First Steps): the exercise set (exercisekit contract).

Practice exercises (points=0) are embedded in the module's four lessons, right
after the concept they practise; the scored check (`c-to-f`, `seconds-to-hms`,
`is-leap-year`, `initials`, `price-line`, `predict-operators`) is embedded in
`check.md`. The list below follows lesson order.

Module 1 has no lesson on functions yet: an exercise either defines variables
(checked with `student.value`) or completes a given `def` line whose `return`
line the student writes (explained in the lesson "Variables and Numbers").

Checks run in the grader; a student value comes back as a plain value
(int, float, str, bool, None, list, tuple, dict). Every value is type-checked
before it is used in arithmetic, so a surprising answer fails the attempt
instead of crashing the check.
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


# --------------------------------------------------------------------------- #
# Lesson "Running Python" — practice: a first print
# --------------------------------------------------------------------------- #

HELLO_STARTER = """\
# Write one line below this comment that prints: Hello, Python!
"""

HELLO_SOLUTION = """\
print("Hello, Python!")
"""

HELLO_WRONG = [
    # the text without print: nothing is shown
    '"Hello, Python!"\n',
    # punctuation differs
    'print("Hello Python")\n',
]


def check_hello(student):
    printed = student.printed
    assert printed.strip() != "", (
        "Your code printed nothing: a value alone on a line is not shown, "
        "use print(...)."
    )
    assert printed.strip() == "Hello, Python!", (
        f"Expected exactly: Hello, Python!   Your code printed: {printed.strip()!r} "
        "(check the comma, the capital letters and the exclamation mark)."
    )


# --------------------------------------------------------------------------- #
# Lesson "Running Python" — practice: predict an output (text)
# --------------------------------------------------------------------------- #

def check_predict_print(answer: str):
    assert _tokens(answer) == ["14"], (
        "Python multiplies before it adds: 3 * 4 is 12, then 2 + 12 is 14."
    )


# --------------------------------------------------------------------------- #
# Lesson "Variables and Numbers" — practice: variables
# --------------------------------------------------------------------------- #

TOTAL_STARTER = """\
price = 4.5       # the price of one notebook, in euros
quantity = 3      # how many notebooks you buy

# Compute the total from the two variables above
total = ...
"""

TOTAL_SOLUTION = """\
price = 4.5
quantity = 3
total = price * quantity
"""

TOTAL_WRONG = [
    # adds instead of multiplying
    "price = 4.5\nquantity = 3\ntotal = price + quantity\n",
    # a string, not a computation
    'price = 4.5\nquantity = 3\ntotal = "price * quantity"\n',
]


def check_total(student):
    assert student.value("price") == 4.5, "Keep the line price = 4.5 as given."
    assert student.value("quantity") == 3, "Keep the line quantity = 3 as given."
    total = student.value("total")
    assert _is_number(total), (
        f"total must be a number, found {total!r}: write the computation "
        "without quotes."
    )
    assert math.isclose(total, 13.5), (
        f"3 notebooks at 4.5 euros cost 13.5 euros, your total is {total!r}."
    )
    assert "13.5" not in student.code, (
        "Compute total from price and quantity instead of typing 13.5."
    )


# --------------------------------------------------------------------------- #
# Lesson "Variables and Numbers" — practice: complete a return line
# --------------------------------------------------------------------------- #

AVERAGE_STARTER = """\
def average(a, b, c):
    return ...
"""

AVERAGE_SOLUTION = """\
def average(a, b, c):
    return (a + b + c) / 3
"""

AVERAGE_WRONG = [
    # operator precedence: only c is divided by 3
    "def average(a, b, c):\n    return a + b + c / 3\n",
    # floor division drops the decimals
    "def average(a, b, c):\n    return (a + b + c) // 3\n",
    # print instead of return
    "def average(a, b, c):\n    print((a + b + c) / 3)\n",
]


def check_average(student):
    average = student.function("average")
    r = average(2, 4, 6)
    assert r is not None, (
        "average(2, 4, 6) returned None: the result must come out with "
        "return, not print."
    )
    assert _is_number(r), f"average(2, 4, 6) must return a number, got {r!r}."
    assert math.isclose(r, 4.0), (
        f"average(2, 4, 6): expected 4.0, got {r!r} (parentheses around "
        "the sum?)."
    )
    r = average(1, 2, 2)
    assert _is_number(r) and math.isclose(r, 5 / 3), (
        f"average(1, 2, 2): expected 1.666..., got {r!r} (use /, not //)."
    )
    r = average(-3, 0, 3)
    assert _is_number(r) and math.isclose(r, 0.0, abs_tol=1e-12), (
        f"average(-3, 0, 3): expected 0.0, got {r!r}."
    )
    r = average(19.5, 12, 15)
    assert _is_number(r) and math.isclose(r, 15.5), (
        f"average(19.5, 12, 15): expected 15.5, got {r!r}."
    )


# --------------------------------------------------------------------------- #
# Lesson "Booleans and Comparisons" — practice: a comparison as a result
# --------------------------------------------------------------------------- #

ADULT_STARTER = """\
def is_adult(age):
    # True when age is 18 or more, False otherwise
    return ...
"""

ADULT_SOLUTION = """\
def is_adult(age):
    return age >= 18
"""

ADULT_WRONG = [
    # 18 itself is left out
    "def is_adult(age):\n    return age > 18\n",
    # print instead of return
    "def is_adult(age):\n    print(age >= 18)\n",
]


def check_adult(student):
    is_adult = student.function("is_adult")
    r = is_adult(40)
    assert r is not None, "is_adult(40) returned None: use return, not print."
    assert r is True, f"is_adult(40): expected True, got {r!r}."
    assert is_adult(18) is True, "is_adult(18): expected True (18 counts as adult)."
    assert is_adult(17) is False, "is_adult(17): expected False."
    assert is_adult(0) is False, "is_adult(0): expected False."


# --------------------------------------------------------------------------- #
# Lesson "Booleans and Comparisons" — practice: chained comparison (choice)
# --------------------------------------------------------------------------- #

CHAINED_CHOICES = ["True", "False", "an error"]


def check_chained(answer: str):
    assert answer == "False", (
        "3 < 5 < 4 means 3 < 5 and 5 < 4. The second part is False, "
        "so the whole is False."
    )


# --------------------------------------------------------------------------- #
# Lesson "Strings and f-strings" — practice: predict a slice (text)
# --------------------------------------------------------------------------- #

def check_predict_slice(answer: str):
    assert _tokens(answer) == ["yth"], (
        "Positions start at 0: P is 0, y is 1. word[1:4] takes positions "
        "1, 2 and 3 (4 is excluded): yth."
    )


# --------------------------------------------------------------------------- #
# Lesson "Strings and f-strings" — practice: an f-string with a format
# --------------------------------------------------------------------------- #

TEMP_STARTER = """\
def temperature_line(city, temp):
    # temperature_line("Oslo", 3.456) -> "Oslo: 3.5 °C"
    return ...
"""

TEMP_SOLUTION = """\
def temperature_line(city, temp):
    return f"{city}: {temp:.1f} °C"
"""

TEMP_WRONG = [
    # no format: all the decimals
    'def temperature_line(city, temp):\n    return f"{city}: {temp} °C"\n',
    # the braces are missing: the names are printed as text
    'def temperature_line(city, temp):\n    return "city: temp °C"\n',
]


def check_temperature_line(student):
    temperature_line = student.function("temperature_line")
    r = temperature_line("Oslo", 3.456)
    assert isinstance(r, str), (
        f'temperature_line("Oslo", 3.456) must return a str, got {r!r}.'
    )
    assert r == "Oslo: 3.5 °C", (
        f'temperature_line("Oslo", 3.456): expected "Oslo: 3.5 °C", got {r!r}.'
    )
    r = temperature_line("Cairo", 31)
    assert r == "Cairo: 31.0 °C", (
        f'temperature_line("Cairo", 31): expected "Cairo: 31.0 °C", got {r!r} '
        "(the format :.1f always shows one decimal)."
    )
    r = temperature_line("Yakutsk", -40.04)
    assert r == "Yakutsk: -40.0 °C", (
        f'temperature_line("Yakutsk", -40.04): expected "Yakutsk: -40.0 °C", '
        f"got {r!r}."
    )


# --------------------------------------------------------------------------- #
# Check 1 — c-to-f: Celsius to Fahrenheit
# --------------------------------------------------------------------------- #

C_TO_F_STARTER = """\
def c_to_f(celsius):
    return ...
"""

C_TO_F_SOLUTION = """\
def c_to_f(celsius):
    return celsius * 9 / 5 + 32
"""

C_TO_F_WRONG = [
    # the inverse ratio
    "def c_to_f(celsius):\n    return celsius * 5 / 9 + 32\n",
    # adds 32 first
    "def c_to_f(celsius):\n    return (celsius + 32) * 9 / 5\n",
]


def check_c_to_f(student):
    c_to_f = student.function("c_to_f")
    for celsius, expected in [(100, 212.0), (0, 32.0), (-40, -40.0),
                              (37, 98.6), (-273.15, -459.67)]:
        r = c_to_f(celsius)
        assert _is_number(r), f"c_to_f({celsius}) must return a number, got {r!r}."
        assert math.isclose(r, expected, abs_tol=1e-9), (
            f"c_to_f({celsius}): expected {expected}, got {r!r}."
        )


# --------------------------------------------------------------------------- #
# Check 2 — seconds-to-hms: // and %
# --------------------------------------------------------------------------- #

HMS_STARTER = """\
def seconds_to_hms(seconds):
    hours = ...
    minutes = ...
    secs = ...
    # given, do not change: formats 1, 2, 5 as "1:02:05"
    return f"{hours}:{minutes:02d}:{secs:02d}"
"""

HMS_SOLUTION = """\
def seconds_to_hms(seconds):
    hours = seconds // 3600
    minutes = seconds % 3600 // 60
    secs = seconds % 60
    return f"{hours}:{minutes:02d}:{secs:02d}"
"""

HMS_WRONG = [
    # minutes not reduced: 3725 s gives 62 minutes
    "def seconds_to_hms(seconds):\n    hours = seconds // 3600\n"
    "    minutes = seconds // 60\n    secs = seconds % 60\n"
    '    return f"{hours}:{minutes:02d}:{secs:02d}"\n',
    # seconds taken modulo an hour instead of a minute
    "def seconds_to_hms(seconds):\n    hours = seconds // 3600\n"
    "    minutes = seconds % 3600 // 60\n    secs = seconds % 3600\n"
    '    return f"{hours}:{minutes:02d}:{secs:02d}"\n',
    # / gives floats, which the :02d format refuses
    "def seconds_to_hms(seconds):\n    hours = seconds / 3600\n"
    "    minutes = seconds % 3600 / 60\n    secs = seconds % 60\n"
    '    return f"{hours}:{minutes:02d}:{secs:02d}"\n',
]


def check_hms(student):
    seconds_to_hms = student.function("seconds_to_hms")
    for seconds, expected in [(3725, "1:02:05"), (59, "0:00:59"), (0, "0:00:00"),
                              (3600, "1:00:00"), (86399, "23:59:59"),
                              (45296, "12:34:56")]:
        try:
            r = seconds_to_hms(seconds)
        except StudentError as error:
            if error.error_type != "runtime_error" or "format code" not in error.message:
                raise
            raise AssertionError(
                f"seconds_to_hms({seconds}) crashed: {error.message}. The :02d format "
                "needs whole numbers (int): compute with // and %, not /."
            ) from None
        assert r == expected, (
            f"seconds_to_hms({seconds}): expected {expected!r}, got {r!r}."
        )


# --------------------------------------------------------------------------- #
# Check 3 — is-leap-year: a boolean expression, no if
# --------------------------------------------------------------------------- #

LEAP_STARTER = """\
def is_leap_year(year):
    # one boolean expression with and / or / not: no if
    return ...
"""

LEAP_SOLUTION = """\
def is_leap_year(year):
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
"""

LEAP_WRONG = [
    # only the every-4-years rule: 1900 counts as leap
    "def is_leap_year(year):\n    return year % 4 == 0\n",
    # forgets the 400 rule: 2000 is not leap
    "def is_leap_year(year):\n    return year % 4 == 0 and year % 100 != 0\n",
    # correct, but with if
    "def is_leap_year(year):\n    if year % 400 == 0:\n        return True\n"
    "    if year % 100 == 0:\n        return False\n    return year % 4 == 0\n",
]


def check_leap(student):
    try:
        forbid(student.code, "If", "IfExp")
    except AssertionError:
        raise AssertionError(
            "The keyword if is not allowed here: return one boolean expression "
            "built with %, ==, !=, and, or."
        ) from None
    is_leap_year = student.function("is_leap_year")
    for year, expected, why in [
        (2024, True, "divisible by 4"),
        (2023, False, "not divisible by 4"),
        (1900, False, "divisible by 100 but not by 400"),
        (2000, True, "divisible by 400"),
        (2100, False, "divisible by 100 but not by 400"),
        (1600, True, "divisible by 400"),
        (1996, True, "divisible by 4, not by 100"),
    ]:
        r = is_leap_year(year)
        assert r is expected, (
            f"is_leap_year({year}): expected {expected} ({why}), got {r!r}."
        )


# --------------------------------------------------------------------------- #
# Check 4 — initials: indexing and upper()
# --------------------------------------------------------------------------- #

INITIALS_STARTER = """\
def initials(first, last):
    # initials("ada", "lovelace") -> "A.L."
    return ...
"""

INITIALS_SOLUTION = """\
def initials(first, last):
    return first[0].upper() + "." + last[0].upper() + "."
"""

INITIALS_WRONG = [
    # no dots
    "def initials(first, last):\n    return first[0].upper() + last[0].upper()\n",
    # not upper-cased
    'def initials(first, last):\n    return first[0] + "." + last[0] + "."\n',
    # position 1 is the second letter
    "def initials(first, last):\n"
    '    return first[1].upper() + "." + last[1].upper() + "."\n',
]


def check_initials(student):
    initials = student.function("initials")
    for first, last, expected in [("ada", "lovelace", "A.L."),
                                  ("Grace", "Hopper", "G.H."),
                                  ("alan", "Turing", "A.T."),
                                  ("x", "y", "X.Y.")]:
        r = initials(first, last)
        assert r == expected, (
            f"initials({first!r}, {last!r}): expected {expected!r}, got {r!r}."
        )


# --------------------------------------------------------------------------- #
# Check 5 — price-line: f-string with a number format
# --------------------------------------------------------------------------- #

PRICE_LINE_STARTER = """\
def price_line(item, quantity, unit_price):
    # price_line("Apples", 3, 0.5) -> "Apples: 3 x 0.50 = 1.50"
    return ...
"""

PRICE_LINE_SOLUTION = """\
def price_line(item, quantity, unit_price):
    total = quantity * unit_price
    return f"{item}: {quantity} x {unit_price:.2f} = {total:.2f}"
"""

PRICE_LINE_WRONG = [
    # no format: 0.5 instead of 0.50, 0.30000000000000004 ...
    "def price_line(item, quantity, unit_price):\n"
    '    return f"{item}: {quantity} x {unit_price} = {quantity * unit_price}"\n',
    # one decimal only
    "def price_line(item, quantity, unit_price):\n"
    '    return f"{item}: {quantity} x {unit_price:.1f} = {quantity * unit_price:.1f}"\n',
    # total = quantity + unit_price
    "def price_line(item, quantity, unit_price):\n"
    '    return f"{item}: {quantity} x {unit_price:.2f} = {quantity + unit_price:.2f}"\n',
]


def check_price_line(student):
    price_line = student.function("price_line")
    for args, expected in [
        (("Apples", 3, 0.5), "Apples: 3 x 0.50 = 1.50"),
        (("Pens", 3, 0.1), "Pens: 3 x 0.10 = 0.30"),
        (("Coffee", 1, 12), "Coffee: 1 x 12.00 = 12.00"),
        (("Tickets", 4, 7.25), "Tickets: 4 x 7.25 = 29.00"),
        (("Stickers", 0, 0.99), "Stickers: 0 x 0.99 = 0.00"),
    ]:
        r = price_line(*args)
        call = f"price_line{args!r}"
        assert r == expected, f"{call}: expected {expected!r}, got {r!r}."


# --------------------------------------------------------------------------- #
# Check 6 — predict-operators (text)
# --------------------------------------------------------------------------- #

def check_predict_operators(answer: str):
    words = [w.lower() for w in _tokens(answer)]
    assert len(words) == 3, (
        "print shows three values separated by spaces: write the three of them."
    )
    assert words[0] == "3", (
        "The first value is wrong: // is the floor division, it keeps only the "
        "whole part, and with two ints the result is an int."
    )
    assert words[1] == "1", (
        "The second value is wrong: % gives the remainder of the division."
    )
    assert words[2] == "false", (
        "The third value is wrong: floats are approximate (lesson Variables and "
        "Numbers). Is 0.1 + 0.2 stored as exactly 0.3?"
    )


class Env:
    def __init__(self):
        pass

    def exercises(self):
        return [
            # --- practice, in lesson order -----------------------------------
            Exercise(
                key="hello-print", title="Your first line: print a greeting",
                points=0, starter=HELLO_STARTER, examples=["Hello, Python!"],
                check=check_hello, solution=HELLO_SOLUTION, wrong=HELLO_WRONG,
            ),
            Exercise(
                key="predict-print", kind="text",
                title="What does print(2 + 3 * 4) show?", points=0,
                check=check_predict_print, solution="14", wrong=["20", "2 + 3 * 4"],
            ),
            Exercise(
                key="total-price", title="Variables: the price of three notebooks",
                points=0, starter=TOTAL_STARTER, examples=["total  # 13.5"],
                check=check_total, solution=TOTAL_SOLUTION, wrong=TOTAL_WRONG,
            ),
            Exercise(
                key="average-of-three", title="Complete a return line: average of three",
                points=0, starter=AVERAGE_STARTER, examples=["average(2, 4, 6) == 4.0"],
                check=check_average, solution=AVERAGE_SOLUTION, wrong=AVERAGE_WRONG,
            ),
            Exercise(
                key="is-adult", title="A comparison as a result: is_adult",
                points=0, starter=ADULT_STARTER,
                examples=["is_adult(40) == True", "is_adult(12) == False"],
                check=check_adult, solution=ADULT_SOLUTION, wrong=ADULT_WRONG,
            ),
            Exercise(
                key="predict-chained", kind="choice",
                title="What does print(3 < 5 < 4) show?", points=0,
                choices=CHAINED_CHOICES, check=check_chained,
                solution="False", wrong=["True", "an error"],
            ),
            Exercise(
                key="predict-slice", kind="text",
                title='word = "Python": what does print(word[1:4]) show?', points=0,
                check=check_predict_slice, solution="yth", wrong=["Pyth", "ytho", "yt"],
            ),
            Exercise(
                key="temperature-line", title="An f-string: a temperature line",
                points=0, starter=TEMP_STARTER,
                examples=['temperature_line("Oslo", 3.456) == "Oslo: 3.5 °C"'],
                check=check_temperature_line, solution=TEMP_SOLUTION, wrong=TEMP_WRONG,
            ),
            # --- scored check (check.md) --------------------------------------
            Exercise(
                key="c-to-f", title="Celsius to Fahrenheit", points=1,
                starter=C_TO_F_STARTER, examples=["c_to_f(100) == 212.0"],
                check=check_c_to_f, solution=C_TO_F_SOLUTION, wrong=C_TO_F_WRONG,
            ),
            Exercise(
                key="seconds-to-hms", title="Seconds to hours, minutes, seconds",
                points=1, starter=HMS_STARTER,
                examples=['seconds_to_hms(3725) == "1:02:05"'],
                check=check_hms, solution=HMS_SOLUTION, wrong=HMS_WRONG,
            ),
            Exercise(
                key="is-leap-year", title="Leap years, without if", points=2,
                starter=LEAP_STARTER,
                examples=["is_leap_year(2024) == True", "is_leap_year(1900) == False"],
                check=check_leap, solution=LEAP_SOLUTION, wrong=LEAP_WRONG,
            ),
            Exercise(
                key="initials", title="Initials from a first and a last name",
                points=1, starter=INITIALS_STARTER,
                examples=['initials("ada", "lovelace") == "A.L."'],
                check=check_initials, solution=INITIALS_SOLUTION, wrong=INITIALS_WRONG,
            ),
            Exercise(
                key="price-line", title="A receipt line with an f-string", points=1,
                starter=PRICE_LINE_STARTER,
                examples=['price_line("Apples", 3, 0.5) == "Apples: 3 x 0.50 = 1.50"'],
                check=check_price_line, solution=PRICE_LINE_SOLUTION,
                wrong=PRICE_LINE_WRONG,
            ),
            Exercise(
                key="predict-operators", kind="text",
                title="What does print(7 // 2, 7 % 2, 0.1 + 0.2 == 0.3) show?",
                points=1, check=check_predict_operators, solution="3 1 False",
                wrong=["3.5 1 True", "3 1 True", "3 3.5 False"],
            ),
        ]
