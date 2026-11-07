"""Python from Zero — module 2 (Decisions and Loops): the exercise set (exercisekit contract).

Practice exercises (points=0) are embedded in the module's four lessons, right
after the concept they practise; the scored check (`grade-letter`, `fizzbuzz`,
`digit-sum`, `count-vowels`, `collatz-steps`, `fix-range`) is embedded in
`check.md`. The list below follows lesson order.

Functions come in module 3: every code exercise gives the `def` line and the
student writes its body (module 1 explains the convention). Lists come in
module 4: inputs are numbers and strings, and `fizzbuzz` prints its lines
(checked with `student.capture`).

Checks run in the grader; a student value comes back as a plain value. Every
value is type-checked before arithmetic, so a surprising answer fails the
attempt instead of crashing the check.
"""
from __future__ import annotations

from exercisekit import Exercise


def _tokens(answer: str) -> list[str]:
    """A predicted output as words: commas, quotes and brackets ignored."""
    for ch in ",()[]'\"":
        answer = answer.replace(ch, " ")
    return answer.split()


def _lines(stdout: str) -> list[str]:
    return [line.strip() for line in stdout.strip().splitlines()]


# --------------------------------------------------------------------------- #
# Lesson "if, elif, else" — practice: ticket prices
# --------------------------------------------------------------------------- #

TICKET_STARTER = """\
def ticket_price(age):
    # under 12: 5 euros; 65 or more: 7 euros; everyone else: 10 euros
    ...
"""

TICKET_SOLUTION = """\
def ticket_price(age):
    if age < 12:
        return 5
    elif age >= 65:
        return 7
    else:
        return 10
"""

TICKET_WRONG = [
    # 12-year-olds get the child price
    "def ticket_price(age):\n    if age <= 12:\n        return 5\n"
    "    elif age >= 65:\n        return 7\n    else:\n        return 10\n",
    # the first test catches children and seniors alike
    "def ticket_price(age):\n    if age < 65:\n        return 10\n"
    "    elif age < 12:\n        return 5\n    else:\n        return 7\n",
]


def check_ticket(student):
    ticket_price = student.function("ticket_price")
    r = ticket_price(30)
    assert r is not None, "ticket_price(30) returned None: is a return missing?"
    for age, expected in [(30, 10), (5, 5), (11, 5), (12, 10), (64, 10),
                          (65, 7), (80, 7), (0, 5)]:
        r = ticket_price(age)
        assert r == expected, f"ticket_price({age}): expected {expected}, got {r!r}."


# --------------------------------------------------------------------------- #
# Lesson "if, elif, else" — practice: only one branch runs (text)
# --------------------------------------------------------------------------- #

def check_predict_elif(answer: str):
    words = [w.lower() for w in _tokens(answer)]
    assert words == ["warm"], (
        "25 > 20 is True, so the first branch runs and prints warm; once a "
        "branch has run, the elif and else branches are skipped."
    )


# --------------------------------------------------------------------------- #
# Lesson "for and range" — practice: range with a step
# --------------------------------------------------------------------------- #

SUM_EVEN_STARTER = """\
def sum_even(n):
    # the sum of the even numbers 0, 2, 4, ... up to n included
    total = 0
    ...
    return total
"""

SUM_EVEN_SOLUTION = """\
def sum_even(n):
    total = 0
    for k in range(0, n + 1, 2):
        total = total + k
    return total
"""

SUM_EVEN_WRONG = [
    # n itself is excluded
    "def sum_even(n):\n    total = 0\n    for k in range(0, n, 2):\n"
    "        total = total + k\n    return total\n",
    # = instead of +: keeps only the last number
    "def sum_even(n):\n    total = 0\n    for k in range(0, n + 1, 2):\n"
    "        total = k\n    return total\n",
]


def check_sum_even(student):
    sum_even = student.function("sum_even")
    for n, expected in [(10, 30), (0, 0), (1, 0), (7, 12), (100, 2550), (2, 2)]:
        r = sum_even(n)
        assert r == expected, (
            f"sum_even({n}): expected {expected}, got {r!r} "
            "(is n itself included when it is even?)."
        )


# --------------------------------------------------------------------------- #
# Lesson "for and range" — practice: predict range(2, 10, 3) (text)
# --------------------------------------------------------------------------- #

def check_predict_range(answer: str):
    assert _tokens(answer) == ["2", "5", "8"], (
        "range(2, 10, 3) starts at 2 and adds 3 while below 10: 2, 5, 8 "
        "(11 is past the end). Write the numbers separated by spaces."
    )


# --------------------------------------------------------------------------- #
# Lesson "while Loops" — practice: years until a savings target
# --------------------------------------------------------------------------- #

YEARS_STARTER = """\
def years_to_reach(balance, rate, target):
    # each year the balance grows by rate (0.05 means 5 %);
    # return how many years until the balance reaches target
    years = 0
    ...
    return years
"""

YEARS_SOLUTION = """\
def years_to_reach(balance, rate, target):
    years = 0
    while balance < target:
        balance = balance * (1 + rate)
        years = years + 1
    return years
"""

YEARS_WRONG = [
    # <= : one year too many when the target is hit exactly
    "def years_to_reach(balance, rate, target):\n    years = 0\n"
    "    while balance <= target:\n        balance = balance * (1 + rate)\n"
    "        years = years + 1\n    return years\n",
    # adds the rate itself instead of the interest
    "def years_to_reach(balance, rate, target):\n    years = 0\n"
    "    while balance < target:\n        balance = balance + rate\n"
    "        years = years + 1\n    return years\n",
]


def check_years(student):
    years_to_reach = student.function("years_to_reach")
    for args, expected in [((1000, 0.05, 2000), 15), ((100, 0.1, 100), 0),
                           ((100, 1.0, 200), 1), ((100, 0.5, 200), 2),
                           ((500, 0.02, 600), 10)]:
        r = years_to_reach(*args)
        assert r == expected, (
            f"years_to_reach{args!r}: expected {expected}, got {r!r} "
            "(the loop stops as soon as the balance reaches the target)."
        )


# --------------------------------------------------------------------------- #
# Lesson "break and continue" — practice: stop at the first vowel
# --------------------------------------------------------------------------- #

FIRST_VOWEL_STARTER = """\
def first_vowel(word):
    # the first of a, e, i, o, u in word, or "" if there is none
    found = ""
    for ch in word:
        ...
    return found
"""

FIRST_VOWEL_SOLUTION = """\
def first_vowel(word):
    found = ""
    for ch in word:
        if ch in "aeiou":
            found = ch
            break
    return found
"""

FIRST_VOWEL_WRONG = [
    # no break: keeps the last vowel
    'def first_vowel(word):\n    found = ""\n    for ch in word:\n'
    '        if ch in "aeiou":\n            found = ch\n    return found\n',
    # gives up at the first consonant
    'def first_vowel(word):\n    for ch in word:\n        if ch in "aeiou":\n'
    '            return ch\n        else:\n            return ""\n    return ""\n',
]


def check_first_vowel(student):
    first_vowel = student.function("first_vowel")
    for word, expected in [("python", "o"), ("apple", "a"), ("strength", "e"),
                           ("queue", "u"), ("rhythm", ""), ("", "")]:
        r = first_vowel(word)
        assert r == expected, f"first_vowel({word!r}): expected {expected!r}, got {r!r}."


# --------------------------------------------------------------------------- #
# Lesson "break and continue" — practice: predict continue + break (text)
# --------------------------------------------------------------------------- #

def check_predict_continue(answer: str):
    assert _tokens(answer) == ["1", "3", "5"], (
        "Even numbers hit continue and are skipped; 7 is the first odd number "
        "above 6, so break stops the loop before printing it: 1 3 5."
    )


# --------------------------------------------------------------------------- #
# Check 1 — grade-letter: an if / elif chain
# --------------------------------------------------------------------------- #

GRADE_STARTER = """\
def grade_letter(score):
    # 90 and above: "A", 80-89: "B", 70-79: "C", 60-69: "D", below 60: "F"
    ...
"""

GRADE_SOLUTION = """\
def grade_letter(score):
    if score >= 90:
        return "A"
    elif score >= 80:
        return "B"
    elif score >= 70:
        return "C"
    elif score >= 60:
        return "D"
    else:
        return "F"
"""

GRADE_WRONG = [
    # strict comparisons: 90 is a B
    'def grade_letter(score):\n    if score > 90:\n        return "A"\n'
    '    elif score > 80:\n        return "B"\n    elif score > 70:\n        return "C"\n'
    '    elif score > 60:\n        return "D"\n    else:\n        return "F"\n',
    # independent ifs: the last true test wins
    'def grade_letter(score):\n    letter = "F"\n    if score >= 90:\n        letter = "A"\n'
    '    if score >= 80:\n        letter = "B"\n    if score >= 70:\n        letter = "C"\n'
    '    if score >= 60:\n        letter = "D"\n    return letter\n',
    # tests in the wrong order
    'def grade_letter(score):\n    if score >= 60:\n        return "D"\n'
    '    elif score >= 70:\n        return "C"\n    elif score >= 80:\n        return "B"\n'
    '    elif score >= 90:\n        return "A"\n    else:\n        return "F"\n',
]


def check_grade(student):
    grade_letter = student.function("grade_letter")
    for score, expected in [(95, "A"), (90, "A"), (100, "A"), (89.5, "B"), (80, "B"),
                            (79, "C"), (70, "C"), (65, "D"), (60, "D"), (59.9, "F"),
                            (0, "F")]:
        r = grade_letter(score)
        assert r == expected, f"grade_letter({score}): expected {expected!r}, got {r!r}."


# --------------------------------------------------------------------------- #
# Check 2 — fizzbuzz: a loop that prints
# --------------------------------------------------------------------------- #

FIZZBUZZ_STARTER = """\
def fizzbuzz(n):
    # print one line for each number from 1 to n
    ...
"""

FIZZBUZZ_SOLUTION = """\
def fizzbuzz(n):
    for i in range(1, n + 1):
        if i % 15 == 0:
            print("FizzBuzz")
        elif i % 3 == 0:
            print("Fizz")
        elif i % 5 == 0:
            print("Buzz")
        else:
            print(i)
"""

FIZZBUZZ_WRONG = [
    # 3 tested first: 15 prints Fizz
    "def fizzbuzz(n):\n    for i in range(1, n + 1):\n        if i % 3 == 0:\n"
    '            print("Fizz")\n        elif i % 5 == 0:\n            print("Buzz")\n'
    '        elif i % 15 == 0:\n            print("FizzBuzz")\n        else:\n'
    "            print(i)\n",
    # range(n): starts at 0 and stops before n
    "def fizzbuzz(n):\n    for i in range(n):\n        if i % 15 == 0:\n"
    '            print("FizzBuzz")\n        elif i % 3 == 0:\n            print("Fizz")\n'
    '        elif i % 5 == 0:\n            print("Buzz")\n        else:\n'
    "            print(i)\n",
]


def _fizzbuzz_lines(n: int) -> list[str]:
    out = []
    for i in range(1, n + 1):
        out.append("FizzBuzz" if i % 15 == 0 else "Fizz" if i % 3 == 0
                   else "Buzz" if i % 5 == 0 else str(i))
    return out


def check_fizzbuzz(student):
    fizzbuzz = student.function("fizzbuzz")
    for n in (15, 1, 5, 31, 0):
        got = _lines(student.capture(fizzbuzz, n).stdout)
        expected = _fizzbuzz_lines(n)
        assert got or not expected, (
            f"fizzbuzz({n}) printed nothing: the lines must be shown with "
            "print(...) inside the loop, not returned."
        )
        assert len(got) == len(expected), (
            f"fizzbuzz({n}) must print {len(expected)} line(s), one per number "
            f"from 1 to {n}; it printed {len(got)}."
        )
        for i, (g, e) in enumerate(zip(got, expected), start=1):
            assert g == e, f"fizzbuzz({n}), line {i}: expected {e!r}, got {g!r}."


# --------------------------------------------------------------------------- #
# Check 3 — digit-sum: a while loop with % and //
# --------------------------------------------------------------------------- #

DIGIT_SUM_STARTER = """\
def digit_sum(n):
    # n is a whole number, 0 or more
    total = 0
    ...
    return total
"""

DIGIT_SUM_SOLUTION = """\
def digit_sum(n):
    total = 0
    while n > 0:
        total = total + n % 10
        n = n // 10
    return total
"""

DIGIT_SUM_WRONG = [
    # stops one digit too early
    "def digit_sum(n):\n    total = 0\n    while n > 9:\n"
    "        total = total + n % 10\n        n = n // 10\n    return total\n",
    # = instead of +: keeps the last digit seen
    "def digit_sum(n):\n    total = 0\n    while n > 0:\n"
    "        total = n % 10\n        n = n // 10\n    return total\n",
]


def check_digit_sum(student):
    digit_sum = student.function("digit_sum")
    for n, expected in [(1234, 10), (7, 7), (0, 0), (9999, 36), (1000, 1),
                        (505, 10), (2026, 10)]:
        r = digit_sum(n)
        assert r == expected, f"digit_sum({n}): expected {expected}, got {r!r}."


# --------------------------------------------------------------------------- #
# Check 4 — count-vowels: a for loop over a string
# --------------------------------------------------------------------------- #

COUNT_VOWELS_STARTER = """\
def count_vowels(text):
    # count a, e, i, o, u, in lowercase or capitals
    count = 0
    ...
    return count
"""

COUNT_VOWELS_SOLUTION = """\
def count_vowels(text):
    count = 0
    for ch in text.lower():
        if ch in "aeiou":
            count = count + 1
    return count
"""

COUNT_VOWELS_WRONG = [
    # capitals not counted
    "def count_vowels(text):\n    count = 0\n    for ch in text:\n"
    '        if ch in "aeiou":\n            count = count + 1\n    return count\n',
    # y counted as a vowel
    "def count_vowels(text):\n    count = 0\n    for ch in text.lower():\n"
    '        if ch in "aeiouy":\n            count = count + 1\n    return count\n',
]


def check_count_vowels(student):
    count_vowels = student.function("count_vowels")
    for text, expected in [("Hello World", 3), ("", 0), ("AEIOU aeiou", 10),
                           ("rhythm", 0), ("Programming in Python", 5),
                           ("Oxford", 2)]:
        r = count_vowels(text)
        assert r == expected, f"count_vowels({text!r}): expected {expected}, got {r!r}."


# --------------------------------------------------------------------------- #
# Check 5 — collatz-steps: a while loop with a condition inside
# --------------------------------------------------------------------------- #

COLLATZ_STARTER = """\
def collatz_steps(n):
    # n >= 1. Even: halve it. Odd: 3 * n + 1. Count the steps to reach 1.
    steps = 0
    ...
    return steps
"""

COLLATZ_SOLUTION = """\
def collatz_steps(n):
    steps = 0
    while n != 1:
        if n % 2 == 0:
            n = n // 2
        else:
            n = 3 * n + 1
        steps = steps + 1
    return steps
"""

COLLATZ_WRONG = [
    # counts one step too many
    "def collatz_steps(n):\n    steps = 1\n    while n != 1:\n        if n % 2 == 0:\n"
    "            n = n // 2\n        else:\n            n = 3 * n + 1\n"
    "        steps = steps + 1\n    return steps\n",
    # stops at 2 instead of 1
    "def collatz_steps(n):\n    steps = 0\n    while n > 2:\n        if n % 2 == 0:\n"
    "            n = n // 2\n        else:\n            n = 3 * n + 1\n"
    "        steps = steps + 1\n    return steps\n",
]


def check_collatz(student):
    collatz_steps = student.function("collatz_steps")
    for n, expected in [(6, 8), (1, 0), (2, 1), (7, 16), (27, 111), (97, 118)]:
        r = collatz_steps(n)
        assert r == expected, f"collatz_steps({n}): expected {expected}, got {r!r}."


# --------------------------------------------------------------------------- #
# Check 6 — fix-range: an off-by-one range
# --------------------------------------------------------------------------- #

FIX_RANGE_STARTER = """\
def sum_up_to(n):
    # should return 1 + 2 + ... + n, but has a bug: find it and fix it
    total = 0
    for i in range(n):
        total = total + i
    return total
"""

FIX_RANGE_SOLUTION = """\
def sum_up_to(n):
    total = 0
    for i in range(1, n + 1):
        total = total + i
    return total
"""

FIX_RANGE_WRONG = [
    # the starter, unchanged
    FIX_RANGE_STARTER,
    # starts at 1 but still stops before n
    "def sum_up_to(n):\n    total = 0\n    for i in range(1, n):\n"
    "        total = total + i\n    return total\n",
]


def check_fix_range(student):
    sum_up_to = student.function("sum_up_to")
    for n, expected in [(4, 10), (1, 1), (0, 0), (100, 5050), (10, 55)]:
        r = sum_up_to(n)
        assert r == expected, (
            f"sum_up_to({n}): expected {expected}, got {r!r} "
            "(which numbers does your range produce?)."
        )


class Env:
    def __init__(self):
        pass

    def exercises(self):
        return [
            # --- practice, in lesson order -----------------------------------
            Exercise(
                key="ticket-price", title="if / elif / else: ticket prices", points=0,
                starter=TICKET_STARTER,
                examples=["ticket_price(30) == 10", "ticket_price(70) == 7"],
                check=check_ticket, solution=TICKET_SOLUTION, wrong=TICKET_WRONG,
            ),
            Exercise(
                key="predict-elif", kind="text",
                title="Which branch runs? Predict the output", points=0,
                check=check_predict_elif, solution="warm",
                wrong=["warm mild", "mild", "warm mild cold"],
            ),
            Exercise(
                key="sum-even", title="range with a step: sum of even numbers",
                points=0, starter=SUM_EVEN_STARTER, examples=["sum_even(10) == 30"],
                check=check_sum_even, solution=SUM_EVEN_SOLUTION, wrong=SUM_EVEN_WRONG,
            ),
            Exercise(
                key="predict-range", kind="text",
                title="What does a loop over range(2, 10, 3) print?", points=0,
                check=check_predict_range, solution="2 5 8",
                wrong=["2 5 8 11", "2 3 4 5 6 7 8 9", "3 6 9"],
            ),
            Exercise(
                key="years-to-reach", title="while: years until a savings target",
                points=0, starter=YEARS_STARTER,
                examples=["years_to_reach(1000, 0.05, 2000) == 15"],
                check=check_years, solution=YEARS_SOLUTION, wrong=YEARS_WRONG,
            ),
            Exercise(
                key="first-vowel", title="break: the first vowel of a word", points=0,
                starter=FIRST_VOWEL_STARTER,
                examples=['first_vowel("python") == "o"', 'first_vowel("rhythm") == ""'],
                check=check_first_vowel, solution=FIRST_VOWEL_SOLUTION,
                wrong=FIRST_VOWEL_WRONG,
            ),
            Exercise(
                key="predict-continue", kind="text",
                title="continue and break: predict the output", points=0,
                check=check_predict_continue, solution="1 3 5",
                wrong=["1 3 5 7", "1 3 5 7 9", "2 4 6"],
            ),
            # --- scored check (check.md) --------------------------------------
            Exercise(
                key="grade-letter", title="A letter grade from a score", points=1,
                starter=GRADE_STARTER,
                examples=['grade_letter(85) == "B"', 'grade_letter(42) == "F"'],
                check=check_grade, solution=GRADE_SOLUTION, wrong=GRADE_WRONG,
            ),
            Exercise(
                key="fizzbuzz", title="FizzBuzz", points=1, starter=FIZZBUZZ_STARTER,
                examples=["fizzbuzz(5) prints 1, 2, Fizz, 4, Buzz on five lines"],
                check=check_fizzbuzz, solution=FIZZBUZZ_SOLUTION, wrong=FIZZBUZZ_WRONG,
            ),
            Exercise(
                key="digit-sum", title="The sum of the digits of a number", points=1,
                starter=DIGIT_SUM_STARTER, examples=["digit_sum(1234) == 10"],
                check=check_digit_sum, solution=DIGIT_SUM_SOLUTION,
                wrong=DIGIT_SUM_WRONG,
            ),
            Exercise(
                key="count-vowels", title="Count the vowels of a text", points=1,
                starter=COUNT_VOWELS_STARTER, examples=['count_vowels("Hello World") == 3'],
                check=check_count_vowels, solution=COUNT_VOWELS_SOLUTION,
                wrong=COUNT_VOWELS_WRONG,
            ),
            Exercise(
                key="collatz-steps", title="Collatz steps", points=2,
                starter=COLLATZ_STARTER, examples=["collatz_steps(6) == 8"],
                check=check_collatz, solution=COLLATZ_SOLUTION, wrong=COLLATZ_WRONG,
            ),
            Exercise(
                key="fix-range", title="Fix the bug: an off-by-one range", points=1,
                starter=FIX_RANGE_STARTER, examples=["sum_up_to(4) == 10"],
                check=check_fix_range, solution=FIX_RANGE_SOLUTION, wrong=FIX_RANGE_WRONG,
            ),
        ]
