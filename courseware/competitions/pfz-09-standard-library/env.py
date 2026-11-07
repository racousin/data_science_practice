"""Python from Zero — Module 9 (modules and the standard library): the exercise set.

Practice exercises (points=0) are embedded in the module's lessons right after
the concept they practise; the scored ones (points >= 1) in its check lesson
(`content/python-from-zero/pfz-09-standard-library/check.md`). Keys are the
lesson directives' `key=`.

Student values come back to the grader as plain values: a tuple comes back as
a tuple, a `datetime.date` / `timedelta` as itself, but a `Counter` or a
`defaultdict` is not a plain dict and comes back as a handle, so the
statements ask for `dict(...)` / lists, and the checks test the type first.
"""
from __future__ import annotations

import json
import math
from datetime import date

from exercisekit import Exercise


def as_pairs(value, what: str) -> list[list]:
    """A list of 2-item tuples / lists, as lists (asserts the shape)."""
    assert isinstance(value, list), f"{what}: expected a list, got {value!r}"
    for item in value:
        assert isinstance(item, (list, tuple)) and len(item) == 2, \
            f"{what}: every element should be a pair like (a, b), got {item!r}"
    return [list(item) for item in value]


# --------------------------------------------------------------------------- #
# Practice 1 (imports): circle_area with math.pi
# --------------------------------------------------------------------------- #

CIRCLE_STARTER = """\
import math


def circle_area(radius):
    # math.pi times the radius squared
    ...
"""

CIRCLE_SOLUTION = """\
import math


def circle_area(radius):
    return math.pi * radius ** 2
"""

CIRCLE_WRONG = [
    # 3.14 instead of math.pi
    "def circle_area(radius):\n    return 3.14 * radius ** 2\n",
    # forgets the import: NameError
    "def circle_area(radius):\n    return math.pi * radius ** 2\n",
]


def check_circle_area(student):
    circle_area = student.function("circle_area")
    for r in (1, 2.5, 0, 10):
        got = circle_area(r)
        expected = math.pi * r ** 2
        assert isinstance(got, (int, float)) and math.isclose(got, expected, rel_tol=1e-12, abs_tol=1e-12), (
            f"circle_area({r}): expected {expected!r} (use math.pi), got {got!r}"
        )


# --------------------------------------------------------------------------- #
# Practice 2 (imports): which call works? — choice
# --------------------------------------------------------------------------- #

IMPORT_CHOICES = ["sqrt(16)", "math.sqrt(16)", "math.sqrt.16", "import sqrt(16)"]


def check_import(answer: str):
    assert answer == "sqrt(16)", (
        "from math import sqrt binds the name sqrt only: the name math is not "
        "defined, so math.sqrt(16) raises NameError"
    )


# --------------------------------------------------------------------------- #
# Practice 3 (collections): best_seller with Counter
# --------------------------------------------------------------------------- #

BEST_SELLER_STARTER = """\
from collections import Counter


def best_seller(sales):
    # sales: a list of product names, one per item sold.
    # Return the name sold most often (the first one on a tie).
    ...
"""

BEST_SELLER_SOLUTION = """\
from collections import Counter


def best_seller(sales):
    return Counter(sales).most_common(1)[0][0]
"""

BEST_SELLER_WRONG = [
    # returns the pair, not the name
    BEST_SELLER_SOLUTION.replace("most_common(1)[0][0]", "most_common(1)[0]"),
    # the last name on a tie
    "def best_seller(sales):\n    counts = {}\n    for s in sales:\n"
    "        counts[s] = counts.get(s, 0) + 1\n    best = None\n"
    "    for name, n in counts.items():\n        if best is None or n >= counts[best]:\n"
    "            best = name\n    return best\n",
]


def check_best_seller(student):
    best_seller = student.function("best_seller")
    cases = [
        (["tea", "coffee", "tea", "juice", "tea", "coffee"], "tea"),
        (["pen"], "pen"),
        (["ink", "pen", "pen", "ink"], "ink"),
        (["a", "b", "c", "c"], "c"),
    ]
    for sales, expected in cases:
        r = best_seller(sales)
        assert r == expected, f"best_seller({sales!r}): expected {expected!r}, got {r!r}"


# --------------------------------------------------------------------------- #
# Practice 4 (collections): group_by_length with defaultdict
# --------------------------------------------------------------------------- #

GROUP_STARTER = """\
from collections import defaultdict


def group_by_length(words):
    # {length: [words of that length, in order]}, returned as a plain dict
    ...
"""

GROUP_SOLUTION = """\
from collections import defaultdict


def group_by_length(words):
    groups = defaultdict(list)
    for word in words:
        groups[len(word)].append(word)
    return dict(groups)
"""

GROUP_WRONG = [
    # returns the defaultdict itself
    GROUP_SOLUTION.replace("return dict(groups)", "return groups"),
    # the last word of each length only
    "def group_by_length(words):\n    groups = {}\n    for word in words:\n"
    "        groups[len(word)] = [word]\n    return groups\n",
]


def check_group(student):
    group_by_length = student.function("group_by_length")
    words = ["fig", "kiwi", "pear", "plum", "apple", "yam"]
    r = group_by_length(words)
    assert isinstance(r, dict), (
        f"group_by_length should return a plain dict: wrap it, return dict(groups) "
        f"(got {student.typename(r)})"
    )
    expected = {3: ["fig", "yam"], 4: ["kiwi", "pear", "plum"], 5: ["apple"]}
    assert r == expected, f"group_by_length({words!r}): expected {expected!r}, got {r!r}"
    r = group_by_length([])
    assert r == {}, f"group_by_length([]): expected {{}}, got {r!r}"


# --------------------------------------------------------------------------- #
# Practice 5 (itertools): match_schedule with combinations
# --------------------------------------------------------------------------- #

SCHEDULE_STARTER = """\
from itertools import combinations


def match_schedule(teams):
    # every pair of teams plays once: a list of (team1, team2) tuples
    ...
"""

SCHEDULE_SOLUTION = """\
from itertools import combinations


def match_schedule(teams):
    return list(combinations(teams, 2))
"""

SCHEDULE_WRONG = [
    # permutations: each match twice
    "from itertools import permutations\n\n\ndef match_schedule(teams):\n"
    "    return list(permutations(teams, 2))\n",
    # the combinations object itself, not a list
    SCHEDULE_SOLUTION.replace("return list(combinations(teams, 2))", "return combinations(teams, 2)"),
]


def check_schedule(student):
    match_schedule = student.function("match_schedule")
    r = match_schedule(["A", "B", "C"])
    assert isinstance(r, list), f"match_schedule should return a list: wrap it in list(...) (got {student.typename(r)})"
    got = as_pairs(r, "match_schedule(['A', 'B', 'C'])")
    assert got == [["A", "B"], ["A", "C"], ["B", "C"]], \
        f"match_schedule(['A', 'B', 'C']): expected [('A', 'B'), ('A', 'C'), ('B', 'C')], got {r!r}"
    got = as_pairs(match_schedule(["Lyon", "Nice", "Lille", "Brest"]), "4 teams")
    assert len(got) == 6, f"4 teams play 6 matches, got {len(got)}"
    assert match_schedule(["Solo"]) == [], "a single team plays no match: expected []"


# --------------------------------------------------------------------------- #
# Practice 6 (math): distance between two points
# --------------------------------------------------------------------------- #

DISTANCE_STARTER = """\
import math


def distance(p, q):
    # p and q are (x, y) points; return the straight-line distance,
    # rounded to 2 decimals
    ...
"""

DISTANCE_SOLUTION = """\
import math


def distance(p, q):
    return round(math.dist(p, q), 2)
"""

DISTANCE_WRONG = [
    # forgets the square root
    "def distance(p, q):\n    return round((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2, 2)\n",
    # not rounded
    "import math\n\n\ndef distance(p, q):\n    return math.dist(p, q)\n",
]


def check_distance(student):
    distance = student.function("distance")
    for p, q, expected in [([0, 0], [3, 4], 5.0), ([1, 2], [4, 6], 5.0), ([0, 0], [1, 1], 1.41),
                           ([2, 2], [2, 2], 0.0), ([-1, 0], [2, 5], 5.83)]:
        r = distance(p, q)
        assert r == expected, f"distance({tuple(p)}, {tuple(q)}): expected {expected}, got {r!r}"


# --------------------------------------------------------------------------- #
# Practice 7 (datetime): weekday_name
# --------------------------------------------------------------------------- #

WEEKDAY_STARTER = """\
from datetime import date

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday"]


def weekday_name(iso):
    # iso is a date as "YYYY-MM-DD"; return its day name
    ...
"""

WEEKDAY_SOLUTION = """\
from datetime import date

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday"]


def weekday_name(iso):
    return DAYS[date.fromisoformat(iso).weekday()]
"""

WEEKDAY_WRONG = [
    # isoweekday() counts from 1: one day late
    WEEKDAY_SOLUTION.replace(".weekday()]", ".isoweekday() % 7]"),
]


def check_weekday(student):
    weekday_name = student.function("weekday_name")
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    for iso in ["2026-11-06", "2000-01-01", "2024-02-29", "2026-11-09", "1969-07-20"]:
        expected = days[date.fromisoformat(iso).weekday()]
        r = weekday_name(iso)
        assert r == expected, f"weekday_name({iso!r}): expected {expected!r}, got {r!r}"


# --------------------------------------------------------------------------- #
# Practice 8 (json): predict json.dumps — text
# --------------------------------------------------------------------------- #

def check_json_predict(answer: str):
    text = answer.strip().strip("'")
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = None
    assert parsed == {"open": True, "note": None, "sizes": [1, 2]} and "true" in text and "null" in text, (
        'json.dumps writes True as true, None as null and a tuple as a list: '
        '{"open": true, "note": null, "sizes": [1, 2]}'
    )


# --------------------------------------------------------------------------- #
# Scored 1: days_between
# --------------------------------------------------------------------------- #

DAYS_BETWEEN_STARTER = """\
from datetime import date


def days_between(start, end):
    # start and end are dates as "YYYY-MM-DD"; return the number of days
    # from start to end (negative if end is before start)
    ...
"""

DAYS_BETWEEN_SOLUTION = """\
from datetime import date


def days_between(start, end):
    return (date.fromisoformat(end) - date.fromisoformat(start)).days
"""

DAYS_BETWEEN_WRONG = [
    # always positive
    DAYS_BETWEEN_SOLUTION.replace("return (date", "return abs((date").replace(").days", ").days)"),
    # returns the timedelta, not a number of days
    DAYS_BETWEEN_SOLUTION.replace(").days", ")"),
    # subtracts the day numbers only
    "def days_between(start, end):\n    return int(end[8:]) - int(start[8:])\n",
]


def check_days_between(student):
    days_between = student.function("days_between")
    cases = [
        ("2026-03-01", "2026-03-15", 14),
        ("2026-01-30", "2026-03-02", 31),
        ("2024-02-28", "2024-03-01", 2),
        ("2026-12-31", "2026-12-25", -6),
        ("2025-12-31", "2026-01-01", 1),
        ("2026-05-05", "2026-05-05", 0),
    ]
    for start, end, expected in cases:
        r = days_between(start, end)
        assert type(r) is int and r == expected, (
            f"days_between({start!r}, {end!r}): expected {expected} (an int), got {r!r}"
        )


# --------------------------------------------------------------------------- #
# Scored 2: sort_dates, from "DD/MM/YYYY" to sorted ISO dates
# --------------------------------------------------------------------------- #

SORT_DATES_STARTER = """\
from datetime import datetime


def sort_dates(dates):
    # dates: strings "DD/MM/YYYY". Return them sorted from the oldest
    # to the newest, written as "YYYY-MM-DD".
    ...
"""

SORT_DATES_SOLUTION = """\
from datetime import datetime


def sort_dates(dates):
    parsed = [datetime.strptime(d, "%d/%m/%Y") for d in dates]
    return [d.strftime("%Y-%m-%d") for d in sorted(parsed)]
"""

SORT_DATES_WRONG = [
    # sorts the text: by day first
    "from datetime import datetime\n\n\ndef sort_dates(dates):\n"
    "    return [datetime.strptime(d, '%d/%m/%Y').strftime('%Y-%m-%d') for d in sorted(dates)]\n",
    # keeps the input format
    "from datetime import datetime\n\n\ndef sort_dates(dates):\n"
    "    return sorted(dates, key=lambda d: datetime.strptime(d, '%d/%m/%Y'))\n",
    # month and day swapped in the output
    SORT_DATES_SOLUTION.replace('"%Y-%m-%d"', '"%Y-%d-%m"'),
]


def check_sort_dates(student):
    sort_dates = student.function("sort_dates")
    cases = [
        (["25/12/2026", "01/03/2026", "14/07/2025"], ["2025-07-14", "2026-03-01", "2026-12-25"]),
        (["02/01/2026", "01/02/2026", "31/12/2025"], ["2025-12-31", "2026-01-02", "2026-02-01"]),
        (["29/02/2024"], ["2024-02-29"]),
        ([], []),
    ]
    for dates, expected in cases:
        r = sort_dates(dates)
        assert r == expected, f"sort_dates({dates!r}): expected {expected!r}, got {r!r}"


# --------------------------------------------------------------------------- #
# Scored 3: pairs_summing_to with itertools.combinations
# --------------------------------------------------------------------------- #

PAIRS_STARTER = """\
from itertools import combinations


def pairs_summing_to(numbers, target):
    # every pair (a, b) of two different positions of numbers, in the
    # order combinations gives them, such that a + b == target
    ...
"""

PAIRS_SOLUTION = """\
from itertools import combinations


def pairs_summing_to(numbers, target):
    return [(a, b) for a, b in combinations(numbers, 2) if a + b == target]
"""

PAIRS_WRONG = [
    # permutations: each pair twice
    "from itertools import permutations\n\n\ndef pairs_summing_to(numbers, target):\n"
    "    return [(a, b) for a, b in permutations(numbers, 2) if a + b == target]\n",
    # product: a number paired with itself
    "from itertools import product\n\n\ndef pairs_summing_to(numbers, target):\n"
    "    return [(a, b) for a, b in product(numbers, repeat=2)\n"
    "            if a <= b and a + b == target]\n",
]


def check_pairs(student):
    pairs = student.function("pairs_summing_to")
    cases = [
        ([1, 2, 3, 4, 5], 6, [[1, 5], [2, 4]]),
        ([2, 4, 1, 5], 6, [[2, 4], [1, 5]]),
        ([3, 3, 4], 6, [[3, 3]]),
        ([10, 20], 50, []),
        ([], 0, []),
        ([-2, 7, 5, 0], 5, [[-2, 7], [5, 0]]),
    ]
    for numbers, target, expected in cases:
        r = pairs(numbers, target)
        got = as_pairs(r, f"pairs_summing_to({numbers!r}, {target})")
        assert got == expected, (
            f"pairs_summing_to({numbers!r}, {target}): expected "
            f"{[tuple(p) for p in expected]!r}, got {r!r}"
        )


# --------------------------------------------------------------------------- #
# Scored 4: most_common_words with Counter
# --------------------------------------------------------------------------- #

WORDS_STARTER = """\
from collections import Counter


def most_common_words(text, n):
    # the n most frequent words of text, as a list of (word, count)
    # pairs: lowercase, punctuation .,!?;: removed from each word
    ...
"""

WORDS_SOLUTION = """\
from collections import Counter


def most_common_words(text, n):
    words = [w.strip(".,!?;:") for w in text.lower().split()]
    return Counter(w for w in words if w).most_common(n)
"""

WORDS_WRONG = [
    # not lowercased
    WORDS_SOLUTION.replace("text.lower().split()", "text.split()"),
    # punctuation kept
    WORDS_SOLUTION.replace('w.strip(".,!?;:")', "w"),
    # the words only, without the counts
    WORDS_SOLUTION.replace("return Counter(w for w in words if w).most_common(n)",
                           "return [w for w, c in Counter(w for w in words if w).most_common(n)]"),
]


def check_words(student):
    most_common_words = student.function("most_common_words")
    text = "The cat sat. The dog sat! A cat, the end."
    cases = [
        (text, 2, [["the", 3], ["cat", 2]]),
        (text, 3, [["the", 3], ["cat", 2], ["sat", 2]]),
        ("Rain, rain, go away!", 1, [["rain", 2]]),
        ("", 3, []),
        ("one two three", 5, [["one", 1], ["two", 1], ["three", 1]]),
    ]
    for t, n, expected in cases:
        r = most_common_words(t, n)
        got = as_pairs(r, f"most_common_words({t!r}, {n})")
        assert got == expected, (
            f"most_common_words({t!r}, {n}): expected {[tuple(p) for p in expected]!r}, got {r!r}"
        )


# --------------------------------------------------------------------------- #
# Scored 5: to_json
# --------------------------------------------------------------------------- #

TO_JSON_STARTER = """\
import json


def to_json(scores):
    # scores: {name: score}. Return a JSON text: a list of objects
    # {"name": ..., "score": ...}, best score first, ties by name.
    ...
"""

TO_JSON_SOLUTION = """\
import json


def to_json(scores):
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return json.dumps([{"name": n, "score": s} for n, s in ranked])
"""

TO_JSON_WRONG = [
    # the dict as it is, not a list of objects
    "import json\n\n\ndef to_json(scores):\n    return json.dumps(scores)\n",
    # str() of a list is not JSON (single quotes)
    TO_JSON_SOLUTION.replace("return json.dumps(", "return str("),
    # worst score first
    TO_JSON_SOLUTION.replace("(-item[1], item[0])", "(item[1], item[0])"),
    # returns the list, not a text
    TO_JSON_SOLUTION.replace("return json.dumps(", "return ("),
]


def check_to_json(student):
    to_json = student.function("to_json")
    cases = [
        {"ana": 14, "bob": 17, "eve": 11},
        {"zoe": 12.5, "max": 15, "ada": 15},
        {},
    ]
    for scores in cases:
        r = to_json(scores)
        assert isinstance(r, str), f"to_json({scores!r}) should return a str (json.dumps), got {r!r}"
        try:
            parsed = json.loads(r)
        except ValueError:
            raise AssertionError(f"to_json({scores!r}) is not valid JSON: {r!r}") from None
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        expected = [{"name": n, "score": s} for n, s in ranked]
        assert parsed == expected, (
            f"to_json({scores!r}): expected the JSON of {expected!r}, got {r!r}"
        )


# --------------------------------------------------------------------------- #
# Scored 6: from_json
# --------------------------------------------------------------------------- #

FROM_JSON_STARTER = """\
import json


def from_json(text):
    # text: a JSON list of objects {"name": ..., "score": ...}.
    # Return a dict {name: score}; skip the objects that have no "score".
    ...
"""

FROM_JSON_SOLUTION = """\
import json


def from_json(text):
    scores = {}
    for entry in json.loads(text):
        if "score" in entry:
            scores[entry["name"]] = entry["score"]
    return scores
"""

FROM_JSON_WRONG = [
    # json.load reads a file, not a text
    FROM_JSON_SOLUTION.replace("json.loads(text)", "json.load(text)"),
    # an entry without a score crashes
    FROM_JSON_SOLUTION.replace('        if "score" in entry:\n            scores', "        scores"),
    # returns the parsed list as it is
    "import json\n\n\ndef from_json(text):\n    return json.loads(text)\n",
]


def check_from_json(student):
    from_json = student.function("from_json")
    text = '[{"name": "bob", "score": 17}, {"name": "ana", "score": 14.5}]'
    r = from_json(text)
    assert r == {"bob": 17, "ana": 14.5}, f"from_json({text!r}): expected {{'bob': 17, 'ana': 14.5}}, got {r!r}"
    text = '[{"name": "eve"}, {"name": "max", "score": 0}]'
    r = from_json(text)
    assert r == {"max": 0}, f"from_json({text!r}): expected {{'max': 0}} (eve has no score), got {r!r}"
    r = from_json("[]")
    assert r == {}, f"from_json('[]'): expected {{}}, got {r!r}"
    try:
        with student.raises(ValueError):
            from_json("not json")
    except AssertionError:
        raise AssertionError("from_json('not json') should raise an error (json.loads does)") from None


# --------------------------------------------------------------------------- #
# Scored 7: predict date arithmetic — text
# --------------------------------------------------------------------------- #

def check_predict_date(answer: str):
    assert answer.strip().strip("'\"") == "2026-03-01", (
        "2026 is not a leap year: February has 28 days, so two days after "
        "2026-02-27 is 2026-03-01, and print shows a date as YYYY-MM-DD"
    )


class Env:
    def __init__(self):
        pass

    def exercises(self):
        return [
            # --- practice, in lesson order -------------------------------------
            Exercise(
                key="circle-area", title="circle_area with math.pi", points=0,
                starter=CIRCLE_STARTER, examples=["circle_area(1) == math.pi"],
                check=check_circle_area, solution=CIRCLE_SOLUTION, wrong=CIRCLE_WRONG,
            ),
            Exercise(
                key="from-import", kind="choice", points=0,
                title="After from math import sqrt, which call works?",
                choices=IMPORT_CHOICES, check=check_import, solution="sqrt(16)",
                wrong=["math.sqrt(16)", "import sqrt(16)"],
            ),
            Exercise(
                key="best-seller", title="best_seller with Counter", points=0,
                starter=BEST_SELLER_STARTER, examples=['best_seller(["tea", "coffee", "tea"]) == "tea"'],
                check=check_best_seller, solution=BEST_SELLER_SOLUTION, wrong=BEST_SELLER_WRONG,
            ),
            Exercise(
                key="group-by-length", title="group_by_length with defaultdict", points=0,
                starter=GROUP_STARTER, examples=['group_by_length(["fig", "kiwi", "yam"]) == {3: ["fig", "yam"], 4: ["kiwi"]}'],
                check=check_group, solution=GROUP_SOLUTION, wrong=GROUP_WRONG,
            ),
            Exercise(
                key="match-schedule", title="match_schedule with combinations", points=0,
                starter=SCHEDULE_STARTER,
                examples=['match_schedule(["A", "B", "C"]) == [("A", "B"), ("A", "C"), ("B", "C")]'],
                check=check_schedule, solution=SCHEDULE_SOLUTION, wrong=SCHEDULE_WRONG,
            ),
            Exercise(
                key="distance", title="distance between two points", points=0,
                starter=DISTANCE_STARTER, examples=["distance((0, 0), (3, 4)) == 5.0"],
                check=check_distance, solution=DISTANCE_SOLUTION, wrong=DISTANCE_WRONG,
            ),
            Exercise(
                key="weekday-name", title="weekday_name of an ISO date", points=0,
                starter=WEEKDAY_STARTER, examples=['weekday_name("2026-11-06") == "Friday"'],
                check=check_weekday, solution=WEEKDAY_SOLUTION, wrong=WEEKDAY_WRONG,
            ),
            Exercise(
                key="json-dumps", kind="text", points=0,
                title="What does json.dumps print?",
                check=check_json_predict, solution='{"open": true, "note": null, "sizes": [1, 2]}',
                wrong=["{'open': True, 'note': None, 'sizes': (1, 2)}",
                       '{"open": True, "note": None, "sizes": [1, 2]}'],
            ),
            # --- scored check ----------------------------------------------------
            Exercise(
                key="days-between", title="days_between two ISO dates", points=1,
                starter=DAYS_BETWEEN_STARTER, examples=['days_between("2026-03-01", "2026-03-15") == 14'],
                check=check_days_between, solution=DAYS_BETWEEN_SOLUTION, wrong=DAYS_BETWEEN_WRONG,
            ),
            Exercise(
                key="sort-iso-dates", title="sort_dates: from DD/MM/YYYY to sorted ISO dates", points=1,
                starter=SORT_DATES_STARTER,
                examples=['sort_dates(["25/12/2026", "14/07/2025"]) == ["2025-07-14", "2026-12-25"]'],
                check=check_sort_dates, solution=SORT_DATES_SOLUTION, wrong=SORT_DATES_WRONG,
            ),
            Exercise(
                key="pairs-summing-to", title="pairs_summing_to with itertools", points=1,
                starter=PAIRS_STARTER, examples=["pairs_summing_to([1, 2, 3, 4, 5], 6) == [(1, 5), (2, 4)]"],
                check=check_pairs, solution=PAIRS_SOLUTION, wrong=PAIRS_WRONG,
            ),
            Exercise(
                key="most-common-words", title="most_common_words with Counter", points=1,
                starter=WORDS_STARTER, examples=['most_common_words("Rain, rain, go away!", 1) == [("rain", 2)]'],
                check=check_words, solution=WORDS_SOLUTION, wrong=WORDS_WRONG,
            ),
            Exercise(
                key="to-json", title="to_json: a ranking as JSON text", points=1,
                starter=TO_JSON_STARTER,
                examples=['to_json({"ana": 14, "bob": 17}) == \'[{"name": "bob", "score": 17}, {"name": "ana", "score": 14}]\''],
                check=check_to_json, solution=TO_JSON_SOLUTION, wrong=TO_JSON_WRONG,
            ),
            Exercise(
                key="from-json", title="from_json: back from JSON text", points=1,
                starter=FROM_JSON_STARTER,
                examples=['from_json(\'[{"name": "bob", "score": 17}]\') == {"bob": 17}'],
                check=check_from_json, solution=FROM_JSON_SOLUTION, wrong=FROM_JSON_WRONG,
            ),
            Exercise(
                key="predict-date", kind="text", points=1,
                title="What does this print? Adding days to a date",
                check=check_predict_date, solution="2026-03-01", wrong=["2026-02-29", "2026-02-29 00:00:00"],
            ),
        ]
