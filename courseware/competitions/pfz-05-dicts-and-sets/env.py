"""Python from Zero — Module 5 (Dictionaries and Sets): the module's exercise set (exercisekit contract).

Practice exercises (points=0) are embedded in the four content lessons right after
the concept they practise; the scored check (`word-frequencies`, `group-by-initial`,
`invert-dict`, `common-friends`, `merge-inventories`, `nested-get`,
docs/plan_python_course.md row 5) is embedded in `pfz-05-dicts-and-sets/check.md`.
The list below is in lesson order.

The checks run in the grader; the student's code runs in the runner. A dict with
str keys comes back as a dict and a set as a set, so the checks compare them with
`==` directly (dict equality ignores key order). Exercises whose natural result is
a set of names ask for a sorted list instead where the order matters to the
statement. Every check tries at least three inputs, one of them an edge case and
one not shown in `examples`.
"""
from __future__ import annotations

from exercisekit import Exercise


# --------------------------------------------------------------------------- #
# Lesson "Dictionary Basics" — practice: a price lookup with a default
# --------------------------------------------------------------------------- #

PRICE_OF_STARTER = """\
def price_of(prices, item, default=0.0):
    # prices: a dict item -> price. Return the price of item,
    # or default when item is not in the dict.
    ...
"""

PRICE_OF_SOLUTION = """\
def price_of(prices, item, default=0.0):
    return prices.get(item, default)
"""

PRICE_OF_WRONG = [
    # KeyError on an unknown item
    "def price_of(prices, item, default=0.0):\n    return prices[item]\n",
    # the default parameter is ignored
    "def price_of(prices, item, default=0.0):\n    return prices.get(item, 0.0)\n",
]

PRICES = {"bread": 1.2, "milk": 0.95, "eggs": 2.4}


def check_price_of(student):
    price_of = student.function("price_of")
    got = price_of(PRICES, "milk")
    assert got == 0.95, f"price_of({PRICES!r}, 'milk'): expected 0.95, got {got!r}"
    got = price_of(PRICES, "eggs", -1)
    assert got == 2.4, f"price_of({PRICES!r}, 'eggs', -1): expected 2.4, got {got!r}"
    got = price_of(PRICES, "jam")
    assert got == 0.0, f"price_of({PRICES!r}, 'jam'): 'jam' is not in the dict, expected 0.0, got {got!r}"
    got = price_of(PRICES, "tea", None)
    assert got is None, f"price_of({PRICES!r}, 'tea', None): expected the default None, got {got!r}"
    got = price_of({}, "milk", 9.99)
    assert got == 9.99, f"price_of({{}}, 'milk', 9.99): expected the default 9.99, got {got!r}"


# --------------------------------------------------------------------------- #
# Lesson "Dictionary Basics" — practice: predict a dict update (text)
# --------------------------------------------------------------------------- #

def check_predict_dict(answer: str):
    assert answer.split() == ["3", "3"], (
        "stock['kiwis'] = 5 adds a third key; stock['apples'] = stock['apples'] - 1 "
        "replaces the value of an existing key: print shows 3 3"
    )


# --------------------------------------------------------------------------- #
# Lesson "Counting and Grouping" — practice: tally the items of a list
# --------------------------------------------------------------------------- #

TALLY_STARTER = """\
def tally(items):
    # Return a dict: item -> number of times it appears in items.
    counts = {}
    ...
    return counts
"""

TALLY_SOLUTION = """\
def tally(items):
    counts = {}
    for item in items:
        counts[item] = counts.get(item, 0) + 1
    return counts
"""

TALLY_WRONG = [
    # every count stays at 1
    "def tally(items):\n    counts = {}\n    for item in items:\n        counts[item] = 1\n"
    "    return counts\n",
    # starts each count at 1 instead of 0
    "def tally(items):\n    counts = {}\n    for item in items:\n"
    "        counts[item] = counts.get(item, 1) + 1\n    return counts\n",
]


def check_tally(student):
    tally = student.function("tally")
    for items, expected in [
        (["yes", "no", "yes", "yes"], {"yes": 3, "no": 1}),
        (["red", "blue", "red", "green", "blue", "red"], {"red": 3, "blue": 2, "green": 1}),
        (["solo"], {"solo": 1}),
        ([], {}),
    ]:
        got = tally(items)
        assert got == expected, f"tally({items!r}): expected {expected!r}, got {got!r}"


# --------------------------------------------------------------------------- #
# Lesson "Nested Data" — practice: one student's average in a list of records
# --------------------------------------------------------------------------- #

AVERAGE_GRADE_STARTER = """\
def average_grade(students, name):
    # students: a list of dicts {"name": ..., "grades": [...]}.
    # Return the average grade of the student called name, rounded
    # to 1 decimal, or None if no student has that name.
    ...
"""

AVERAGE_GRADE_SOLUTION = """\
def average_grade(students, name):
    for student in students:
        if student["name"] == name:
            grades = student["grades"]
            return round(sum(grades) / len(grades), 1)
    return None
"""

AVERAGE_GRADE_WRONG = [
    # returns None as soon as the first student does not match
    "def average_grade(students, name):\n    for s in students:\n        if s['name'] == name:\n"
    "            return round(sum(s['grades']) / len(s['grades']), 1)\n        else:\n"
    "            return None\n",
    # no rounding
    "def average_grade(students, name):\n    for s in students:\n        if s['name'] == name:\n"
    "            return sum(s['grades']) / len(s['grades'])\n    return None\n",
]

CLASS = [
    {"name": "Ana", "grades": [12, 15, 14]},
    {"name": "Ben", "grades": [9, 11]},
    {"name": "Cy", "grades": [17, 18, 16, 15]},
]


def check_average_grade(student):
    average_grade = student.function("average_grade")
    for name, expected in [("Ana", 13.7), ("Ben", 10.0), ("Cy", 16.5), ("Dan", None)]:
        got = average_grade(CLASS, name)
        assert got == expected, \
            f"average_grade(CLASS, {name!r}) with CLASS = {CLASS!r}: expected {expected!r}, got {got!r}"
    got = average_grade([], "Ana")
    assert got is None, f"average_grade([], 'Ana'): no students, expected None, got {got!r}"


# --------------------------------------------------------------------------- #
# Lesson "Sets" — practice: what is still missing (set difference)
# --------------------------------------------------------------------------- #

MISSING_STARTER = """\
def missing_items(needed, packed):
    # needed, packed: lists of item names.
    # Return a SET of the needed items that are not packed.
    ...
"""

MISSING_SOLUTION = """\
def missing_items(needed, packed):
    return set(needed) - set(packed)
"""

MISSING_WRONG = [
    # the difference the wrong way round
    "def missing_items(needed, packed):\n    return set(packed) - set(needed)\n",
    # a list, with duplicates kept
    "def missing_items(needed, packed):\n    return [x for x in needed if x not in packed]\n",
]


def check_missing_items(student):
    missing_items = student.function("missing_items")
    for needed, packed, expected in [
        (["passport", "charger", "socks"], ["socks", "book"], {"passport", "charger"}),
        (["tent", "tent", "stove"], ["stove"], {"tent"}),
        (["map"], ["map", "torch"], set()),
        ([], ["torch"], set()),
    ]:
        got = missing_items(needed, packed)
        assert isinstance(got, (set, frozenset)), \
            f"missing_items({needed!r}, {packed!r}): expected a set, got {type(got).__name__} {got!r}"
        assert got == expected, \
            f"missing_items({needed!r}, {packed!r}): expected {expected!r}, got {got!r}"


# --------------------------------------------------------------------------- #
# Check 1 — word-frequencies
# --------------------------------------------------------------------------- #

WORD_FREQ_STARTER = """\
def word_frequencies(text):
    # Return a dict: word -> count. Words are separated by whitespace,
    # compared in lowercase, with the punctuation .,!?;: removed from
    # their ends.
    ...
"""

WORD_FREQ_SOLUTION = """\
def word_frequencies(text):
    counts = {}
    for raw in text.split():
        word = raw.strip(".,!?;:").lower()
        if word:
            counts[word] = counts.get(word, 0) + 1
    return counts
"""

WORD_FREQ_WRONG = [
    # no lowercase: "The" and "the" counted apart
    "def word_frequencies(text):\n    counts = {}\n    for raw in text.split():\n"
    "        w = raw.strip('.,!?;:')\n        if w:\n            counts[w] = counts.get(w, 0) + 1\n"
    "    return counts\n",
    # punctuation kept: "cat." and "cat" counted apart
    "def word_frequencies(text):\n    counts = {}\n    for raw in text.split():\n"
    "        w = raw.lower()\n        counts[w] = counts.get(w, 0) + 1\n    return counts\n",
    # split(' ') makes empty words out of double spaces
    "def word_frequencies(text):\n    counts = {}\n    for raw in text.split(' '):\n"
    "        w = raw.strip('.,!?;:').lower()\n        counts[w] = counts.get(w, 0) + 1\n"
    "    return counts\n",
]


def check_word_frequencies(student):
    word_frequencies = student.function("word_frequencies")
    for text, expected in [
        ("the cat and the hat", {"the": 2, "cat": 1, "and": 1, "hat": 1}),
        ("The cat sat. The CAT ran!", {"the": 2, "cat": 2, "sat": 1, "ran": 1}),
        ("Wait...  what?!  Wait,\nwait", {"wait": 3, "what": 1}),
        ("Yes, yes; YES: yes", {"yes": 4}),
        ("", {}),
    ]:
        got = word_frequencies(text)
        assert got == expected, f"word_frequencies({text!r}): expected {expected!r}, got {got!r}"


# --------------------------------------------------------------------------- #
# Check 2 — group-by-initial
# --------------------------------------------------------------------------- #

GROUP_STARTER = """\
def group_by_initial(words):
    # Return a dict: lowercase first letter -> list of the words that
    # start with it, in their original order.
    groups = {}
    ...
    return groups
"""

GROUP_SOLUTION = """\
def group_by_initial(words):
    groups = {}
    for word in words:
        initial = word[0].lower()
        if initial not in groups:
            groups[initial] = []
        groups[initial].append(word)
    return groups
"""

GROUP_WRONG = [
    # each new word replaces the group
    "def group_by_initial(words):\n    groups = {}\n    for w in words:\n"
    "        groups[w[0].lower()] = [w]\n    return groups\n",
    # case-sensitive initials: 'A' and 'a' make two groups
    "def group_by_initial(words):\n    groups = {}\n    for w in words:\n"
    "        groups.setdefault(w[0], []).append(w)\n    return groups\n",
]


def check_group_by_initial(student):
    group_by_initial = student.function("group_by_initial")
    for words, expected in [
        (["apple", "banana", "avocado"], {"a": ["apple", "avocado"], "b": ["banana"]}),
        (["Kiwi", "fig", "kale", "Fennel", "date"],
         {"k": ["Kiwi", "kale"], "f": ["fig", "Fennel"], "d": ["date"]}),
        (["solo"], {"s": ["solo"]}),
        ([], {}),
    ]:
        got = group_by_initial(words)
        assert got == expected, f"group_by_initial({words!r}): expected {expected!r}, got {got!r}"


# --------------------------------------------------------------------------- #
# Check 3 — invert-dict
# --------------------------------------------------------------------------- #

INVERT_STARTER = """\
def invert_dict(d):
    # {key: value} -> {value: [keys that had this value]}, keys in the
    # order they appear in d.
    ...
"""

INVERT_SOLUTION = """\
def invert_dict(d):
    inverted = {}
    for key, value in d.items():
        if value not in inverted:
            inverted[value] = []
        inverted[value].append(key)
    return inverted
"""

INVERT_WRONG = [
    # one key per value: repeated values lose keys
    "def invert_dict(d):\n    return {v: k for k, v in d.items()}\n",
    # a list, but overwritten each time
    "def invert_dict(d):\n    return {v: [k] for k, v in d.items()}\n",
]


def check_invert_dict(student):
    invert_dict = student.function("invert_dict")
    for d, expected in [
        ({"ana": "math", "ben": "art", "cy": "math"}, {"math": ["ana", "cy"], "art": ["ben"]}),
        ({"mon": "rain", "tue": "sun", "wed": "rain", "thu": "rain"},
         {"rain": ["mon", "wed", "thu"], "sun": ["tue"]}),
        ({"x": "1"}, {"1": ["x"]}),
        ({}, {}),
    ]:
        got = invert_dict(d)
        assert got == expected, f"invert_dict({d!r}): expected {expected!r}, got {got!r}"


# --------------------------------------------------------------------------- #
# Check 4 — common-friends
# --------------------------------------------------------------------------- #

COMMON_STARTER = """\
def common_friends(friends, a, b):
    # friends: a dict name -> list of that person's friends.
    # Return the sorted list of the people who are friends of both a and b.
    # A name that is not in the dict has no friends.
    ...
"""

COMMON_SOLUTION = """\
def common_friends(friends, a, b):
    of_a = set(friends.get(a, []))
    of_b = set(friends.get(b, []))
    return sorted(of_a & of_b)
"""

COMMON_WRONG = [
    # the union: friends of either
    "def common_friends(friends, a, b):\n"
    "    return sorted(set(friends.get(a, [])) | set(friends.get(b, [])))\n",
    # KeyError for a name with no entry
    "def common_friends(friends, a, b):\n"
    "    return sorted(set(friends[a]) & set(friends[b]))\n",
]

NETWORK = {
    "ana": ["ben", "cy", "dan", "eva"],
    "ben": ["ana", "dan", "eva"],
    "cy": ["ana", "eva"],
    "dan": ["ana", "ben"],
    "eva": ["ana", "ben", "cy"],
}


def check_common_friends(student):
    common_friends = student.function("common_friends")
    for a, b, expected in [
        ("ana", "ben", ["dan", "eva"]),
        ("cy", "ben", ["ana", "eva"]),
        ("dan", "eva", ["ana", "ben"]),
        ("ana", "zoe", []),
    ]:
        got = common_friends(NETWORK, a, b)
        assert got == expected, \
            f"common_friends(NETWORK, {a!r}, {b!r}) with NETWORK = {NETWORK!r}: expected {expected!r}, got {got!r}"
    got = common_friends({}, "ana", "ben")
    assert got == [], f"common_friends({{}}, 'ana', 'ben'): expected [], got {got!r}"


# --------------------------------------------------------------------------- #
# Check 5 — merge-inventories
# --------------------------------------------------------------------------- #

MERGE_STARTER = """\
def merge_inventories(a, b):
    # a, b: dicts item -> quantity. Return a NEW dict with every item of
    # a and b; an item in both gets the sum of its two quantities.
    ...
"""

MERGE_SOLUTION = """\
def merge_inventories(a, b):
    merged = dict(a)
    for item, qty in b.items():
        merged[item] = merged.get(item, 0) + qty
    return merged
"""

MERGE_WRONG = [
    # b overwrites a instead of adding
    "def merge_inventories(a, b):\n    return {**a, **b}\n",
    # the items only in b are lost
    "def merge_inventories(a, b):\n    merged = dict(a)\n    for item in a:\n"
    "        merged[item] = a[item] + b.get(item, 0)\n    return merged\n",
]


def check_merge_inventories(student):
    merge_inventories = student.function("merge_inventories")
    for a, b, expected in [
        ({"apples": 3, "pears": 2}, {"apples": 5, "kiwis": 4}, {"apples": 8, "pears": 2, "kiwis": 4}),
        ({"rice": 1}, {"tea": 2, "jam": 3}, {"rice": 1, "tea": 2, "jam": 3}),
        ({"eggs": 6, "milk": 1}, {"eggs": 6, "milk": 1}, {"eggs": 12, "milk": 2}),
        ({}, {"salt": 1}, {"salt": 1}),
        ({}, {}, {}),
    ]:
        got = merge_inventories(a, b)
        assert got == expected, f"merge_inventories({a!r}, {b!r}): expected {expected!r}, got {got!r}"


# --------------------------------------------------------------------------- #
# Check 6 — nested-get
# --------------------------------------------------------------------------- #

NESTED_GET_STARTER = """\
def nested_get(data, path, default=None):
    # data: nested dicts. path: a list of keys to follow, one per level.
    # Return the value reached, or default as soon as a key is missing.
    ...
"""

NESTED_GET_SOLUTION = """\
def nested_get(data, path, default=None):
    current = data
    for key in path:
        if key not in current:
            return default
        current = current[key]
    return current
"""

NESTED_GET_WRONG = [
    # KeyError on a missing key
    "def nested_get(data, path, default=None):\n    current = data\n    for key in path:\n"
    "        current = current[key]\n    return current\n",
    # a stored 0, '' or False is mistaken for a missing key
    "def nested_get(data, path, default=None):\n    current = data\n    for key in path:\n"
    "        if not current.get(key):\n            return default\n        current = current[key]\n"
    "    return current\n",
    # the default parameter is ignored
    "def nested_get(data, path, default=None):\n    current = data\n    for key in path:\n"
    "        if key not in current:\n            return None\n        current = current[key]\n"
    "    return current\n",
]

CONFIG = {
    "shop": {"name": "Corner Store", "address": {"city": "Lyon", "zip": "69001"}},
    "stock": {"apples": 0, "pears": 12},
}


def check_nested_get(student):
    nested_get = student.function("nested_get")
    for path, default, expected in [
        (["shop", "address", "city"], None, "Lyon"),
        (["stock", "pears"], None, 12),
        (["stock", "apples"], -1, 0),
        (["shop", "phone"], "unknown", "unknown"),
        (["owner", "name"], None, None),
        (["shop", "address", "country"], "FR", "FR"),
    ]:
        got = nested_get(CONFIG, path, default)
        assert got == expected, (
            f"nested_get(CONFIG, {path!r}, {default!r}) with CONFIG = {CONFIG!r}: "
            f"expected {expected!r}, got {got!r}"
        )
    got = nested_get(CONFIG, [])
    assert got == CONFIG, f"nested_get(CONFIG, []): an empty path returns data itself, got {got!r}"


class Env:
    def __init__(self):
        pass

    def exercises(self):
        return [
            # --- practice, in lesson order ---------------------------------
            Exercise(
                key="predict-dict", kind="text", points=0,
                title="What does print(len(stock), stock['apples']) print?",
                check=check_predict_dict, solution="3 3", wrong=["2 3", "3 4", "2 4"],
            ),
            Exercise(
                key="price-of", title="A price lookup with a default", points=0,
                starter=PRICE_OF_STARTER,
                examples=['price_of({"bread": 1.2, "milk": 0.95}, "milk") == 0.95',
                          'price_of({"bread": 1.2}, "jam") == 0.0'],
                check=check_price_of, solution=PRICE_OF_SOLUTION, wrong=PRICE_OF_WRONG,
            ),
            Exercise(
                key="tally", title="Tally the items of a list", points=0,
                starter=TALLY_STARTER,
                examples=['tally(["yes", "no", "yes", "yes"]) == {"yes": 3, "no": 1}'],
                check=check_tally, solution=TALLY_SOLUTION, wrong=TALLY_WRONG,
            ),
            Exercise(
                key="average-grade", title="One student's average", points=0,
                starter=AVERAGE_GRADE_STARTER,
                examples=['average_grade([{"name": "Ana", "grades": [12, 15, 14]}], "Ana") == 13.7'],
                check=check_average_grade, solution=AVERAGE_GRADE_SOLUTION,
                wrong=AVERAGE_GRADE_WRONG,
            ),
            Exercise(
                key="missing-items", title="What is still missing?", points=0,
                starter=MISSING_STARTER,
                examples=['missing_items(["passport", "socks"], ["socks"]) == {"passport"}'],
                check=check_missing_items, solution=MISSING_SOLUTION, wrong=MISSING_WRONG,
            ),
            # --- scored check ----------------------------------------------
            Exercise(
                key="word-frequencies", title="Word frequencies", points=1,
                starter=WORD_FREQ_STARTER,
                examples=['word_frequencies("the cat and the hat")["the"] == 2'],
                check=check_word_frequencies, solution=WORD_FREQ_SOLUTION, wrong=WORD_FREQ_WRONG,
            ),
            Exercise(
                key="group-by-initial", title="Group words by initial", points=1,
                starter=GROUP_STARTER,
                examples=['group_by_initial(["apple", "banana", "avocado"])'
                          ' == {"a": ["apple", "avocado"], "b": ["banana"]}'],
                check=check_group_by_initial, solution=GROUP_SOLUTION, wrong=GROUP_WRONG,
            ),
            Exercise(
                key="invert-dict", title="Invert a dictionary", points=1,
                starter=INVERT_STARTER,
                examples=['invert_dict({"ana": "math", "ben": "art", "cy": "math"})'
                          ' == {"math": ["ana", "cy"], "art": ["ben"]}'],
                check=check_invert_dict, solution=INVERT_SOLUTION, wrong=INVERT_WRONG,
            ),
            Exercise(
                key="common-friends", title="Common friends", points=1,
                starter=COMMON_STARTER,
                examples=['common_friends({"ana": ["cy", "dan"], "ben": ["dan"]}, "ana", "ben") == ["dan"]'],
                check=check_common_friends, solution=COMMON_SOLUTION, wrong=COMMON_WRONG,
            ),
            Exercise(
                key="merge-inventories", title="Merge two inventories", points=1,
                starter=MERGE_STARTER,
                examples=['merge_inventories({"apples": 3, "pears": 2}, {"apples": 5, "kiwis": 4})'
                          ' == {"apples": 8, "pears": 2, "kiwis": 4}'],
                check=check_merge_inventories, solution=MERGE_SOLUTION, wrong=MERGE_WRONG,
            ),
            Exercise(
                key="nested-get", title="A safe lookup in nested data", points=2,
                starter=NESTED_GET_STARTER,
                examples=['nested_get({"a": {"b": 1}}, ["a", "b"]) == 1',
                          'nested_get({"a": {"b": 1}}, ["a", "x"], 0) == 0'],
                check=check_nested_get, solution=NESTED_GET_SOLUTION, wrong=NESTED_GET_WRONG,
            ),
        ]
