"""Python from Zero — Module 6 (Text and Files): the module's exercise set (exercisekit contract).

Practice exercises (points=0) are embedded in the four content lessons right after
the concept they practise; the scored check (`parse-log-line`, `normalize-phone`,
`read-scores`, `max-temp-per-city`, `write-summary`, docs/plan_python_course.md
row 6, plus the choice `file-mode`) is embedded in `pfz-06-text-and-files/check.md`.
The list below is in lesson order.

How the file exercises get their files. The env ships no data folder, and the
grader cannot write into the student's private working directory (each attempt
runs in its own `/tmp/attempt-<ref>`, wiped afterwards). So:

- Exercises that READ a file (`count-lines`, `column-values`, `read-scores`,
  `max-temp-per-city`) give the student, in the starter, a helper marked
  "given, do not change":

      def save_text(path, text):
          with open(path, "w") as f:
              f.write(text)

  The check first calls the student's `save_text(path, text)` with content of its
  own (several files, different names and contents, built in this module), checks
  with `student.read_file(path)` that the file really holds that text, then calls
  the student's reading function on `path` and compares the result. Because the
  contents vary and are only known to the check, the reading function cannot be
  hard-coded; reading the files in an interleaved order catches a function that
  ignores its `path` argument.
- Exercises that WRITE a file (`save-lines`, `write-summary`) take the path as an
  argument; the check calls them, then reads what they wrote with
  `student.read_file(path)`. `write-summary` is called twice on the same path to
  catch the append mode ("a") where "w" is needed.

Every check tries at least three inputs, one of them an edge case and one not
shown in `examples`. The test data is ASCII only, so the runner's default file
encoding does not matter.
"""
from __future__ import annotations

from exercisekit import Exercise


SAVE_TEXT_HELPER = """\
# Given, do not change: the check uses it to create the test files.
def save_text(path, text):
    with open(path, "w") as f:
        f.write(text)
"""


def _with_helper(code: str) -> str:
    """A starter / solution / wrong that also defines the given `save_text`."""
    return SAVE_TEXT_HELPER + "\n\n" + code


def _write_input(student, path: str, text: str) -> None:
    """Create `path` with `text` in the student's working directory, through the
    student's given `save_text`, and make sure the helper did its job."""
    save_text = student.function("save_text")
    save_text(path, text)
    written = student.read_file(path)
    assert written == text, (
        "save_text is given and must stay as it is: the check uses it to create "
        f"the file {path!r}, and the file does not hold the text it wrote"
    )


# --------------------------------------------------------------------------- #
# Lesson "String Methods" — practice: clean up a typed name
# --------------------------------------------------------------------------- #

CLEAN_NAME_STARTER = """\
def clean_name(raw):
    # "  aNA   maria " -> "Ana Maria"
    ...
"""

CLEAN_NAME_SOLUTION = """\
def clean_name(raw):
    return " ".join(raw.split()).title()
"""

CLEAN_NAME_WRONG = [
    # the inner extra spaces stay
    "def clean_name(raw):\n    return raw.strip().title()\n",
    # capitalize() only touches the first word
    "def clean_name(raw):\n    return ' '.join(raw.split()).capitalize()\n",
]


def check_clean_name(student):
    clean_name = student.function("clean_name")
    for raw, expected in [
        ("  aNA   maria ", "Ana Maria"),
        ("BEN", "Ben"),
        ("jean  paul\tsmith\n", "Jean Paul Smith"),
        ("   ", ""),
    ]:
        got = clean_name(raw)
        assert got == expected, f"clean_name({raw!r}): expected {expected!r}, got {got!r}"


# --------------------------------------------------------------------------- #
# Lesson "String Methods" — practice: predict a split (text)
# --------------------------------------------------------------------------- #

def check_predict_split(answer: str):
    flat = answer.replace(" ", "").replace('"', "'").strip()
    assert flat == "['a','b','','c']", (
        "split(',') cuts at every comma: between the two commas there is an empty "
        "string, so the list is ['a', 'b', '', 'c']"
    )


# --------------------------------------------------------------------------- #
# Lesson "Parsing Text" — practice: a time of day in minutes
# --------------------------------------------------------------------------- #

PARSE_TIME_STARTER = """\
def parse_time(text):
    # "14:05" -> 845, the number of minutes since midnight
    ...
"""

PARSE_TIME_SOLUTION = """\
def parse_time(text):
    hours, minutes = text.strip().split(":")
    return int(hours) * 60 + int(minutes)
"""

PARSE_TIME_WRONG = [
    # hours times 100, as on a clock face
    "def parse_time(text):\n    h, m = text.strip().split(':')\n    return int(h) * 100 + int(m)\n",
    # the minutes are forgotten
    "def parse_time(text):\n    h, m = text.strip().split(':')\n    return int(h) * 60\n",
]


def check_parse_time(student):
    parse_time = student.function("parse_time")
    for text, expected in [("14:05", 845), ("00:00", 0), ("23:59", 1439), (" 7:30 ", 450)]:
        got = parse_time(text)
        assert got == expected, f"parse_time({text!r}): expected {expected}, got {got!r}"


# --------------------------------------------------------------------------- #
# Lesson "Parsing Text" — practice: key=value pairs
# --------------------------------------------------------------------------- #

KEY_VALUES_STARTER = """\
def key_values(text):
    # "name=Ana; age=31" -> {"name": "Ana", "age": "31"}
    result = {}
    ...
    return result
"""

KEY_VALUES_SOLUTION = """\
def key_values(text):
    result = {}
    for part in text.split(";"):
        part = part.strip()
        if part:
            key, value = part.split("=")
            result[key.strip()] = value.strip()
    return result
"""

KEY_VALUES_WRONG = [
    # spaces kept around keys and values
    "def key_values(text):\n    result = {}\n    for part in text.split(';'):\n"
    "        if part:\n            k, v = part.split('=')\n            result[k] = v\n"
    "    return result\n",
    # splits on '; ' exactly: fails without the space
    "def key_values(text):\n    result = {}\n    if not text:\n        return result\n"
    "    for part in text.split('; '):\n        k, v = part.split('=')\n"
    "        result[k.strip()] = v.strip()\n    return result\n",
]


def check_key_values(student):
    key_values = student.function("key_values")
    for text, expected in [
        ("name=Ana; age=31", {"name": "Ana", "age": "31"}),
        ("city = Lyon ;zip=69001;", {"city": "Lyon", "zip": "69001"}),
        ("unit=kg", {"unit": "kg"}),
        ("", {}),
    ]:
        got = key_values(text)
        assert got == expected, f"key_values({text!r}): expected {expected!r}, got {got!r}"


# --------------------------------------------------------------------------- #
# Lesson "Reading and Writing Files" — practice: write lines to a file
# --------------------------------------------------------------------------- #

SAVE_LINES_STARTER = """\
def save_lines(lines, path):
    # Write each string of lines to the file path, one per line.
    ...
"""

SAVE_LINES_SOLUTION = """\
def save_lines(lines, path):
    with open(path, "w") as f:
        for line in lines:
            f.write(line + "\\n")
"""

SAVE_LINES_WRONG = [
    # no line break: everything on one line
    "def save_lines(lines, path):\n    with open(path, 'w') as f:\n        for line in lines:\n"
    "            f.write(line)\n",
    # writes to a fixed name instead of path
    "def save_lines(lines, path):\n    with open('lines.txt', 'w') as f:\n        for line in lines:\n"
    "            f.write(line + '\\n')\n",
]


def check_save_lines(student):
    save_lines = student.function("save_lines")
    for lines, path in [
        (["bread", "milk", "eggs"], "shopping.txt"),
        (["Mon 12", "Tue 15"], "temps.txt"),
        ([], "empty.txt"),
    ]:
        save_lines(lines, path)
        expected = "".join(line + "\n" for line in lines)
        got = student.read_file(path)
        assert got == expected, (
            f"save_lines({lines!r}, {path!r}): the file should hold {expected!r}, "
            f"it holds {got!r}"
        )


# --------------------------------------------------------------------------- #
# Lesson "Reading and Writing Files" — practice: count the non-blank lines
# --------------------------------------------------------------------------- #

COUNT_LINES_STARTER = _with_helper("""\
def count_lines(path):
    # The number of lines of the file that are not blank.
    ...
""")

COUNT_LINES_SOLUTION = _with_helper("""\
def count_lines(path):
    count = 0
    with open(path) as f:
        for line in f:
            if line.strip():
                count += 1
    return count
""")

COUNT_LINES_WRONG = [
    # blank lines counted too
    _with_helper("def count_lines(path):\n    with open(path) as f:\n"
                 "        return len(f.readlines())\n"),
    # counts the line breaks: misses a last line without one
    _with_helper("def count_lines(path):\n    with open(path) as f:\n"
                 "        return f.read().count('\\n')\n"),
]


def check_count_lines(student):
    cases = [
        ("notes.txt", "first\nsecond\nthird\n", 3),
        ("gaps.txt", "a\n\n   \nb\n\n", 2),
        ("no_end.txt", "one\ntwo", 2),
        ("blank.txt", "", 0),
    ]
    for path, text, _ in cases:
        _write_input(student, path, text)
    count_lines = student.function("count_lines")
    for path, text, expected in reversed(cases):
        got = count_lines(path)
        assert got == expected, \
            f"count_lines on a file holding {text!r}: expected {expected}, got {got!r}"


# --------------------------------------------------------------------------- #
# Lesson "CSV Files" — practice: one column of a CSV file
# --------------------------------------------------------------------------- #

COLUMN_STARTER = _with_helper("""\
import csv


def column_values(path, column):
    # The values of the column named column, in row order (as strings).
    ...
""")

COLUMN_SOLUTION = _with_helper("""\
import csv


def column_values(path, column):
    with open(path, newline="") as f:
        return [row[column] for row in csv.DictReader(f)]
""")

COLUMN_WRONG = [
    # splitting on commas breaks a quoted field that contains one
    _with_helper("def column_values(path, column):\n    with open(path) as f:\n"
                 "        lines = f.read().splitlines()\n    i = lines[0].split(',').index(column)\n"
                 "    return [line.split(',')[i] for line in lines[1:]]\n"),
    # the header row is kept
    _with_helper("import csv\n\n\ndef column_values(path, column):\n    with open(path, newline='') as f:\n"
                 "        rows = list(csv.reader(f))\n    i = rows[0].index(column)\n"
                 "    return [row[i] for row in rows]\n"),
]


def check_column_values(student):
    contacts = 'name,city\n"Smith, Ana",Lyon\nBen Lee,Paris\n'
    stock = "item,qty,price\nrice,12,1.10\ntea,3,4.50\njam,7,2.20\n"
    _write_input(student, "contacts.csv", contacts)
    _write_input(student, "stock.csv", stock)
    _write_input(student, "header_only.csv", "item,qty\n")
    column_values = student.function("column_values")
    for path, text, column, expected in [
        ("stock.csv", stock, "qty", ["12", "3", "7"]),
        ("contacts.csv", contacts, "name", ["Smith, Ana", "Ben Lee"]),
        ("stock.csv", stock, "item", ["rice", "tea", "jam"]),
        ("contacts.csv", contacts, "city", ["Lyon", "Paris"]),
        ("header_only.csv", "item,qty\n", "qty", []),
    ]:
        got = column_values(path, column)
        assert got == expected, \
            f"column_values on a file holding {text!r}, column {column!r}: expected {expected!r}, got {got!r}"


# --------------------------------------------------------------------------- #
# Check 1 — parse-log-line
# --------------------------------------------------------------------------- #

PARSE_LOG_STARTER = """\
def parse_log_line(line):
    # "2026-11-06 14:05:22 ERROR disk full" ->
    # {"date": "2026-11-06", "time": "14:05:22",
    #  "level": "ERROR", "message": "disk full"}
    ...
"""

PARSE_LOG_SOLUTION = """\
def parse_log_line(line):
    date, time, level, message = line.strip().split(maxsplit=3)
    return {"date": date, "time": time, "level": level.upper(), "message": message}
"""

PARSE_LOG_WRONG = [
    # the message keeps only its first word
    "def parse_log_line(line):\n    parts = line.split()\n"
    "    return {'date': parts[0], 'time': parts[1], 'level': parts[2].upper(), 'message': parts[3]}\n",
    # the line break stays at the end of the message
    "def parse_log_line(line):\n    d, t, lv, msg = line.split(' ', 3)\n"
    "    return {'date': d, 'time': t, 'level': lv.upper(), 'message': msg}\n",
    # the level is not put in uppercase
    "def parse_log_line(line):\n    d, t, lv, msg = line.strip().split(maxsplit=3)\n"
    "    return {'date': d, 'time': t, 'level': lv, 'message': msg}\n",
]


def check_parse_log_line(student):
    parse_log_line = student.function("parse_log_line")
    for line, expected in [
        ("2026-11-06 14:05:22 ERROR disk full",
         {"date": "2026-11-06", "time": "14:05:22", "level": "ERROR", "message": "disk full"}),
        ("2026-11-07 08:00:01 INFO backup done in 42 s\n",
         {"date": "2026-11-07", "time": "08:00:01", "level": "INFO",
          "message": "backup done in 42 s"}),
        ("2027-01-01 00:00:00 warning low battery: 5%",
         {"date": "2027-01-01", "time": "00:00:00", "level": "WARNING",
          "message": "low battery: 5%"}),
        ("  2026-12-31 23:59:59 DEBUG tick  ",
         {"date": "2026-12-31", "time": "23:59:59", "level": "DEBUG", "message": "tick"}),
    ]:
        got = parse_log_line(line)
        assert got == expected, f"parse_log_line({line!r}): expected {expected!r}, got {got!r}"


# --------------------------------------------------------------------------- #
# Check 2 — normalize-phone
# --------------------------------------------------------------------------- #

PHONE_STARTER = """\
def normalize_phone(raw):
    # Keep the digits. Exactly 10 digits -> "555-123-4567";
    # any other count -> raise ValueError.
    ...
"""

PHONE_SOLUTION = """\
def normalize_phone(raw):
    digits = ""
    for ch in raw:
        if ch.isdigit():
            digits += ch
    if len(digits) != 10:
        raise ValueError(f"expected 10 digits, got {len(digits)} in {raw!r}")
    return f"{digits[:3]}-{digits[3:6]}-{digits[6:]}"
"""

PHONE_WRONG = [
    # removes only spaces and dashes: parentheses and dots stay
    "def normalize_phone(raw):\n    d = raw.replace(' ', '').replace('-', '')\n"
    "    if len(d) != 10:\n        raise ValueError(raw)\n    return f'{d[:3]}-{d[3:6]}-{d[6:]}'\n",
    # never raises: a wrong number is formatted anyway
    "def normalize_phone(raw):\n    d = ''.join(c for c in raw if c.isdigit())\n"
    "    return f'{d[:3]}-{d[3:6]}-{d[6:]}'\n",
    # wrong grouping
    "def normalize_phone(raw):\n    d = ''.join(c for c in raw if c.isdigit())\n"
    "    if len(d) != 10:\n        raise ValueError(raw)\n    return f'{d[:3]}-{d[3:7]}-{d[7:]}'\n",
]


def check_normalize_phone(student):
    normalize_phone = student.function("normalize_phone")
    for raw, expected in [
        ("(555) 123-4567", "555-123-4567"),
        ("555.123.4567", "555-123-4567"),
        (" 212 555 0199 ", "212-555-0199"),
        ("8005550000", "800-555-0000"),
    ]:
        got = normalize_phone(raw)
        assert got == expected, f"normalize_phone({raw!r}): expected {expected!r}, got {got!r}"
    for raw in ["123-4567", "555-123-45678", "call me", ""]:
        try:
            with student.raises(ValueError):
                normalize_phone(raw)
        except AssertionError:
            raise AssertionError(f"normalize_phone({raw!r}) must raise ValueError: it does not have 10 digits")


# --------------------------------------------------------------------------- #
# Check 3 — read-scores (input file created through the given save_text)
# --------------------------------------------------------------------------- #

READ_SCORES_STARTER = _with_helper("""\
def read_scores(path):
    # Each non-blank line of the file is "name: score".
    # Return a dict name -> score (an int).
    ...
""")

READ_SCORES_SOLUTION = _with_helper("""\
def read_scores(path):
    scores = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            name, score = line.split(":")
            scores[name.strip()] = int(score)
    return scores
""")

READ_SCORES_WRONG = [
    # blank lines are not skipped: the split fails on them
    _with_helper("def read_scores(path):\n    scores = {}\n    with open(path) as f:\n"
                 "        for line in f:\n            name, score = line.split(':')\n"
                 "            scores[name.strip()] = int(score)\n    return scores\n"),
    # the scores stay strings
    _with_helper("def read_scores(path):\n    scores = {}\n    with open(path) as f:\n"
                 "        for line in f:\n            line = line.strip()\n            if line:\n"
                 "                name, score = line.split(':')\n"
                 "                scores[name.strip()] = score.strip()\n    return scores\n"),
    # the names keep their spaces
    _with_helper("def read_scores(path):\n    scores = {}\n    with open(path) as f:\n"
                 "        for line in f:\n            line = line.strip()\n            if line:\n"
                 "                name, score = line.split(':')\n"
                 "                scores[name] = int(score)\n    return scores\n"),
]


def check_read_scores(student):
    cases = [
        ("class_a.txt", "Ana: 15\nBen: 12\n", {"Ana": 15, "Ben": 12}),
        ("class_b.txt", "Cy:9\n\n  Dan :  17  \nEva: 11\n\n", {"Cy": 9, "Dan": 17, "Eva": 11}),
        ("class_c.txt", "Zoe: 20", {"Zoe": 20}),
        ("class_d.txt", "\n\n", {}),
    ]
    for path, text, _ in cases:
        _write_input(student, path, text)
    read_scores = student.function("read_scores")
    for path, text, expected in reversed(cases):
        got = read_scores(path)
        assert got == expected, \
            f"read_scores on a file holding {text!r}: expected {expected!r}, got {got!r}"


# --------------------------------------------------------------------------- #
# Check 4 — max-temp-per-city (input file created through the given save_text)
# --------------------------------------------------------------------------- #

MAX_TEMP_STARTER = _with_helper("""\
import csv


def max_temp_per_city(path):
    # A CSV file with a header that includes the columns city and temp.
    # Return a dict city -> highest temp (a float).
    ...
""")

MAX_TEMP_SOLUTION = _with_helper("""\
import csv


def max_temp_per_city(path):
    best = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            city = row["city"]
            temp = float(row["temp"])
            if city not in best or temp > best[city]:
                best[city] = temp
    return best
""")

MAX_TEMP_WRONG = [
    # compares the temperatures as text: "9.5" > "12.0"
    _with_helper("import csv\n\n\ndef max_temp_per_city(path):\n    best = {}\n"
                 "    with open(path, newline='') as f:\n        for row in csv.DictReader(f):\n"
                 "            c, t = row['city'], row['temp']\n"
                 "            if c not in best or t > best[c]:\n                best[c] = t\n"
                 "    return {c: float(t) for c, t in best.items()}\n"),
    # starts every maximum at 0: a city always below zero gets 0.0
    _with_helper("import csv\n\n\ndef max_temp_per_city(path):\n    best = {}\n"
                 "    with open(path, newline='') as f:\n        for row in csv.DictReader(f):\n"
                 "            c, t = row['city'], float(row['temp'])\n"
                 "            best[c] = max(best.get(c, 0.0), t)\n    return best\n"),
    # keeps the last reading, not the highest
    _with_helper("import csv\n\n\ndef max_temp_per_city(path):\n    best = {}\n"
                 "    with open(path, newline='') as f:\n        for row in csv.DictReader(f):\n"
                 "            best[row['city']] = float(row['temp'])\n    return best\n"),
]


def check_max_temp_per_city(student):
    cases = [
        ("week.csv",
         "date,city,temp\n2026-01-05,Oslo,-3.5\n2026-01-05,Rome,12.0\n"
         "2026-01-06,Oslo,-1.0\n2026-01-06,Rome,9.5\n2026-01-07,Oslo,-6.2\n",
         {"Oslo": -1.0, "Rome": 12.0}),
        ("winter.csv",
         "date,city,temp\n2026-02-01,Helsinki,-12.5\n2026-02-02,Helsinki,-8.0\n"
         "2026-02-03,Helsinki,-15.0\n",
         {"Helsinki": -8.0}),
        ("reordered.csv",
         "temp,date,city\n21.5,2026-07-01,Lyon\n8,2026-07-01,Quito\n30.25,2026-07-02,Lyon\n"
         "19,2026-07-02,Quito\n",
         {"Lyon": 30.25, "Quito": 19.0}),
        ("empty.csv", "date,city,temp\n", {}),
    ]
    for path, text, _ in cases:
        _write_input(student, path, text)
    max_temp_per_city = student.function("max_temp_per_city")
    for path, text, expected in reversed(cases):
        got = max_temp_per_city(path)
        assert got == expected, \
            f"max_temp_per_city on a file holding {text!r}: expected {expected!r}, got {got!r}"


# --------------------------------------------------------------------------- #
# Check 5 — write-summary (the file the student writes, read back with read_file)
# --------------------------------------------------------------------------- #

WRITE_SUMMARY_STARTER = """\
def write_summary(rows, path):
    # rows: a list of (name, score) pairs, at least one.
    # Write to path one line "name: score" per row, then a last
    # line "average: X.XX" (two decimals).
    ...
"""

WRITE_SUMMARY_SOLUTION = """\
def write_summary(rows, path):
    total = 0
    with open(path, "w") as f:
        for name, score in rows:
            f.write(f"{name}: {score}\\n")
            total += score
        f.write(f"average: {total / len(rows):.2f}\\n")
"""

WRITE_SUMMARY_WRONG = [
    # append mode: a second summary is added after the first
    "def write_summary(rows, path):\n    total = 0\n    with open(path, 'a') as f:\n"
    "        for name, score in rows:\n            f.write(f'{name}: {score}\\n')\n"
    "            total += score\n        f.write(f'average: {total / len(rows):.2f}\\n')\n",
    # no line breaks
    "def write_summary(rows, path):\n    total = 0\n    with open(path, 'w') as f:\n"
    "        for name, score in rows:\n            f.write(f'{name}: {score}')\n"
    "            total += score\n        f.write(f'average: {total / len(rows):.2f}')\n",
    # the average is not formatted with two decimals
    "def write_summary(rows, path):\n    total = 0\n    with open(path, 'w') as f:\n"
    "        for name, score in rows:\n            f.write(f'{name}: {score}\\n')\n"
    "            total += score\n        f.write(f'average: {total / len(rows)}\\n')\n",
]


def check_write_summary(student):
    write_summary = student.function("write_summary")
    for rows, path, again, expected in [
        ([("Ana", 15), ("Ben", 12)], "summary.txt", False, ["Ana: 15", "Ben: 12", "average: 13.50"]),
        ([("Cy", 9), ("Dan", 17), ("Eva", 11)], "report.txt", False,
         ["Cy: 9", "Dan: 17", "Eva: 11", "average: 12.33"]),
        ([("Zoe", 20)], "solo.txt", False, ["Zoe: 20", "average: 20.00"]),
        # the same path again: the file must be replaced, not extended
        ([("Max", 7), ("Lea", 8)], "summary.txt", True, ["Max: 7", "Lea: 8", "average: 7.50"]),
    ]:
        write_summary(rows, path)
        got = student.read_file(path)
        assert got.splitlines() == expected, (
            f"write_summary({rows!r}, {path!r}): the file should hold the lines {expected!r}, "
            f"it holds {got!r}"
            + (" (the second summary written to this path must replace the first: "
               "open the file with 'w')" if again else "")
        )


# --------------------------------------------------------------------------- #
# Check 6 — file-mode (choice)
# --------------------------------------------------------------------------- #

FILE_MODE_CHOICES = ['"r"', '"w"', '"a"', '"x"']


def check_file_mode(answer: str):
    assert answer == '"a"', (
        '"a" (append) writes at the end and keeps what is there; "w" empties the '
        'file first; "r" only reads; "x" refuses a file that already exists'
    )


class Env:
    def __init__(self):
        pass

    def exercises(self):
        return [
            # --- practice, in lesson order ---------------------------------
            Exercise(
                key="clean-name", title="Clean up a typed name", points=0,
                starter=CLEAN_NAME_STARTER, examples=['clean_name("  aNA   maria ") == "Ana Maria"'],
                check=check_clean_name, solution=CLEAN_NAME_SOLUTION, wrong=CLEAN_NAME_WRONG,
            ),
            Exercise(
                key="predict-split", kind="text", points=0,
                title='What does print("a,b,,c".split(",")) print?',
                check=check_predict_split, solution="['a', 'b', '', 'c']",
                wrong=["['a', 'b', 'c']", "['a', 'b', ',c']"],
            ),
            Exercise(
                key="parse-time", title="A time of day in minutes", points=0,
                starter=PARSE_TIME_STARTER, examples=['parse_time("14:05") == 845'],
                check=check_parse_time, solution=PARSE_TIME_SOLUTION, wrong=PARSE_TIME_WRONG,
            ),
            Exercise(
                key="key-values", title="Parse key=value pairs", points=0,
                starter=KEY_VALUES_STARTER,
                examples=['key_values("name=Ana; age=31") == {"name": "Ana", "age": "31"}'],
                check=check_key_values, solution=KEY_VALUES_SOLUTION, wrong=KEY_VALUES_WRONG,
            ),
            Exercise(
                key="save-lines", title="Write lines to a file", points=0,
                starter=SAVE_LINES_STARTER,
                examples=['save_lines(["bread", "milk"], "shopping.txt")  # file: "bread\\nmilk\\n"'],
                check=check_save_lines, solution=SAVE_LINES_SOLUTION, wrong=SAVE_LINES_WRONG,
            ),
            Exercise(
                key="count-lines", title="Count the non-blank lines of a file", points=0,
                starter=COUNT_LINES_STARTER,
                examples=['count_lines(path) == 2  # file: "a\\n\\nb\\n"'],
                check=check_count_lines, solution=COUNT_LINES_SOLUTION, wrong=COUNT_LINES_WRONG,
            ),
            Exercise(
                key="column-values", title="One column of a CSV file", points=0,
                starter=COLUMN_STARTER,
                examples=['column_values(path, "qty") == ["12", "3"]  # file: "item,qty\\nrice,12\\ntea,3\\n"'],
                check=check_column_values, solution=COLUMN_SOLUTION, wrong=COLUMN_WRONG,
            ),
            # --- scored check ----------------------------------------------
            Exercise(
                key="parse-log-line", title="Parse a log line", points=1,
                starter=PARSE_LOG_STARTER,
                examples=['parse_log_line("2026-11-06 14:05:22 ERROR disk full")["message"] == "disk full"'],
                check=check_parse_log_line, solution=PARSE_LOG_SOLUTION, wrong=PARSE_LOG_WRONG,
            ),
            Exercise(
                key="normalize-phone", title="Normalize a phone number", points=1,
                starter=PHONE_STARTER,
                examples=['normalize_phone("(555) 123-4567") == "555-123-4567"',
                          'normalize_phone("123-4567")  # raises ValueError'],
                check=check_normalize_phone, solution=PHONE_SOLUTION, wrong=PHONE_WRONG,
            ),
            Exercise(
                key="read-scores", title="Read a file of scores", points=1,
                starter=READ_SCORES_STARTER,
                examples=['read_scores(path) == {"Ana": 15, "Ben": 12}  # file: "Ana: 15\\nBen: 12\\n"'],
                check=check_read_scores, solution=READ_SCORES_SOLUTION, wrong=READ_SCORES_WRONG,
            ),
            Exercise(
                key="max-temp-per-city", title="Highest temperature per city (CSV)", points=2,
                starter=MAX_TEMP_STARTER,
                examples=['max_temp_per_city(path) == {"Oslo": -1.0}'
                          '  # file: "date,city,temp\\n2026-01-05,Oslo,-3.5\\n2026-01-06,Oslo,-1.0\\n"'],
                check=check_max_temp_per_city, solution=MAX_TEMP_SOLUTION, wrong=MAX_TEMP_WRONG,
            ),
            Exercise(
                key="write-summary", title="Write a score summary", points=1,
                starter=WRITE_SUMMARY_STARTER,
                examples=['write_summary([("Ana", 15), ("Ben", 12)], "summary.txt")'
                          '  # file: "Ana: 15\\nBen: 12\\naverage: 13.50\\n"'],
                check=check_write_summary, solution=WRITE_SUMMARY_SOLUTION, wrong=WRITE_SUMMARY_WRONG,
            ),
            Exercise(
                key="file-mode", kind="choice", points=1,
                title="Which open() mode adds to the end of an existing file?",
                choices=FILE_MODE_CHOICES, check=check_file_mode, solution='"a"',
                wrong=['"w"', '"r"'],
            ),
        ]
