# Check — Module 6

Six exercises on text and files. Each one is worth 1 point, except *Highest
temperature per city*, worth 2: 7 points in all. Press **Check** as often as
you like: there is no penalty, and a solved exercise stays solved. The module
counts as validated at **70 %**, that is 5 points out of 7.

Your code runs in a fresh, empty folder. Exercises 3 and 4 read files: their
starter contains a function `save_text(path, text)` marked **given, do not
change**, which the check calls to create its test files before it calls your
function. Keep it in your code. Exercise 5 writes a file: the check then reads
it back.

<!-- notes: 7 points in total, 5 needed for 70 %. parse-log-line needs
split(maxsplit=3); normalize-phone needs a ValueError; read-scores and
max-temp-per-city read files created through save_text (see the "How the
reading exercises get their files" slide); write-summary is checked by
reading the file back, twice on the same path to catch the "a" mode. -->

---

## 1. Parse a log line

A log line has the form `<date> <time> <level> <message>`, for example
`2026-11-06 14:05:22 ERROR disk full`. The message may contain spaces; the
line may have spaces or a line break around it. Write `parse_log_line(line)`
that returns a dictionary with the keys `"date"`, `"time"`, `"level"` and
`"message"`, all strings, the level in uppercase.
Example: `parse_log_line("2026-11-06 14:05:22 error disk full")` returns
`{"date": "2026-11-06", "time": "14:05:22", "level": "ERROR",
"message": "disk full"}`.

```mlarena:exercise id={{pfz-06-text-and-files}} key=parse-log-line
```

---

## 2. Normalize a phone number

People type phone numbers in many ways: `(555) 123-4567`, `555.123.4567`,
`555 123 4567`. Write `normalize_phone(raw)` that keeps only the digits of
`raw`. If there are exactly 10 digits, return them as `"XXX-XXX-XXXX"`
(3, 3 and 4 digits); otherwise raise a `ValueError`.
Example: `normalize_phone("(555) 123-4567")` returns `"555-123-4567"`;
`normalize_phone("123-4567")` raises `ValueError`.

```mlarena:exercise id={{pfz-06-text-and-files}} key=normalize-phone
```

---

## 3. Read a file of scores

Each non-blank line of a scores file has the form `name: score`, with
possibly spaces around the name and the score; blank lines may appear
anywhere. Write `read_scores(path)` that returns a dictionary mapping each
name (without surrounding spaces) to its score as an `int`. Keep the given
`save_text`.
Example: for a file holding `"Ana: 15\nBen: 12\n"`, `read_scores(path)`
returns `{"Ana": 15, "Ben": 12}`.

```mlarena:exercise id={{pfz-06-text-and-files}} key=read-scores
```

---

## 4. Highest temperature per city (2 points)

A CSV file has a header line that includes the columns `city` and `temp`, in
any order, then one reading per line. Write `max_temp_per_city(path)` that
returns a dictionary mapping each city to its highest temperature, as a
`float`. Temperatures can be negative. A file with only the header gives
`{}`. Keep the given `save_text`.
Example: for a file holding
`"date,city,temp\n2026-01-05,Oslo,-3.5\n2026-01-06,Oslo,-1.0\n"`,
`max_temp_per_city(path)` returns `{"Oslo": -1.0}`.

```mlarena:exercise id={{pfz-06-text-and-files}} key=max-temp-per-city
```

---

## 5. Write a score summary

`rows` is a list of `(name, score)` pairs, with at least one pair. Write
`write_summary(rows, path)` that writes to the file `path` one line
`name: score` per pair, in order, then a last line `average: X.XX`, the
average score with two decimals. Every line ends with `"\n"`. If the file
already exists, it is replaced.
Example: `write_summary([("Ana", 15), ("Ben", 12)], "summary.txt")` writes
`"Ana: 15\nBen: 12\naverage: 13.50\n"`.

```mlarena:exercise id={{pfz-06-text-and-files}} key=write-summary
```

---

## 6. Appending to a file

Which mode of `open()` adds text at the end of an existing file and keeps
what is already in it?

```mlarena:exercise id={{pfz-06-text-and-files}} key=file-mode
```
