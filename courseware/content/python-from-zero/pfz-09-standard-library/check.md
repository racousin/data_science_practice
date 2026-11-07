# Check — Module 9

Seven exercises on the standard library, each worth 1 point. Press **Check**
as often as you like: only a passing attempt counts. The module is validated
at **70 %** of the points.

<!-- notes: 7 points in total, 5 needed. Pairs come back to the checker as
tuples or lists, both accepted; a Counter or a defaultdict must be turned into
a list or a dict before it is returned. -->

## 1. days_between

Write `days_between(start, end)` where `start` and `end` are dates written
`"YYYY-MM-DD"`. Return the number of days from `start` to `end` as an `int`:
negative if `end` is before `start`, `0` for the same day. Leap years and
month lengths must be right, so use `datetime.date`. Example:
`days_between("2026-03-01", "2026-03-15")` is `14`.

```mlarena:exercise id={{pfz-09-standard-library}} key=days-between
```

## 2. sort_dates

Write `sort_dates(dates)` that takes a list of dates written the European way,
`"DD/MM/YYYY"`, and returns them sorted from the oldest to the newest,
written in ISO format `"YYYY-MM-DD"`. Example:
`sort_dates(["25/12/2026", "14/07/2025"])` is
`["2025-07-14", "2026-12-25"]`. An empty list gives an empty list.

```mlarena:exercise id={{pfz-09-standard-library}} key=sort-iso-dates
```

## 3. pairs_summing_to

Write `pairs_summing_to(numbers, target)` that returns the list of pairs
`(a, b)` taken from two **different positions** of `numbers`, such that
`a + b == target`. Use `itertools.combinations` and keep the order it gives.
Example: `pairs_summing_to([1, 2, 3, 4, 5], 6)` is `[(1, 5), (2, 4)]`: no
`(3, 3)`, since there is only one 3, and no `(5, 1)`.

```mlarena:exercise id={{pfz-09-standard-library}} key=pairs-summing-to
```

## 4. most_common_words

Write `most_common_words(text, n)` that returns the `n` most frequent words
of `text` as a list of `(word, count)` pairs, most frequent first. Words are
separated by spaces, compared in lowercase, and the punctuation `.,!?;:` is
removed from the start and end of each word. Equal counts keep the order of
first appearance (as `Counter.most_common` does). Example:
`most_common_words("Rain, rain, go away!", 1)` is `[("rain", 2)]`.

```mlarena:exercise id={{pfz-09-standard-library}} key=most-common-words
```

## 5. to_json

Write `to_json(scores)` that takes a dictionary `{name: score}` and returns a
**JSON text** (a `str`): a list of objects `{"name": ..., "score": ...}`,
best score first, equal scores in alphabetical order of name. Example:
`to_json({"ana": 14, "bob": 17})` is
`'[{"name": "bob", "score": 17}, {"name": "ana", "score": 14}]'`
(spacing is free).

```mlarena:exercise id={{pfz-09-standard-library}} key=to-json
```

## 6. from_json

Write `from_json(text)`, the reverse direction: `text` is a JSON list of
objects `{"name": ..., "score": ...}`; return a dictionary `{name: score}`.
Skip the objects that have no `"score"` key. A text that is not valid JSON
must raise an error, as `json.loads` does. Example:
`from_json('[{"name": "bob", "score": 17}]')` is `{"bob": 17}`.

```mlarena:exercise id={{pfz-09-standard-library}} key=from-json
```

## 7. What does this print?

```python
from datetime import date, timedelta

print(date(2026, 2, 27) + timedelta(days=2))
```

Without running it, type the exact line printed.

```mlarena:exercise id={{pfz-09-standard-library}} key=predict-date
```
