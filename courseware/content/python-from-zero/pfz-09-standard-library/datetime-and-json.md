# datetime and json

Dates are harder than they look: months have different lengths, some years
are leap years, and every country writes them differently. The module
`datetime` handles all of it. The module `json` turns Python data into text
that any program can read, and back.

<!-- notes: 35 minutes. The two traps: strptime format codes (%m month vs %M
minute), and dumps/loads (strings) vs dump/load (files). -->

---

## Dates

```python
from datetime import date

d = date(2026, 11, 6)
d.year, d.month, d.day          # (2026, 11, 6)
d.weekday()                     # 4: Monday is 0, Sunday is 6
d.isoformat()                   # '2026-11-06'
date.fromisoformat("2026-12-25")    # datetime.date(2026, 12, 25)
date.today()                    # the current date
```

`"YYYY-MM-DD"` is the **ISO** format: unambiguous, and its text order is
also the chronological order. `print(d)` shows a date in this format; the
value itself displays as `datetime.date(2026, 12, 25)`: the module, the
class, then the year, month and day.

---

## Date arithmetic with timedelta

A `timedelta` is a duration. Adding one to a date gives another date;
subtracting two dates gives a `timedelta`, whose `.days` is a number:

```python
from datetime import date, timedelta

start = date(2026, 12, 30)
start + timedelta(days=3)          # datetime.date(2027, 1, 2): the year changes
due = date(2027, 1, 15)
gap = due - start
gap                                # datetime.timedelta(days=16)
gap.days                           # 16
```

`datetime` knows month lengths and leap years, so never compute dates by
adding to the day number yourself.

---

## Practice: weekday_name

Write `weekday_name(iso)` that takes a date written `"YYYY-MM-DD"` and
returns the English name of its day of the week. Convert with
`date.fromisoformat`, then use `weekday()` as an index into a list of day
names starting with `"Monday"`. Example: `weekday_name("2026-11-06")` is
`"Friday"`.

```mlarena:exercise id={{pfz-09-standard-library}} key=weekday-name
```

---

## Reading and writing other formats

`datetime.strptime` reads a date written in any format; `strftime` writes
one. Both use **format codes**:

```python
from datetime import datetime

t = datetime.strptime("25/12/2026 18:30", "%d/%m/%Y %H:%M")
t.date()                        # datetime.date(2026, 12, 25)
t.strftime("%Y-%m-%d")          # '2026-12-25'
t.strftime("%d %B %Y")          # '25 December 2026'
```

`%d` day, `%m` month, `%Y` four-digit year, `%H` hour, `%M` **minute**,
`%B` month name. A text that does not match the format raises `ValueError`.

---

## JSON

**JSON** is a text format for data, used by web services and configuration
files. `json.dumps` turns Python data into JSON text, `json.loads` reads it:

```python
import json

order = {"client": "ana", "items": ["pen", "ink"], "paid": True}
text = json.dumps(order)
text      # '{"client": "ana", "items": ["pen", "ink"], "paid": true}'
json.loads(text) == order       # True
```

JSON has fewer types than Python: dicts become objects with string keys,
lists **and tuples** become arrays, `True`/`False` become `true`/`false`,
`None` becomes `null`. A date has no JSON form: store it as an ISO string.

---

## Practice: predict json.dumps

```python
import json
print(json.dumps({"open": True, "note": None, "sizes": (1, 2)}))
```

What does this print? Type the exact line.

```mlarena:exercise id={{pfz-09-standard-library}} key=json-dumps
```

---

## JSON files

The `s` in `dumps` and `loads` stands for *string*. Without it, `json.dump`
and `json.load` write to and read from an open file:

```python
with open("order.json", "w") as f:
    json.dump(order, f, indent=2)       # indent: readable output

with open("order.json") as f:
    loaded = json.load(f)
```

A text that is not valid JSON makes `json.loads` raise
`json.JSONDecodeError`, a subclass of `ValueError`: catch it with
`except ValueError:` when the text comes from outside your program.

---

## Check yourself

1. How do you get the number of days between two `date` objects?
2. Which format code is the month in `strptime`, `%m` or `%M`?
3. What is the difference between `json.dumps` and `json.dump`?

<details>
<summary>Answers</summary>

1. Subtract them and read `.days`: `(end - start).days`.
2. `%m`; `%M` is the minute.
3. `dumps` returns a JSON string; `dump` writes the JSON to an open file.

</details>
