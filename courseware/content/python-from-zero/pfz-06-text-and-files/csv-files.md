# CSV Files

A **CSV** file (comma-separated values) is a table in plain text: one line
per row, the values separated by commas, usually with a header line that names
the columns. Spreadsheets export it and every data tool reads it. Python's
`csv` module reads and writes it correctly, including the tricky cases.

<!-- notes: 30 minutes. Show the quoted-comma case early: it is the reason to
use the csv module instead of split(","). Remind that every value read is a
string. pandas (module 11) reads CSV in one line; this lesson is what it does
underneath. -->

---

## What a CSV file looks like

```text
date,city,temp
2026-01-05,Oslo,-3.5
2026-01-05,Rome,12.0
2026-01-06,Oslo,-1.0
```

The first line is the header. A value that contains a comma is put between
double quotes: `"Smith, Ana",Lyon` is two values, not three. That is why
`line.split(",")` is not enough to read a CSV file.

---

## `csv.reader`: rows as lists

```python
import csv

with open("weather.csv", newline="") as f:
    reader = csv.reader(f)
    header = next(reader)        # ['date', 'city', 'temp']
    for row in reader:
        print(row)               # ['2026-01-05', 'Oslo', '-3.5'] ...
```

Open CSV files with `newline=""`: the `csv` module handles line endings
itself. `next(reader)` takes the first row, here the header, so the loop sees
only the data rows. Every value is a string: `float(row[2])` before any
comparison or calculation.

---

## `csv.DictReader`: rows as dictionaries

`DictReader` uses the header to turn each row into a dictionary, so you
reach a value by its column name, whatever the column order.

```python
import csv

with open("weather.csv", newline="") as f:
    for row in csv.DictReader(f):
        temp = float(row["temp"])
        print(f'{row["city"]}: {temp}')
# Oslo: -3.5
# Rome: 12.0
# Oslo: -1.0
```

Prefer `DictReader` when the file has a header: the code still works if
someone adds or reorders columns.

---

## Practice: one column of a CSV file

Write `column_values(path, column)` that returns the list of the values of
the column named `column` in the CSV file `path`, in row order, as strings.
The file has a header line; values may be quoted and contain commas. Keep the
given `save_text` of the starter, which the check uses to create the files.
Example: for a file holding `"item,qty\nrice,12\ntea,3\n"`,
`column_values(path, "qty")` returns `["12", "3"]`.

```mlarena:exercise id={{pfz-06-text-and-files}} key=column-values
```

---

## Writing a CSV file

`csv.writer` writes rows given as lists and adds the quotes where needed.

```python
import csv

rows = [["Smith, Ana", 15], ["Ben Lee", 12]]
with open("grades.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["name", "grade"])      # the header
    writer.writerows(rows)                  # all the data rows
# grades.csv:
# name,grade
# "Smith, Ana",15
# Ben Lee,12
```

`csv.DictWriter(f, fieldnames=[...])` does the same from dictionaries.

---

## Check yourself

1. Why does `'"Smith, Ana",Lyon'.split(",")` give a wrong result?
2. What is the type of `row["temp"]` from a `DictReader`?
3. Which argument should `open` get for a CSV file, read or written?

<details>
<summary>Answers</summary>

1. It cuts inside the quoted name: `['"Smith', ' Ana"', 'Lyon']`.
2. `str`, always; convert with `float()` or `int()`.
3. `newline=""`.

</details>
