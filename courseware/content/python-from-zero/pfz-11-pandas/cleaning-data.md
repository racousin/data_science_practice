# Cleaning Data

Real tables are messy: missing values, rows entered twice, numbers stored as
text, dates as strings. Cleaning comes before every analysis, and a few
pandas methods cover most cases. This lesson treats each problem in turn on
a small sales file.

<!-- notes: 35 minutes. Insist on dropna(subset=...): plain dropna() removes a
row as soon as ANY column is missing, which often throws away good data
(the scored load-and-clean exercise tests exactly this). NaN forces a column
to float: that is why quantity is read as float64 and must be converted back
to int once the missing rows are gone. -->

---

## A messy file

```python
import io
import pandas as pd

text = """date,store,product,quantity,price
2026-03-01,North,apples,12,0.5
2026-03-01,North,pears,,0.8
2026-03-01,South,apples,7,0.55
2026-03-01,South,apples,7,0.55
2026-03-02,North,apples,10,
"""
sales = pd.read_csv(io.StringIO(text))
```

Two values are missing (a quantity and a price), one row appears twice, and
`date` is read as text. Because of the missing value, `quantity` is read as
`float64` (12.0, NaN, 7.0, ...): NaN only exists for floats.

---

## Missing values

pandas marks a missing value as `NaN`. `isna()` gives a boolean table,
`True` where a value is missing; summed, it counts the missing values of
each column.

```python
sales.isna().sum()       # date 0, store 0, product 0, quantity 1, price 1
sales.dropna()                        # drop rows with ANY missing value
sales.dropna(subset=["quantity"])     # only rows missing a quantity
sales["price"].fillna(0.0)            # replace missing prices by 0.0
sales["price"].fillna(sales["price"].mean())    # or by the mean
```

Choose deliberately: a sale without a quantity is unusable, but a sale
without a price may still count in the quantities sold.

---

## Practice: missing values per column

Write `missing_per_column(df)`: it returns a Series whose index is the
column names of `df` and whose values are the number of missing values in
each column. A column with no missing value gives `0`. For example, on a
survey table with one missing name and two missing ages, the result is
`name 1, age 2, city 0`.

```mlarena:exercise id={{pfz-11-pandas}} key=missing-per-column
```

---

## Duplicates

`duplicated()` marks each row that repeats an earlier row exactly;
`drop_duplicates()` removes them and keeps the first occurrence.

```python
sales.duplicated()             # False, False, False, True, False
sales = sales.drop_duplicates()
sales.drop_duplicates(subset=["date", "store", "product"])  # same keys
```

With `subset`, two rows count as duplicates when they agree on those
columns only.

---

## Fixing types

`astype` converts a column; `pd.to_datetime` turns date strings into real
dates, which can then be compared, sorted and split into parts.

```python
sales = sales.dropna(subset=["quantity"])
sales["quantity"] = sales["quantity"].astype(int)    # 12.0 -> 12
sales["date"] = pd.to_datetime(sales["date"])
sales["date"].dt.day_name()      # Sunday, Sunday, ...
pd.to_numeric(pd.Series(["3", "x"]), errors="coerce")   # 3.0, NaN
```

`astype(int)` fails while a NaN remains: drop or fill the missing values
first. `errors="coerce"` turns what cannot be converted into NaN.

---

## Cleaning text

The `.str` accessor applies string methods to every value of a text column:

```python
names = pd.Series(["  Apples", "PEARS ", "apples"])
names.str.strip().str.lower()            # apples, pears, apples

prices = pd.Series(["$4.50", "$12"])
prices.str.replace("$", "", regex=False).astype(float)   # 4.5, 12.0
```

`regex=False` makes `replace` look for the text exactly as written (`$` has
a special meaning in regular expressions).

---

## Practice: price strings to numbers

Write `parse_prices(prices)`. `prices` is a Series of strings such as
`"$4.50"`, `"$12"` or `"$1,299.00"`: a dollar sign, and sometimes a comma
between thousands. Return a Series of floats with the same index:
`4.5`, `12.0`, `1299.0`. Remove both the `$` and the `,` before converting.

```mlarena:exercise id={{pfz-11-pandas}} key=parse-prices
```

---

## Check yourself

1. Why is a column of whole numbers read as `float64` when one value is
   missing?
2. What is the difference between `df.dropna()` and
   `df.dropna(subset=["price"])`?
3. Which call removes rows entered twice?

<details>
<summary>Answers</summary>

1. The missing value is NaN, a float: the whole column becomes float.
2. The first drops a row if any column is missing; the second only if
   `price` is missing.
3. `df.drop_duplicates()`.

</details>
