# Select and Filter

Most questions about a table start by keeping part of it: some columns, the
rows that meet a condition, one value at a given row. This lesson covers
column selection, boolean filters (the masks of module 10, on columns),
`loc` and `iloc`, sorting, and resetting the index.

<!-- notes: 30 minutes. Two traps: double brackets for several columns, and
loc (labels) versus iloc (positions), which only differ once the index is no
longer 0, 1, 2 ... - that is why the predict exercise uses the index 10, 20,
30. After a filter the index has gaps: show reset_index(drop=True), which the
checks of this module require. -->

---

## Selecting columns

One column name gives a Series; a **list** of names gives a DataFrame with
those columns, in that order.

```python
import pandas as pd

shop = pd.DataFrame({
    "name": ["milk", "cheese", "bread", "coffee"],
    "price": [1.15, 6.4, 2.3, 7.9],
    "stock": [40, 5, 12, 8],
})
shop["price"]                 # a Series
shop[["name", "price"]]       # a DataFrame: note the double brackets
shop["value"] = shop["price"] * shop["stock"]    # a new column
```

Arithmetic on columns works element by element, as with NumPy arrays.

---

## Filtering rows

A comparison on a column gives a boolean Series. Inside the brackets, it
keeps the rows where it is `True`:

```python
shop["price"] < 3                 # True, False, True, False
shop[shop["price"] < 3]           # the rows of milk and bread
shop[(shop["price"] < 3) & (shop["stock"] > 20)]     # milk only
shop[shop["name"].isin(["milk", "coffee"])]
```

As in NumPy, combine conditions with `&`, `|` and `~`, each in
parentheses. `isin` tests membership in a list.

---

## The index after a filter

A filter keeps the original labels of the rows, so the index can have gaps:

```python
cheap = shop[shop["price"] < 3]
cheap.index                       # Index([0, 2], dtype='int64')
cheap = cheap.reset_index(drop=True)
cheap.index                       # RangeIndex(start=0, stop=2, step=1): 0, 1
```

`reset_index(drop=True)` numbers the rows again from 0 and drops the old
labels (without `drop=True`, they would become a new column `index`).

---

## Practice: cheap products

Write `cheap_products(df, max_price)`. `df` has (at least) the columns
`name` and `price`. Return the rows whose price is **at most** `max_price`,
with only the columns `name` and `price`, in their original order, and the
index reset to `0, 1, 2, ...`. When no product is cheap enough, the result
is an empty DataFrame that still has the two columns.

```mlarena:exercise id={{pfz-11-pandas}} key=cheap-products
```

---

## loc and iloc

`loc` selects by **label** (the index and column names); `iloc` by
**position** (0 for the first row, as in a list).

```python
temps = pd.DataFrame({"city": ["Oslo", "Rome", "Lima"],
                      "temp": [4, 18, 22]}, index=[10, 20, 30])
temps.loc[20, "city"]         # 'Rome'   the row labelled 20
temps.iloc[0]                 # the first row: Oslo, 4
temps.iloc[-1]["temp"]        # 22       the last row
temps.loc[temps["temp"] > 10, "city"]    # filter and column at once
```

With the default index `0, 1, 2, ...`, label and position coincide; after a
filter or a sort they no longer do.

---

## Practice: predict loc and iloc

With the `temps` table above (index `10, 20, 30`), what does this line
print?

```python
print(temps.loc[20, "city"], temps.iloc[2]["temp"])
```

```mlarena:exercise id={{pfz-11-pandas}} key=loc-iloc
```

---

## Sorting

`sort_values` sorts the rows by one or several columns:

```python
shop.sort_values("price")                     # cheapest first
shop.sort_values("price", ascending=False)    # most expensive first
shop.sort_values(["stock", "price"], ascending=[True, False])
shop.nlargest(2, "price")                     # the 2 most expensive
```

With several columns, rows are ordered by the first column, then by the
second where the first is equal. Sorting also keeps the old labels: follow
with `reset_index(drop=True)` when you need `0, 1, 2, ...`.

---

## Check yourself

1. What is the difference between `df["price"]` and `df[["price"]]`?
2. Write the filter for the rows where `stock` is 0 or `price` is above 5.
3. After `df = df.sort_values("price")`, is `df.iloc[0]` the same row as
   `df.loc[0]`?

<details>
<summary>Answers</summary>

1. The first is a Series; the second a DataFrame with one column.
2. `df[(df["stock"] == 0) | (df["price"] > 5)]`.
3. Not in general: `iloc[0]` is the cheapest row (first position), `loc[0]`
   the row that had label 0 before the sort.

</details>
