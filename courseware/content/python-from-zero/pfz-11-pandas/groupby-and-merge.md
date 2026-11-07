# groupby and merge

Summaries answer "how much per category?"; joins answer "what is the name
of product 3?". `groupby` splits a table into groups and aggregates each
one; `merge` combines two tables on a common key; `pivot` reshapes a long
table into a wide one. Together they cover most everyday reports.

<!-- notes: 35 minutes. groupby is split-apply-combine: draw the three steps.
The merge choice exercise is about the default how="inner"; ask the class
before revealing. The last two sections (top rows per group, pivot) are the
patterns of the scored check: show them, do not skip them. -->

---

## groupby: one result per group

`df.groupby(column)` splits the rows by the values of `column`; an
aggregation on a selected column then gives **one value per group**, with
the groups as index, sorted.

```python
import pandas as pd

expenses = pd.DataFrame({
    "category": ["food", "rent", "food", "transport", "food"],
    "amount": [42.5, 800.0, 17.5, 30.0, 25.0],
})
expenses.groupby("category")["amount"].sum()
# food 85.0, rent 800.0, transport 30.0
expenses.groupby("category")["amount"].mean()    # food 28.33...
expenses.groupby("category")["amount"].count()   # food 3, rent 1, ...
```

---

## Several statistics, flat results

`agg` computes several statistics at once. `as_index=False` (or
`reset_index()` afterwards) keeps the groups as an ordinary column instead
of the index.

```python
expenses.groupby("category")["amount"].agg(["sum", "mean", "max"])
totals = expenses.groupby("category", as_index=False)["amount"].sum()
#     category  amount
# 0       food    85.0
# 1       rent   800.0
# 2  transport    30.0
```

`round(2)` on the result rounds every value to 2 decimals.

---

## Practice: total per category

Write `total_by_category(expenses)`. `expenses` is a DataFrame with the
columns `category` and `amount`. Return a Series with the **total** amount
of each category, the categories as index in alphabetical order. For the
table above (plus a transport expense of 12.0), the result is
`food 85.0, rent 800.0, transport 42.0`.

```mlarena:exercise id={{pfz-11-pandas}} key=total-by-category
```

---

## The top rows of each group

To keep, say, the two best-selling products of each category: sort by
category and by sales (largest first), then keep the first rows of each
group with `groupby(...).head(k)`.

```python
sales = pd.DataFrame({
    "category": ["fruit", "dairy", "fruit", "dairy", "fruit"],
    "product": ["apples", "milk", "pears", "cheese", "plums"],
    "sold": [120, 95, 80, 40, 150],
})
ordered = sales.sort_values(["category", "sold"], ascending=[True, False])
ordered.groupby("category").head(1)       # milk (dairy), plums (fruit)
```

`head(k)` keeps every row of a group that has fewer than `k`.

---

## merge: joining two tables

`merge` matches the rows of two tables on a **key** column they share:

```python
orders = pd.DataFrame({"order_id": [1, 2, 3],
                       "customer_id": [10, 11, 99], "total": [25, 40, 15]})
customers = pd.DataFrame({"customer_id": [10, 11, 12],
                          "name": ["Ana", "Ben", "Cy"]})
orders.merge(customers, on="customer_id")               # 2 rows
orders.merge(customers, on="customer_id", how="left")   # 3 rows
```

The default `how="inner"` keeps only keys found in **both** tables: order 3
(customer 99, unknown) and customer 12 (no order) disappear. `how="left"`
keeps every row of the left table, with NaN where nothing matches.

---

## Practice: how many rows?

`orders` has 5 rows. Two of them have a `customer_id` that does not appear
in `customers`, and each `customer_id` appears at most once in `customers`.
How many rows does `orders.merge(customers, on="customer_id")` have?

```mlarena:exercise id={{pfz-11-pandas}} key=merge-rows
```

---

## pivot: long to wide

A **long** table has one row per measurement; a **wide** table has one row
per date and one column per city. `pivot` turns one into the other:

```python
readings = pd.DataFrame({
    "date": ["01-01", "01-01", "01-02", "01-02", "01-03"],
    "city": ["Oslo", "Lima", "Oslo", "Lima", "Oslo"],
    "temp": [-3.0, 24.5, -5.5, 23.0, -1.0],
})
readings.pivot(index="date", columns="city", values="temp")
# city   Lima  Oslo
# date
# 01-01  24.5  -3.0
# 01-02  23.0  -5.5
# 01-03   NaN  -1.0
```

A missing combination becomes NaN. `pivot` needs at most one row per
(date, city); with repeats, use `pivot_table`, which aggregates them.

---

## Check yourself

1. What does `df.groupby("city")["temp"].max()` return?
2. Which rows does an inner merge drop?
3. A long table has 3 dates and 4 cities, one reading each. What is the
   shape of its pivot?

<details>
<summary>Answers</summary>

1. A Series: the maximum temperature of each city, cities as index.
2. Rows whose key is missing from the other table.
3. `(3, 4)`: one row per date, one column per city.

</details>
