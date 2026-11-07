# Check — Module 11

Five exercises on pandas. Each is worth 1 point, except `load_and_clean` and
`merge_and_aggregate`, worth 2 each (7 points in all). Write your code under
the exercise and press **Check** as often as you like: hidden tests call
your function on tables built for the test, including cases not shown here,
and compare your result with the expected table, value by value. The module
is validated at **70 %** of the points.

Each starter already imports pandas as `pd`. Where the expected result has
the index `0, 1, 2, ...`, finish with `reset_index(drop=True)`.

<!-- notes: About 60 minutes. The checks compare whole tables
(pandas.testing), so the order of the rows and of the columns matters, and
so does the index: the failure message prints the expected table and the
returned one, read them side by side. Most frequent fails: dropna() without
subset (load-and-clean), forgetting round(2) (mean-by-group), nlargest on the
whole table instead of per group (top-k), a left merge that keeps products
never ordered, pivot_table with fill_value=0 instead of NaN. -->

---

## 1. Load and clean a sales file (2 points)

Write `load_and_clean(csv_text)`. `csv_text` is the content of a CSV file
with the columns `date, store, product, quantity, price`, for example:

```text
date,store,product,quantity,price
2026-03-01,North,apples,12,0.5
2026-03-01,North,pears,,0.8
2026-03-01,South,apples,7,0.55
2026-03-01,South,apples,7,0.55
2026-03-02,North,apples,10,
2026-03-02,South,pears,4,0.75
```

Return a DataFrame with the same columns, in this order of steps:

1. read the text (with `io.StringIO`);
2. drop the exact duplicate rows, keeping the first;
3. drop the rows where `quantity` is missing, but **keep** the rows where
   only `price` is missing;
4. convert `quantity` to `int` and `date` to datetime (`pd.to_datetime`);
5. reset the index to `0, 1, 2, ...`.

On the file above, the result has 4 rows: the repeated South apples row and
the pears row without a quantity are gone; the North apples row of March 2
stays, with a missing price.

```mlarena:exercise id={{pfz-11-pandas}} key=load-and-clean
```

---

## 2. Mean of a column per group

Write `mean_by_group(df, group_col, value_col)`. Return a Series with the
mean of the column `value_col` for each value of the column `group_col`,
**rounded to 2 decimals**, with the groups as index, sorted. Use the
parameters: the tests call it on tables with other column names.

Example: with `grades` holding the classes `B, A, A, B, A, C` and the
grades `14.0, 12.5, 9.0, 11.0, 16.0, 13.0`,
`mean_by_group(grades, "class", "grade")` returns
`A 12.5, B 12.5, C 13.0`.

```mlarena:exercise id={{pfz-11-pandas}} key=mean-by-group
```

---

## 3. The top k rows of each group

Write `top_k_per_group(df, group_col, value_col, k)`. Return, for each group
of `group_col`, the `k` rows with the **largest** `value_col` (all the rows
of a group that has fewer than `k`). Keep every column. Order the result by
group (ascending), then by value (largest first), and reset the index.

Example: with products in the categories `fruit` (sold 120, 80, 150),
`dairy` (95, 40, 70) and `bakery` (60),
`top_k_per_group(sales, "category", "sold", 1)` returns three rows: the
bakery product (60), the dairy product sold 95, the fruit product sold 150.

```mlarena:exercise id={{pfz-11-pandas}} key=top-k-per-group
```

---

## 4. Revenue per product: merge, then aggregate (2 points)

Write `merge_and_aggregate(orders, products)`. `orders` has the columns
`order_id, product_id, quantity`; `products` has
`product_id, name, unit_price`. Return a DataFrame with exactly two columns,
`name` and `revenue`, where `revenue` is the total of
`quantity * unit_price` over all the orders of that product. Keep only
products that were ordered, and ignore orders whose `product_id` is not in
`products`. Sort by revenue, largest first, and reset the index.

Example: pens at 1.5 ordered 10 and 4 times, a notebook at 3.0 ordered 2
and 3 times, a stapler at 12.0 ordered once give
`pen 21.0, notebook 15.0, stapler 12.0`.

```mlarena:exercise id={{pfz-11-pandas}} key=merge-and-aggregate
```

---

## 5. From a long table to a wide table

Write `pivot_wide(df)`. `df` is a long table with the columns `date`,
`city` and `temp`, with at most one row per date and city. Return the wide
table: one row per date (the dates as index, sorted), one column per city
(sorted), the temperatures as values, and NaN where a city has no reading
on a date.

Example: Oslo on three dates and Lima on the first two give a table of 3
rows and the 2 columns `Lima`, `Oslo`, with NaN for Lima on the third date.

```mlarena:exercise id={{pfz-11-pandas}} key=pivot-wide
```
