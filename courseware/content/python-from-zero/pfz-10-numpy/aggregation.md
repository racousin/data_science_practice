# Aggregation

An **aggregation** reduces many values to a few: a total, a mean, a maximum.
On a 2-D array you choose the direction with the `axis` argument, for
example the total per store or the total per day. This lesson also covers
the positions of extremes (`argmax`) and running totals (`cumsum`).

<!-- notes: 25 minutes. The axis argument is the only hard point: repeat
"the axis you name is the one that disappears". cumsum is introduced here
because the scored moving-sum exercise builds on it; std with ddof is
mentioned because pandas uses ddof=1 by default (module 11). -->

---

## Whole-array statistics

Every aggregation exists as a method and as a function:

```python
import numpy as np

temps = np.array([12.5, 15.0, 9.5, 14.0])
temps.sum()       # 51.0
temps.mean()      # 12.75
temps.min()       # 9.5      np.min(temps) is the same
temps.max()       # 15.0
temps.std()       # 2.077...   standard deviation
```

`std` is the **population** standard deviation by default (it divides by
`n`). `temps.std(ddof=1)` divides by `n - 1`, the "sample" version some
tools use; the two differ on small arrays.

---

## Choosing an axis

On a 2-D array, `axis=0` aggregates **down the columns** (one result per
column) and `axis=1` **along the rows** (one result per row). The axis you
name is the one that disappears from the shape.

```python
sales = np.array([[120, 80, 45],
                  [100, 95, 60]])    # shape (2, 3): 2 days, 3 stores
sales.sum()            # 500                     grand total
sales.sum(axis=0)      # array([220, 175, 105])  per store, shape (3,)
sales.sum(axis=1)      # array([245, 255])       per day, shape (2,)
sales.mean(axis=0)     # array([110. ,  87.5,  52.5])
```

The rule holds in any number of dimensions: on an array of shape
`(4, 4, 2)`, `.sum(axis=2)` adds along the last dimension and leaves shape
`(4, 4)`.

---

## Practice: totals per store

`sales` is a 2-D array with one row per day and one column per store. Write
`store_totals(sales)`, which returns the total sales of **each store**: a
1-D array with one value per column. For example,
`store_totals(np.array([[120, 80], [100, 95]]))` returns
`array([220, 175])`.

```mlarena:exercise id={{pfz-10-numpy}} key=store-totals
```

---

## Where is the maximum?

`argmax` and `argmin` return the **position** of the largest or smallest
value, not the value itself:

```python
temps = np.array([12.5, 15.0, 9.5, 14.0])
temps.argmax()            # 1      the second reading
temps[temps.argmax()]     # 15.0

daily = sales.sum(axis=1)     # array([245, 255])
daily.argmax()                # 1      the busiest day
sales.argmax(axis=1)          # array([0, 0])  best store of each day
```

---

## Practice: choose the axis

`temps` holds a week of hourly temperatures: shape `(7, 24)`, one row per
day, one column per hour. Which call returns the **maximum temperature of
each day**, an array of 7 values?

```mlarena:exercise id={{pfz-10-numpy}} key=axis-choice
```

---

## Running totals with cumsum

`np.cumsum` returns the **cumulative sum**: element `i` is the total of the
elements `0` to `i`.

```python
steps = np.array([3000, 4500, 2000, 6000])   # steps per day
np.cumsum(steps)      # array([ 3000,  7500,  9500, 15500])
```

The difference of two running totals is the sum of the values in between:
`total[5] - total[2]` is `x[3] + x[4] + x[5]`. Subtracting two shifted
slices of the running totals gives many such sums at once, without a loop.

For the sums that start at the first element, put a `0` in front of the
array before the running total. `np.concatenate` joins arrays (or lists) end
to end:

```python
np.concatenate(([0], steps))             # array([   0, 3000, 4500, 2000, 6000])
np.cumsum(np.concatenate(([0], steps)))  # array([    0,  3000,  7500,  9500, 15500])
```

---

## Centring the columns

Aggregations combine with broadcasting. `table.mean(axis=0)` has one value
per column, shape `(columns,)`: subtracting it from the table subtracts each
column's own mean.

```python
grades = np.array([[12.0, 15.0],
                   [ 8.0, 15.5],
                   [16.0,  9.5]])     # 3 students, 2 subjects
grades.mean(axis=0)                   # array([12. , 13.333...])
grades - grades.mean(axis=0)          # each column now has mean 0
```

---

## Check yourself

1. `a` has shape `(10, 4)`. What are the shapes of `a.mean(axis=0)` and of
   `a.mean(axis=1)`?
2. What does `np.array([5, 1, 7, 7]).argmax()` return?
3. What is `np.cumsum(np.array([1, 2, 3, 4]))`?

<details>
<summary>Answers</summary>

1. `(4,)`, one mean per column; `(10,)`, one mean per row.
2. `2`: the position of the first maximum.
3. `array([ 1,  3,  6, 10])`.

</details>
