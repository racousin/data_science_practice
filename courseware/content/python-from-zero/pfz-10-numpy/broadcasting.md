# Broadcasting

So far the arrays in an operation had the same shape, or one side was a
single number. **Broadcasting** is the rule that lets NumPy combine arrays of
*different* shapes, such as a column and a row, by stretching the smaller one
without copying it. It replaces two nested loops by one line.

<!-- notes: 30 minutes. Draw the shapes aligned on the right on the board,
every time. The "column times row" table is the example to remember; the
pairwise differences at the end prepare the scored pairwise-distances
exercise (which adds one more dimension). -->

---

## A number with an array

You have already used broadcasting: in `prices * 1.2`, the single number is
used for every element, as if it were an array of the same shape filled
with 1.2.

The same happens between a 2-D array and a 1-D array whose length matches
the number of columns: the 1-D array is used for **every row**.

```python
import numpy as np

sales = np.array([[120, 80, 45],
                  [100, 95, 60]])       # shape (2, 3): days x stores
unit_price = np.array([2.0, 1.5, 3.0])  # shape (3,): one per store
sales * unit_price
# array([[240. , 120. , 135. ],
#        [200. , 142.5, 180. ]])
```

---

## The rule

To combine two shapes, NumPy lines them up **from the right** and compares
the sizes dimension by dimension. Two sizes are compatible when they are
**equal**, or when one of them is **1** (that side is stretched). A missing
dimension on the left counts as 1.

| a | b | result |
|---|---|---|
| (2, 3) | (3,) | (2, 3) |
| (4, 1) | (1, 5) | (4, 5) |
| (2, 3) | (2,) | error: 3 and 2 differ |

When the shapes are not compatible, NumPy raises *ValueError: operands could
not be broadcast together with shapes (2,3) (2,)*.

---

## Making a column with np.newaxis

To combine every element of one 1-D array with every element of another,
turn the first into a **column** of shape `(n, 1)`. Indexing with
`np.newaxis` (or `None`) adds a dimension of size 1:

```python
prices = np.array([10.0, 20.0, 5.0])   # shape (3,)
prices[:, np.newaxis].shape            # (3, 1)   a column
prices.reshape(-1, 1).shape            # (3, 1)   same thing
```

A column `(3, 1)` and a row `(2,)` broadcast to a `(3, 2)` table:

```python
rates = np.array([0.2, 0.1])            # shape (2,)
prices[:, np.newaxis] * rates
# array([[2. , 1. ],
#        [4. , 2. ],
#        [1. , 0.5]])
```

Row `i`, column `j` holds `prices[i] * rates[j]`.

---

## Practice: a price table

A shop sells several products and ships to several countries, each with its
own tax rate. Write `price_table(prices, rates)`: `prices` is a 1-D array
(one price per product), `rates` a 1-D array (one tax rate per country).
Return the 2-D array whose row `i`, column `j` is
`prices[i] * (1 + rates[j])`: one row per product, one column per country.
No loop or comprehension. For example,
`price_table(np.array([10.0, 20.0]), np.array([0.2, 0.1]))` returns
`[[12., 11.], [24., 22.]]`.

```mlarena:exercise id={{pfz-10-numpy}} key=price-table
```

---

## Practice: predict the shape

Without running it, what does this code print?

```python
import numpy as np

print((np.ones((3, 1)) + np.ones(4)).shape)
```

```mlarena:exercise id={{pfz-10-numpy}} key=broadcast-shape
```

---

## All pairwise differences

The same trick computes every difference between the values of one array:
one copy as a column, one as a row.

```python
times = np.array([9.0, 9.5, 11.0])     # arrival times, in hours
gaps = times[:, np.newaxis] - times[np.newaxis, :]
# array([[ 0. , -0.5, -2. ],
#        [ 0.5,  0. , -1.5],
#        [ 2. ,  1.5,  0. ]])
np.abs(gaps)                           # gap between every pair
```

Shapes: `(3, 1) - (1, 3)` gives `(3, 3)`. With points in 2-D (shape
`(n, 2)`), the same idea with `[:, np.newaxis, :]` and `[np.newaxis, :, :]`
gives an `(n, n, 2)` array of coordinate differences.

---

## Check yourself

1. Can an array of shape `(5, 3)` be added to one of shape `(5,)`? To one
   of shape `(5, 1)`?
2. What is the shape of `np.arange(4)[:, np.newaxis] * np.arange(3)`?
3. Why is broadcasting better than two nested loops?

<details>
<summary>Answers</summary>

1. `(5,)`: no, aligned on the right 3 and 5 differ. `(5, 1)`: yes, the
   column is stretched over the 3 columns, result `(5, 3)`.
2. `(4, 3)`: a column of 4 times a row of 3.
3. It is shorter, reads like the formula, and runs in compiled code, many
   times faster on large arrays.

</details>
