# Arrays and dtypes

NumPy is the library that every numerical tool in Python is built on. Its
central object, the **array**, stores many numbers of the same type in one
block of memory and computes on all of them at once. This lesson shows how to
create arrays, read their shape, and choose their type.

<!-- notes: 30 minutes. Students know lists well by now (module 4): build
every new idea as "what a list cannot do". NumPy is preinstalled in Colab and
in the exercise runner; locally it is `pip install numpy`. Common confusion:
the dtype names (int64, float64) and why a list of ints gives an int array. -->

---

## Why not a list?

A list can hold prices, but arithmetic on a list does not mean what you want:

```python
prices = [2.5, 4.0, 1.25]
prices * 2          # [2.5, 4.0, 1.25, 2.5, 4.0, 1.25]  (repeated)
```

An array applies the operation to **each element**:

```python
import numpy as np

prices = np.array([2.5, 4.0, 1.25])
prices * 2          # array([5. , 8. , 2.5])
```

`import numpy as np` is the universal convention: every NumPy function is
then written `np.something`. Arrays are also much faster than lists on large
data, because the loop runs in compiled code instead of in Python.

---

## Creating arrays

```python
np.array([3, 1, 4])        # from a list
np.zeros(5)                # array([0., 0., 0., 0., 0.])
np.ones(3)                 # array([1., 1., 1.])
np.arange(0, 10, 2)        # array([0, 2, 4, 6, 8])  like range
np.linspace(0, 1, 5)       # array([0.  , 0.25, 0.5 , 0.75, 1.  ])
```

`np.arange(start, stop, step)` works like `range`: the stop value is
excluded. `np.linspace(start, stop, n)` gives `n` evenly spaced values and
includes the stop value.

A list of lists becomes a **2-D array**, a table of rows and columns:

```python
sales = np.array([[120, 80, 45],
                  [100, 95, 60]])    # 2 days (rows), 3 stores (columns)
```

---

## Shape, size and reshape

Every array has a **shape**: a tuple with its length along each dimension.

```python
sales.shape     # (2, 3)   2 rows, 3 columns
sales.ndim      # 2        number of dimensions
sales.size      # 6        number of elements
```

`reshape` arranges the same values in a new shape; the number of elements
must stay the same.

```python
a = np.arange(6)            # array([0, 1, 2, 3, 4, 5])
a.reshape(2, 3)             # array([[0, 1, 2],
                            #        [3, 4, 5]])
```

The values fill the new shape row by row. `a.reshape(4, 2)` would fail:
6 values cannot fill 8 cells.

---

## Practice: predict the shape

Without running it, what does this code print? Type the printed line.

```python
import numpy as np

a = np.arange(12).reshape(3, 4)
print(a.shape, a.size)
```

```mlarena:exercise id={{pfz-10-numpy}} key=array-shape
```

---

## dtypes: one type for the whole array

All the elements of an array share one **dtype** (data type):

```python
np.array([3, 5, 2]).dtype        # dtype('int64')    whole numbers
np.array([3, 5, 2.5]).dtype      # dtype('float64')  decimals
np.array([True, False]).dtype    # dtype('bool')
```

When the values are mixed, NumPy picks a type that can hold them all: one
float among ints makes the whole array `float64`. You can also ask for a
dtype, or convert an array with `astype`:

```python
np.array([3, 5, 2], dtype=float)     # array([3., 5., 2.])
np.array([3.7, 5.2]).astype(int)     # array([3, 5])  (decimals cut off)
```

The dtype matters: an `int64` array cannot hold `3.5` (storing it there
cuts it to `3`) or a missing value (`np.nan`, which is a float: storing it
in an int array raises `ValueError`).

---

## Practice: a float array of prices

Write `price_array(prices)`: it takes a list of prices (ints, floats or a
mix) and returns a NumPy array of dtype `float64` with the same values. For
example `price_array([3, 5, 2])` returns `array([3., 5., 2.])`, an array of
floats even though the list holds ints. An empty list gives an empty float
array.

```mlarena:exercise id={{pfz-10-numpy}} key=price-array
```

---

## Indexing and slicing

A 1-D array is indexed like a list. A 2-D array takes **one index per
dimension**, separated by a comma: `[row, column]`.

```python
sales = np.array([[120, 80, 45],
                  [100, 95, 60]])
sales[0, 2]       # 45     day 0, store 2
sales[1]          # array([100,  95,  60])   the whole of day 1
sales[:, 0]       # array([120, 100])        store 0, every day
sales[:, 1:]      # stores 1 and 2, every day
```

A single element is a NumPy number. Typed alone in a notebook it displays
with its type, `np.int64(45)`, while `print(sales[0, 2])` shows just `45`.
It computes like a Python number; the comments in these lessons show the
plain value.

A slice of an array is a **view**: changing it changes the original. Use
`.copy()` when you need an independent array.

```python
first_day = sales[0].copy()
```

---

## Check yourself

1. What is the shape of `np.zeros((4, 2))`, and how many elements does it
   hold?
2. What is the dtype of `np.array([1, 2, 3]) / 2`?
3. How do you select the last column of a 2-D array `table`?

<details>
<summary>Answers</summary>

1. `(4, 2)`: 4 rows of 2 columns, 8 elements.
2. `float64`: the division `/` always gives floats (`[0.5, 1., 1.5]`).
3. `table[:, -1]`: every row, last column.

</details>
