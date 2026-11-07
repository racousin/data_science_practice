# Vectorised Arithmetic and Masks

With lists, every calculation on many values needs a loop. With arrays, one
expression works on all the elements at once: this is **vectorised** code.
This lesson covers arithmetic on arrays, comparisons that produce boolean
arrays, and **masks** that select or replace values.

<!-- notes: 35 minutes. The key idea is "write the formula once, for the
whole array". Masks are the part students reuse most (and the source of the
classic `and` vs `&` error): run the error live. Mention that NaN only exists
for floats, which the scored mask-above exercise relies on. -->

---

## Arithmetic, element by element

An operator between an array and a number applies to every element. An
operator between two arrays of the same shape pairs the elements one by one.

```python
import numpy as np

prices = np.array([10.0, 2.5, 99.99])
prices * 1.2                 # array([ 12.   ,   3.   , 119.988])
prices - 1                   # array([ 9.  ,  1.5 , 98.99])

quantities = np.array([3, 10, 1])
prices * quantities          # array([30.  , 25.  , 99.99])
(prices * quantities).sum()  # 154.99   total of the basket
```

No loop, no index: the formula reads like the maths.

---

## Universal functions

NumPy functions such as `np.round`, `np.sqrt`, `np.abs`, `np.exp` and
`np.log` also work element by element. They are called **ufuncs** (universal
functions).

```python
np.round(prices * 1.2, 2)            # array([ 12.  ,   3.  , 119.99])
np.sqrt(np.array([4, 9, 16]))        # array([2., 3., 4.])
np.abs(np.array([-3, 0, 2]))         # array([3, 0, 2])
```

Python's own `round(x, 2)` and `math.sqrt(x)` take one number; on an array,
use the NumPy versions.

---

## Practice: prices with tax, without a loop

Write `with_vat(prices, rate)`: `prices` is a NumPy array of prices before
tax, `rate` the tax rate (`0.2` for 20 %). Return the prices **with** tax,
rounded to 2 decimals, as an array, without any loop or comprehension. For
example, `with_vat(np.array([10.0, 2.5]), 0.2)` returns
`array([12., 3.])`.

```mlarena:exercise id={{pfz-10-numpy}} key=with-vat
```

---

## Comparisons give boolean arrays

A comparison is also applied element by element. The result is an array of
`True` / `False`, one per element:

```python
temps = np.array([3.5, -1.0, 0.0, 12.0, -4.5])
temps < 0            # array([False,  True, False, False,  True])
```

Because `True` counts as 1 and `False` as 0, summing a boolean array
**counts** the `True` values, and its mean is a proportion:

```python
(temps < 0).sum()    # 2      two readings below zero
(temps < 0).mean()   # 0.4    40 % of the readings
```

---

## Masks: select with a boolean array

A boolean array inside the brackets keeps the elements where it is `True`.
Used this way it is called a **mask**.

```python
temps[temps < 0]                     # array([-1. , -4.5])
temps[(temps > 0) & (temps < 10)]    # array([3.5])
temps[(temps < -2) | (temps > 10)]   # array([12. , -4.5])
temps[~(temps < 0)]                  # not below zero
```

Combine conditions with `&` (and), `|` (or) and `~` (not), and put each
condition in parentheses. The words `and` / `or` do not work on arrays:
`temps > 0 and temps < 10` raises *ValueError: The truth value of an array
... is ambiguous*.

---

## Masks: replace values

A mask on the left of `=` replaces the selected elements:

```python
readings = np.array([21.5, 99.0, 22.0])
readings[readings > 50] = 0.0        # array([21.5,  0. , 22. ])
```

`np.where(condition, a, b)` builds a new array instead, taking `a` where the
condition holds and `b` elsewhere:

```python
np.where(temps < 0, 0.0, temps)      # negative readings set to 0
```

A missing value is written `np.nan` ("not a number"). It is a float: you can
store it in a float array, not in an int array. `np.isnan(a)` is the mask of
the missing values.

---

## Practice: count with a mask

Write `count_below(temps, limit)`: it returns how many values of the array
`temps` are **strictly below** `limit`, as an `int`. A value equal to
`limit` does not count. For example,
`count_below(np.array([18, 21, 25, 30]), 26)` returns `3`.

```mlarena:exercise id={{pfz-10-numpy}} key=count-below
```

---

## Check yourself

1. What does `np.array([1, 2, 3]) * np.array([4, 5, 6])` return?
2. Why does `a[a > 0 and a < 5]` fail, and how do you write it?
3. How do you compute the share of the values of `a` that are positive?

<details>
<summary>Answers</summary>

1. `array([ 4, 10, 18])`: the elements are multiplied pair by pair.
2. `and` needs a single True / False, not an array:
   `a[(a > 0) & (a < 5)]`.
3. `(a > 0).mean()`: the mean of a boolean array is the share of `True`.

</details>
