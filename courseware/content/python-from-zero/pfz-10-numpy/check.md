# Check — Module 10

Five exercises on NumPy arrays. Each is worth 1 point, except
`pairwise_distances` and `moving_sum`, worth 2 each (7 points in all). Write
your code under the exercise and press **Check** as often as you like:
hidden tests run it on several arrays, including cases not shown here. The
module is validated at **70 %** of the points.

Every function receives NumPy arrays and must **return a NumPy array**. Each
starter already imports NumPy as `np`.

<!-- notes: About 60 minutes. Exercises 3 to 5 refuse loops and
comprehensions: the check reads the code and fails on any `for`, `while` or
comprehension, so the only way is vectorised code. The most frequent fails:
normalize without the "all equal" case (0 / 0 gives nan), mask-above done in
place on an int array (ValueError: an int array cannot hold nan), zscore with
the whole-table mean instead of axis=0, pairwise distances without the square
root, moving_sum without the leading 0 (one window short). -->

---

## 1. Min-max normalisation

Write `normalize(x)`. `x` is a 1-D array of numbers. Return
`(x - min) / (max - min)`, where `min` and `max` are the smallest and largest
values of `x`: the smallest value becomes `0.0`, the largest `1.0`, the
others fall in between. If all the values are equal, `max - min` is 0:
return an array of zeros of the same length instead.

Example: `normalize(np.array([10.0, 20.0, 15.0, 30.0]))` returns
`array([0., 0.5, 0.25, 1.])`.

```mlarena:exercise id={{pfz-10-numpy}} key=normalize
```

---

## 2. Replace readings above a limit

A sensor sometimes reports impossible values. Write
`mask_above(readings, limit)`: return a **float** copy of the 1-D array
`readings` in which every value **strictly above** `limit` is replaced by
`np.nan`. Values equal to the limit are kept. The input may be an array of
ints: convert first, since an int array cannot hold `np.nan`.

Example: `mask_above(np.array([21.5, 99.0, 22.0]), 50.0)` returns
`array([21.5, nan, 22.])`.

```mlarena:exercise id={{pfz-10-numpy}} key=mask-above
```

---

## 3. Standardise each column, without a loop

`table` is a 2-D array with one row per student and one column per subject.
Write `zscore(table)`, which returns an array of the same shape where each
**column** is standardised: from each value, subtract its column's mean, then
divide by its column's standard deviation (`np.std`, the default, which
divides by `n`). You can assume no column is constant. Do not use any loop or
comprehension.

Example: `zscore(np.array([[2.0], [4.0]]))` returns `array([[-1.], [1.]])`:
the column has mean 3 and standard deviation 1.

```mlarena:exercise id={{pfz-10-numpy}} key=zscore
```

---

## 4. All pairwise distances (2 points)

`points` is a 2-D array of shape `(n, d)`: `n` points, one per row, each
with `d` coordinates (2 for points on a map, 3 in space). Write
`pairwise_distances(points)`, which returns the `(n, n)` array whose entry
`[i, j]` is the Euclidean distance between point `i` and point `j`: the
square root of the sum of the squared coordinate differences. Use
broadcasting, without any loop or comprehension.

Example: for the points `(0, 0)` and `(3, 4)`,
`pairwise_distances(np.array([[0.0, 0.0], [3.0, 4.0]]))` returns
`array([[0., 5.], [5., 0.]])`.

```mlarena:exercise id={{pfz-10-numpy}} key=pairwise-distances
```

---

## 5. Moving sums with cumsum (2 points)

Write `moving_sum(x, k)`. `x` is a 1-D array and `k` a window size with
`1 <= k <= len(x)`. Return the sums of every window of `k` consecutive
values: `result[i] = x[i] + x[i+1] + ... + x[i+k-1]`, which makes
`len(x) - k + 1` values. Do not use any loop or comprehension: compute the
running totals with `np.cumsum` and subtract them.

Example: `moving_sum(np.array([3, 1, 4, 1, 5, 9]), 3)` returns
`array([ 8,  6, 10, 15])` (3+1+4, 1+4+1, 4+1+5, 1+5+9).

```mlarena:exercise id={{pfz-10-numpy}} key=moving-sum
```
