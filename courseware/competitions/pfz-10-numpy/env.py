"""Python from Zero — Module 10 (NumPy): the module's exercise_v1 set.

Practice exercises (points=0) are embedded in the four content lessons of
content/python-from-zero/pfz-10-numpy/, right after the concept they practise;
the scored check (`normalize`, `mask-above`, `zscore`, `pairwise-distances`,
`moving-sum`, docs/plan_python_course.md row 10) is embedded in check.md.

Arrays cross the grader ⇄ runner socket both ways (exercisekit.codec): a check
builds its inputs as ndarrays grader-side, and the student's ndarray comes back
as a real ndarray. Comparisons use `numpy.testing` inside `_expect_array`, which
turns a numpy AssertionError into a message that names the input and the
expected array. The "no loop" exercises call `forbid` first.
"""
from __future__ import annotations

import numpy as np

from exercisekit import Exercise, forbid

NO_LOOP = ("For", "While", "ListComp", "GeneratorExp")


def _fmt(value) -> str:
    """A short, readable form of an array (or of whatever came back)."""
    if isinstance(value, np.ndarray):
        text = np.array2string(value, precision=4, separator=", ", suppress_small=True)
        return " ".join(text.split())
    return repr(value)[:200]


def _expect_array(student, got, expected, what: str, dtype_kind: str | None = None) -> None:
    """`got` must be an ndarray with `expected`'s shape and (close) values;
    NaN positions must match. `what` names the input in the message."""
    expected = np.asarray(expected)
    assert isinstance(got, np.ndarray), (
        f"{what}: return a NumPy array, got {student.typename(got)} {_fmt(got)}"
    )
    assert got.shape == expected.shape, (
        f"{what}: expected an array of shape {expected.shape}, got shape {got.shape}: {_fmt(got)}"
    )
    if dtype_kind is not None:
        assert got.dtype.kind == dtype_kind, (
            f"{what}: expected a float array, got dtype {got.dtype}"
        )
    try:
        np.testing.assert_allclose(got.astype(float), expected.astype(float),
                                   rtol=1e-7, atol=1e-9, equal_nan=True)
    except (AssertionError, TypeError, ValueError):
        raise AssertionError(f"{what}: expected {_fmt(expected)}, got {_fmt(got)}") from None


# =========================================================================== #
#  Practice — lesson "Arrays and dtypes"
# =========================================================================== #

# --------------------------------------------------------------------------- #
# P1. Predict: shape and size (kind text)
# --------------------------------------------------------------------------- #

def check_array_shape(answer: str):
    compact = "".join(answer.split()).strip("'\"")
    assert compact == "(3,4)12", (
        "arange(12) holds 12 values; reshape(3, 4) arranges them in 3 rows of 4: "
        "print shows the shape (3, 4), then the size 12"
    )


# --------------------------------------------------------------------------- #
# P2. A float array of prices
# --------------------------------------------------------------------------- #

PRICE_ARRAY_STARTER = """\
import numpy as np


def price_array(prices):
    # prices: a list of numbers, e.g. [3, 5, 2]
    # Return a NumPy array of dtype float64 holding the same values.
    ...
"""

PRICE_ARRAY_SOLUTION = """\
import numpy as np


def price_array(prices):
    return np.array(prices, dtype=float)
"""

PRICE_ARRAY_WRONG = [
    # dtype inferred: a list of ints gives an int array
    "import numpy as np\n\n\ndef price_array(prices):\n    return np.array(prices)\n",
    # returns the list unchanged
    "def price_array(prices):\n    return prices\n",
]


def check_price_array(student):
    price_array = student.function("price_array")
    got = price_array([2.5, 4.0, 1.25])
    _expect_array(student, got, np.array([2.5, 4.0, 1.25]), "price_array([2.5, 4.0, 1.25])", "f")
    got = price_array([3, 5, 2])
    _expect_array(student, got, np.array([3.0, 5.0, 2.0]), "price_array([3, 5, 2])", "f")
    got = price_array([])
    _expect_array(student, got, np.array([], dtype=float), "price_array([])", "f")


# =========================================================================== #
#  Practice — lesson "Vectorised Arithmetic and Masks"
# =========================================================================== #

# --------------------------------------------------------------------------- #
# P3. Prices with VAT, without a loop
# --------------------------------------------------------------------------- #

WITH_VAT_STARTER = """\
import numpy as np


def with_vat(prices, rate):
    # prices: a NumPy array of prices before tax; rate: e.g. 0.2 for 20 %
    # Return the prices with tax, rounded to 2 decimals. No loop.
    ...
"""

WITH_VAT_SOLUTION = """\
import numpy as np


def with_vat(prices, rate):
    return np.round(prices * (1 + rate), 2)
"""

WITH_VAT_WRONG = [
    # the tax alone, not the price with tax
    "import numpy as np\n\n\ndef with_vat(prices, rate):\n    return np.round(prices * rate, 2)\n",
    # a loop in a comprehension
    "import numpy as np\n\n\ndef with_vat(prices, rate):\n"
    "    return np.array([round(p * (1 + rate), 2) for p in prices])\n",
    # not rounded
    "import numpy as np\n\n\ndef with_vat(prices, rate):\n    return prices * (1 + rate)\n",
]


def check_with_vat(student):
    forbid(student.code, *NO_LOOP)
    with_vat = student.function("with_vat")
    prices = np.array([10.0, 2.5, 99.99])
    _expect_array(student, with_vat(prices, 0.2), np.array([12.0, 3.0, 119.99]),
                  "with_vat([10.0, 2.5, 99.99], 0.2)")
    prices = np.array([1.99, 0.1])
    _expect_array(student, with_vat(prices, 0.055), np.array([2.1, 0.11]),
                  "with_vat([1.99, 0.1], 0.055)")
    _expect_array(student, with_vat(np.array([7.0]), 0.0), np.array([7.0]),
                  "with_vat([7.0], 0.0)")


# --------------------------------------------------------------------------- #
# P4. Count with a mask
# --------------------------------------------------------------------------- #

COUNT_BELOW_STARTER = """\
import numpy as np


def count_below(temps, limit):
    # temps: a NumPy array of temperatures
    # Return how many values are strictly below limit, as an int.
    ...
"""

COUNT_BELOW_SOLUTION = """\
import numpy as np


def count_below(temps, limit):
    return int((temps < limit).sum())
"""

COUNT_BELOW_WRONG = [
    # <= counts the values equal to the limit too
    "import numpy as np\n\n\ndef count_below(temps, limit):\n    return int((temps <= limit).sum())\n",
    # sums the selected values instead of counting them
    "import numpy as np\n\n\ndef count_below(temps, limit):\n    return int(temps[temps < limit].sum())\n",
]


def check_count_below(student):
    count_below = student.function("count_below")
    temps = np.array([3.5, -1.0, 0.0, 12.0, -4.5, 0.0])
    got = count_below(temps, 0.0)
    assert got == 2, f"count_below([3.5, -1.0, 0.0, 12.0, -4.5, 0.0], 0.0): expected 2, got {got!r}"
    got = count_below(np.array([18, 21, 25, 30]), 26)
    assert got == 3, f"count_below([18, 21, 25, 30], 26): expected 3, got {got!r}"
    got = count_below(np.array([5.0, 6.0]), 1.0)
    assert got == 0, f"count_below([5.0, 6.0], 1.0): expected 0, got {got!r}"


# =========================================================================== #
#  Practice — lesson "Broadcasting"
# =========================================================================== #

# --------------------------------------------------------------------------- #
# P5. A price table by broadcasting
# --------------------------------------------------------------------------- #

PRICE_TABLE_STARTER = """\
import numpy as np


def price_table(prices, rates):
    # prices: 1-D array (one price per product)
    # rates: 1-D array (one tax rate per country)
    # Return a 2-D array: row i = product i, column j = country j,
    # value = prices[i] * (1 + rates[j]). No loop.
    ...
"""

PRICE_TABLE_SOLUTION = """\
import numpy as np


def price_table(prices, rates):
    return prices[:, np.newaxis] * (1 + rates)
"""

PRICE_TABLE_WRONG = [
    # rows and columns swapped
    "import numpy as np\n\n\ndef price_table(prices, rates):\n"
    "    return prices * (1 + rates[:, np.newaxis])\n",
    # a nested comprehension
    "import numpy as np\n\n\ndef price_table(prices, rates):\n"
    "    return np.array([[p * (1 + r) for r in rates] for p in prices])\n",
]


def check_price_table(student):
    forbid(student.code, *NO_LOOP)
    price_table = student.function("price_table")
    prices = np.array([10.0, 20.0, 5.0])
    rates = np.array([0.2, 0.1])
    _expect_array(student, price_table(prices, rates),
                  np.array([[12.0, 11.0], [24.0, 22.0], [6.0, 5.5]]),
                  "price_table([10.0, 20.0, 5.0], [0.2, 0.1])")
    _expect_array(student, price_table(np.array([4.0, 8.0]), np.array([0.0, 0.5, 1.0])),
                  np.array([[4.0, 6.0, 8.0], [8.0, 12.0, 16.0]]),
                  "price_table([4.0, 8.0], [0.0, 0.5, 1.0])")
    _expect_array(student, price_table(np.array([3.0]), np.array([0.25])),
                  np.array([[3.75]]), "price_table([3.0], [0.25])")


# --------------------------------------------------------------------------- #
# P6. Predict: the shape after broadcasting (kind text)
# --------------------------------------------------------------------------- #

def check_broadcast_shape(answer: str):
    compact = "".join(answer.split()).strip("'\"")
    assert compact == "(3,4)", (
        "(3, 1) and (4,) line up from the right: (3, 1) with (1, 4); each size 1 "
        "stretches, so the result has shape (3, 4)"
    )


# =========================================================================== #
#  Practice — lesson "Aggregation"
# =========================================================================== #

# --------------------------------------------------------------------------- #
# P7. Totals per store (axis)
# --------------------------------------------------------------------------- #

STORE_TOTALS_STARTER = """\
import numpy as np


def store_totals(sales):
    # sales: 2-D array, one row per day, one column per store
    # Return the total sales of each store (one value per column).
    ...
"""

STORE_TOTALS_SOLUTION = """\
import numpy as np


def store_totals(sales):
    return sales.sum(axis=0)
"""

STORE_TOTALS_WRONG = [
    # one value per day
    "import numpy as np\n\n\ndef store_totals(sales):\n    return sales.sum(axis=1)\n",
    # the grand total
    "import numpy as np\n\n\ndef store_totals(sales):\n    return sales.sum()\n",
]


def check_store_totals(student):
    store_totals = student.function("store_totals")
    sales = np.array([[120, 80, 45], [100, 95, 60]])
    _expect_array(student, store_totals(sales), np.array([220, 175, 105]),
                  "store_totals([[120, 80, 45], [100, 95, 60]])")
    sales = np.array([[1.5, 2.0], [3.0, 0.5], [2.5, 1.0], [0.0, 4.0]])
    _expect_array(student, store_totals(sales), np.array([7.0, 7.5]),
                  "store_totals of a 4-day, 2-store table")
    _expect_array(student, store_totals(np.array([[9, 8, 7, 6]])), np.array([9, 8, 7, 6]),
                  "store_totals([[9, 8, 7, 6]]) (a single day)")


# --------------------------------------------------------------------------- #
# P8. Choose the axis (kind choice)
# --------------------------------------------------------------------------- #

AXIS_CHOICES = [
    "temps.max(axis=0)",
    "temps.max(axis=1)",
    "temps.max()",
    "temps.max(axis=2)",
]


def check_axis_choice(answer: str):
    assert answer == "temps.max(axis=1)", (
        "axis=1 runs along each row (the 24 hours of one day) and leaves one value per "
        "day: 7 values. axis=0 would give one value per hour (24 values)."
    )


# =========================================================================== #
#  Scored check (check.md)
# =========================================================================== #

# --------------------------------------------------------------------------- #
# 1. normalize: min-max scaling
# --------------------------------------------------------------------------- #

NORMALIZE_STARTER = """\
import numpy as np


def normalize(x):
    # x: a 1-D NumPy array of numbers
    # Return (x - min) / (max - min): the smallest value becomes 0.0,
    # the largest 1.0. If all values are equal, return an array of zeros.
    ...
"""

NORMALIZE_SOLUTION = """\
import numpy as np


def normalize(x):
    low, high = x.min(), x.max()
    if high == low:
        return np.zeros(len(x))
    return (x - low) / (high - low)
"""

NORMALIZE_WRONG = [
    # divides by the maximum only
    "import numpy as np\n\n\ndef normalize(x):\n    return x / x.max()\n",
    # no special case: 0 / 0 gives nan for a constant array
    "import numpy as np\n\n\ndef normalize(x):\n    return (x - x.min()) / (x.max() - x.min())\n",
    # subtracts the mean instead of the minimum
    "import numpy as np\n\n\ndef normalize(x):\n    low, high = x.min(), x.max()\n"
    "    if high == low:\n        return np.zeros(len(x))\n    return (x - x.mean()) / (high - low)\n",
]


def check_normalize(student):
    normalize = student.function("normalize")
    _expect_array(student, normalize(np.array([10.0, 20.0, 15.0, 30.0])),
                  np.array([0.0, 0.5, 0.25, 1.0]), "normalize([10.0, 20.0, 15.0, 30.0])")
    _expect_array(student, normalize(np.array([-5, 0, 5])), np.array([0.0, 0.5, 1.0]),
                  "normalize([-5, 0, 5])")
    _expect_array(student, normalize(np.array([4.0, 4.0, 4.0])), np.array([0.0, 0.0, 0.0]),
                  "normalize([4.0, 4.0, 4.0]) (all values equal)")


# --------------------------------------------------------------------------- #
# 2. mask-above: invalid readings become NaN
# --------------------------------------------------------------------------- #

MASK_ABOVE_STARTER = """\
import numpy as np


def mask_above(readings, limit):
    # readings: a 1-D NumPy array (ints or floats)
    # Return a float copy where every value strictly above limit
    # is replaced by np.nan. Values equal to limit are kept.
    ...
"""

MASK_ABOVE_SOLUTION = """\
import numpy as np


def mask_above(readings, limit):
    out = readings.astype(float)
    out[out > limit] = np.nan
    return out
"""

MASK_ABOVE_WRONG = [
    # >= also removes the values equal to the limit
    "import numpy as np\n\n\ndef mask_above(readings, limit):\n    out = readings.astype(float)\n"
    "    out[out >= limit] = np.nan\n    return out\n",
    # in place on the input: an int array cannot hold nan (ValueError)
    "import numpy as np\n\n\ndef mask_above(readings, limit):\n"
    "    readings[readings > limit] = np.nan\n    return readings\n",
    # keeps only the valid values (shorter array)
    "import numpy as np\n\n\ndef mask_above(readings, limit):\n"
    "    return readings[readings <= limit].astype(float)\n",
]


def check_mask_above(student):
    mask_above = student.function("mask_above")
    nan = np.nan
    _expect_array(student, mask_above(np.array([21.5, 99.0, 22.0, 150.0]), 50.0),
                  np.array([21.5, nan, 22.0, nan]), "mask_above([21.5, 99.0, 22.0, 150.0], 50.0)", "f")
    _expect_array(student, mask_above(np.array([3, 7, 5, 9]), 5),
                  np.array([3.0, nan, 5.0, nan]), "mask_above([3, 7, 5, 9], 5) (an int array)", "f")
    _expect_array(student, mask_above(np.array([1.0, 2.0]), 10.0), np.array([1.0, 2.0]),
                  "mask_above([1.0, 2.0], 10.0) (nothing above the limit)", "f")


# --------------------------------------------------------------------------- #
# 3. zscore: standardise each column, no loop
# --------------------------------------------------------------------------- #

ZSCORE_STARTER = """\
import numpy as np


def zscore(table):
    # table: 2-D array, one row per student, one column per subject
    # Return an array of the same shape where each column is standardised:
    # (value - column mean) / column standard deviation (np.std).
    # No loop.
    ...
"""

ZSCORE_SOLUTION = """\
import numpy as np


def zscore(table):
    return (table - table.mean(axis=0)) / table.std(axis=0)
"""

ZSCORE_WRONG = [
    # one mean and one std for the whole table
    "import numpy as np\n\n\ndef zscore(table):\n    return (table - table.mean()) / table.std()\n",
    # sample standard deviation (ddof=1)
    "import numpy as np\n\n\ndef zscore(table):\n"
    "    return (table - table.mean(axis=0)) / table.std(axis=0, ddof=1)\n",
    # a loop over the columns
    "import numpy as np\n\n\ndef zscore(table):\n    out = np.empty(table.shape)\n"
    "    for j in range(table.shape[1]):\n        col = table[:, j]\n"
    "        out[:, j] = (col - col.mean()) / col.std()\n    return out\n",
]


def _zscore(t):
    t = np.asarray(t, dtype=float)
    return (t - t.mean(axis=0)) / t.std(axis=0)


def check_zscore(student):
    forbid(student.code, *NO_LOOP)
    zscore = student.function("zscore")
    grades = np.array([[12.0, 15.0], [8.0, 15.5], [16.0, 9.5], [12.0, 12.0]])
    _expect_array(student, zscore(grades), _zscore(grades),
                  "zscore([[12, 15], [8, 15.5], [16, 9.5], [12, 12]])")
    table = np.array([[1, 100, -3], [3, 300, 0], [5, 200, 3]])
    _expect_array(student, zscore(table), _zscore(table),
                  "zscore([[1, 100, -3], [3, 300, 0], [5, 200, 3]])")
    single = np.array([[2.0], [4.0]])
    _expect_array(student, zscore(single), np.array([[-1.0], [1.0]]),
                  "zscore([[2.0], [4.0]]) (a single column)")


# --------------------------------------------------------------------------- #
# 4. pairwise-distances: broadcasting in 3 dimensions (2 points)
# --------------------------------------------------------------------------- #

PAIRWISE_STARTER = """\
import numpy as np


def pairwise_distances(points):
    # points: 2-D array of shape (n, d), one point per row
    # Return the (n, n) array whose [i, j] entry is the Euclidean
    # distance between point i and point j. No loop: broadcasting.
    ...
"""

PAIRWISE_SOLUTION = """\
import numpy as np


def pairwise_distances(points):
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    return np.sqrt((diff ** 2).sum(axis=2))
"""

PAIRWISE_WRONG = [
    # squared distances: the square root is missing
    "import numpy as np\n\n\ndef pairwise_distances(points):\n"
    "    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]\n"
    "    return (diff ** 2).sum(axis=2)\n",
    # Manhattan distance (sum of absolute differences)
    "import numpy as np\n\n\ndef pairwise_distances(points):\n"
    "    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]\n"
    "    return np.abs(diff).sum(axis=2)\n",
    # two nested loops
    "import numpy as np\n\n\ndef pairwise_distances(points):\n    n = len(points)\n"
    "    out = np.zeros((n, n))\n    for i in range(n):\n        for j in range(n):\n"
    "            out[i, j] = np.sqrt(((points[i] - points[j]) ** 2).sum())\n    return out\n",
]


def _pairwise(p):
    p = np.asarray(p, dtype=float)
    return np.sqrt(((p[:, None, :] - p[None, :, :]) ** 2).sum(axis=2))


def check_pairwise(student):
    forbid(student.code, *NO_LOOP)
    pairwise_distances = student.function("pairwise_distances")
    pts = np.array([[0.0, 0.0], [3.0, 4.0], [6.0, 0.0]])
    _expect_array(student, pairwise_distances(pts),
                  np.array([[0.0, 5.0, 6.0], [5.0, 0.0, 5.0], [6.0, 5.0, 0.0]]),
                  "pairwise_distances([[0, 0], [3, 4], [6, 0]])")
    pts3 = np.array([[1.0, 2.0, 2.0], [0.0, 0.0, 0.0], [-1.0, 0.5, 3.0], [2.0, 2.0, 2.0]])
    _expect_array(student, pairwise_distances(pts3), _pairwise(pts3),
                  "pairwise_distances of 4 points in 3-D")
    _expect_array(student, pairwise_distances(np.array([[7.0, -1.0]])), np.array([[0.0]]),
                  "pairwise_distances([[7.0, -1.0]]) (a single point)")


# --------------------------------------------------------------------------- #
# 5. moving-sum: window sums with cumsum, no loop (2 points)
# --------------------------------------------------------------------------- #

MOVING_SUM_STARTER = """\
import numpy as np


def moving_sum(x, k):
    # x: a 1-D NumPy array; k: the window size (1 <= k <= len(x))
    # Return the sums of every window of k consecutive values:
    # result[i] = x[i] + x[i+1] + ... + x[i+k-1], len(x) - k + 1 values.
    # No loop: use np.cumsum.
    ...
"""

MOVING_SUM_SOLUTION = """\
import numpy as np


def moving_sum(x, k):
    totals = np.cumsum(np.concatenate(([0], x)))
    return totals[k:] - totals[:-k]
"""

MOVING_SUM_WRONG = [
    # no leading 0: the first window is lost
    "import numpy as np\n\n\ndef moving_sum(x, k):\n    totals = np.cumsum(x)\n"
    "    return totals[k:] - totals[:-k]\n",
    # running totals from the start, not window sums
    "import numpy as np\n\n\ndef moving_sum(x, k):\n    return np.cumsum(x)[k - 1:]\n",
    # a loop
    "import numpy as np\n\n\ndef moving_sum(x, k):\n    out = []\n"
    "    for i in range(len(x) - k + 1):\n        out.append(x[i:i + k].sum())\n"
    "    return np.array(out)\n",
]


def check_moving_sum(student):
    forbid(student.code, *NO_LOOP)
    moving_sum = student.function("moving_sum")
    _expect_array(student, moving_sum(np.array([3, 1, 4, 1, 5, 9]), 3), np.array([8, 6, 10, 15]),
                  "moving_sum([3, 1, 4, 1, 5, 9], 3)")
    x = np.array([2.5, 0.5, 1.0, 4.0])
    _expect_array(student, moving_sum(x, 2), np.array([3.0, 1.5, 5.0]),
                  "moving_sum([2.5, 0.5, 1.0, 4.0], 2)")
    _expect_array(student, moving_sum(x, 1), x, "moving_sum([2.5, 0.5, 1.0, 4.0], 1) (k = 1)")
    _expect_array(student, moving_sum(x, 4), np.array([8.0]),
                  "moving_sum([2.5, 0.5, 1.0, 4.0], 4) (one window: k = len(x))")


class Env:
    def __init__(self):
        pass

    def exercises(self):
        return [
            # -- practice: Arrays and dtypes --
            Exercise(
                key="array-shape", kind="text", points=0,
                title="Predict: the shape and size of a reshaped array",
                check=check_array_shape, solution="(3, 4) 12",
                wrong=["(4, 3) 12", "(3, 4) 7", "12 (3, 4)"],
            ),
            Exercise(
                key="price-array", title="A float array of prices", points=0,
                starter=PRICE_ARRAY_STARTER,
                examples=["price_array([3, 5, 2])  # array([3., 5., 2.])"],
                check=check_price_array, solution=PRICE_ARRAY_SOLUTION, wrong=PRICE_ARRAY_WRONG,
            ),
            # -- practice: Vectorised Arithmetic and Masks --
            Exercise(
                key="with-vat", title="Prices with tax, without a loop", points=0,
                starter=WITH_VAT_STARTER,
                examples=["with_vat(np.array([10.0, 2.5]), 0.2)  # array([12., 3.])"],
                check=check_with_vat, solution=WITH_VAT_SOLUTION, wrong=WITH_VAT_WRONG,
            ),
            Exercise(
                key="count-below", title="Count the values below a limit", points=0,
                starter=COUNT_BELOW_STARTER,
                examples=["count_below(np.array([18, 21, 25, 30]), 26) == 3"],
                check=check_count_below, solution=COUNT_BELOW_SOLUTION, wrong=COUNT_BELOW_WRONG,
            ),
            # -- practice: Broadcasting --
            Exercise(
                key="price-table", title="A price table by broadcasting", points=0,
                starter=PRICE_TABLE_STARTER,
                examples=["price_table(np.array([10.0, 20.0]), np.array([0.2, 0.1]))"
                          "  # [[12., 11.], [24., 22.]]"],
                check=check_price_table, solution=PRICE_TABLE_SOLUTION, wrong=PRICE_TABLE_WRONG,
            ),
            Exercise(
                key="broadcast-shape", kind="text", points=0,
                title="Predict: the shape after broadcasting",
                check=check_broadcast_shape, solution="(3, 4)",
                wrong=["(3, 1)", "(4, 3)", "(3, 1, 4)"],
            ),
            # -- practice: Aggregation --
            Exercise(
                key="store-totals", title="Total sales per store", points=0,
                starter=STORE_TOTALS_STARTER,
                examples=["store_totals(np.array([[120, 80], [100, 95]]))  # array([220, 175])"],
                check=check_store_totals, solution=STORE_TOTALS_SOLUTION, wrong=STORE_TOTALS_WRONG,
            ),
            Exercise(
                key="axis-choice", kind="choice", points=0,
                title="Which call gives the maximum temperature of each day?",
                choices=AXIS_CHOICES, check=check_axis_choice,
                solution="temps.max(axis=1)", wrong=["temps.max(axis=0)", "temps.max()"],
            ),
            # -- scored check --
            Exercise(
                key="normalize", title="Min-max normalisation", points=1,
                starter=NORMALIZE_STARTER,
                examples=["normalize(np.array([10.0, 20.0, 15.0, 30.0]))  # array([0., 0.5, 0.25, 1.])"],
                check=check_normalize, solution=NORMALIZE_SOLUTION, wrong=NORMALIZE_WRONG,
            ),
            Exercise(
                key="mask-above", title="Replace readings above a limit by NaN", points=1,
                starter=MASK_ABOVE_STARTER,
                examples=["mask_above(np.array([21.5, 99.0, 22.0]), 50.0)  # array([21.5, nan, 22.])"],
                check=check_mask_above, solution=MASK_ABOVE_SOLUTION, wrong=MASK_ABOVE_WRONG,
            ),
            Exercise(
                key="zscore", title="Standardise each column, without a loop", points=1,
                starter=ZSCORE_STARTER,
                examples=["zscore(np.array([[2.0], [4.0]]))  # array([[-1.], [1.]])"],
                check=check_zscore, solution=ZSCORE_SOLUTION, wrong=ZSCORE_WRONG,
            ),
            Exercise(
                key="pairwise-distances", title="All pairwise distances by broadcasting", points=2,
                starter=PAIRWISE_STARTER,
                examples=["pairwise_distances(np.array([[0.0, 0.0], [3.0, 4.0]]))"
                          "  # [[0., 5.], [5., 0.]]"],
                check=check_pairwise, solution=PAIRWISE_SOLUTION, wrong=PAIRWISE_WRONG,
            ),
            Exercise(
                key="moving-sum", title="Moving sums with cumsum", points=2,
                starter=MOVING_SUM_STARTER,
                examples=["moving_sum(np.array([3, 1, 4, 1, 5, 9]), 3)  # array([8, 6, 10, 15])"],
                check=check_moving_sum, solution=MOVING_SUM_SOLUTION, wrong=MOVING_SUM_WRONG,
            ),
        ]
