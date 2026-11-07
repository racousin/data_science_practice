# Check — Module 3

Six exercises on functions. Each is worth 1 point, except the BMI category
(2 points): 7 points in all. This time you write most functions from
scratch: the editor gives only the `def` line. Press Check as often as you
like; a solved exercise stays solved. The module counts as validated at
**70 %**, that is 5 points out of 7.

<!-- notes: 60 minutes. Expected sticking points: bmi_category (validate
first, then strict < at each boundary), min_max_mean (return a tuple, in
the stated order), apply_discount (pct is a percentage, not a fraction),
the mutable default (None, then a new list inside). -->

## 1. Clamp a value

Write `clamp(value, low, high)`: it returns `low` when `value` is below
`low`, `high` when `value` is above `high`, and `value` itself otherwise.
You may assume `low <= high`. For example `clamp(15, 0, 10)` gives `10`,
`clamp(-3, 0, 10)` gives `0` and `clamp(5, 0, 10)` gives `5`.

```mlarena:exercise id={{pfz-03-functions}} key=clamp
```

## 2. BMI category (2 points)

Write `bmi_category(weight_kg, height_m)`. It first checks its input: when
the weight or the height is 0 or negative, it raises a `ValueError`.
Otherwise it computes the body-mass index, weight divided by the square of
the height, and returns:

| BMI | Result |
|---|---|
| below 18.5 | `"underweight"` |
| 18.5 to below 25 | `"normal"` |
| 25 to below 30 | `"overweight"` |
| 30 and above | `"obese"` |

For example `bmi_category(70, 1.75)` gives `"normal"` (BMI 22.9), a BMI of
exactly 25 is `"overweight"`, and `bmi_category(70, 0)` raises `ValueError`.

```mlarena:exercise id={{pfz-03-functions}} key=bmi-category
```

## 3. Smallest, largest and mean

Write `min_max_mean(values)`, where `values` is a list of at least one
number. It returns three values, in this order: the smallest, the largest,
and the mean (the sum divided by the count). For example
`min_max_mean([3, 1, 4, 1, 5])` gives `(1, 5, 2.8)`.

```mlarena:exercise id={{pfz-03-functions}} key=min-max-mean
```

## 4. A discount with a default

Write `apply_discount(price, pct=10)`: it returns the price reduced by `pct`
percent, rounded to 2 decimals. Without a second argument the discount is
10 %. For example `apply_discount(50)` gives `45.0`,
`apply_discount(80, 25)` gives `60.0`, and `apply_discount(19.99)` gives
`17.99`.

```mlarena:exercise id={{pfz-03-functions}} key=apply-discount
```

## 5. Fix the bug: a shared default list

`add_item(item, basket)` adds an item to a shopping basket (a list) and
returns the basket; called without a basket, it should start a new, empty
one. The code in the editor has a bug: `add_item("apple")` gives
`["apple"]`, but a following `add_item("pear")` gives `["apple", "pear"]`
instead of `["pear"]`. Fix it, so that `add_item("milk", ["bread"])` still
gives `["bread", "milk"]`.

```mlarena:exercise id={{pfz-03-functions}} key=fix-mutable-default
```

## 6. Read the code

Without running it, what does the last line show? Write the two values
separated by a space.

```python
count = 10

def bump(count):
    count = count + 1
    return count

result = bump(count)
print(count, result)
```

```mlarena:exercise id={{pfz-03-functions}} key=predict-scope
```
