# Check — Module 7

Six exercises on exceptions, debugging and tests. Each is worth 1 point, except
the last one, *Write the tests for ticket_price* (2 points): 7 points in all.
Press **Check** as often as you like: there is no penalty, and a solved
exercise stays solved. The module counts as validated at **70 %**, that is
5 points out of 7.

<!-- notes: 7 points in total, 5 needed. The last exercise is the one students
find new: point them back to "How your tests are graded" in Writing Tests. -->

---

## 1. safe_divide

Write `safe_divide(a, b)` that returns `a / b`, or `None` when `b` is `0`.
Use `try` / `except ZeroDivisionError` (the check requires a `try`).
Example: `safe_divide(10, 4)` is `2.5` and `safe_divide(7, 0)` is `None`.

```mlarena:exercise id={{pfz-07-errors-and-testing}} key=safe-divide
```

---

## 2. parse_int_or_none

Write `parse_int_or_none(text)` that returns the whole number written in
`text` as an `int`, or `None` if the text is not a whole number. Surrounding
spaces and a minus sign are allowed: `" -7 "` gives `-7`. Decimals such as
`"3.5"`, words and the empty string give `None`. Hint: `int()` raises a
`ValueError` on everything that is not a whole number.

```mlarena:exercise id={{pfz-07-errors-and-testing}} key=parse-int-or-none
```

---

## 3. A custom exception: OutOfStockError

Define your own exception `OutOfStockError` with the two-line recipe of the
lesson *Exceptions* (`class OutOfStockError(Exception):` and a body; the
starter already has it, `...` works as the body like `pass`). Then write `remove_from_stock(stock, item, quantity)`, where `stock` is a
dictionary `{item: quantity}`:

- if there are at least `quantity` units of `item`, subtract them and return
  the quantity left (taking everything is allowed and returns `0`);
- otherwise raise `OutOfStockError` with a message that names the item. An
  item missing from the dictionary counts as 0 units.

Example: `remove_from_stock({"apple": 5}, "apple", 3)` returns `2`.

```mlarena:exercise id={{pfz-07-errors-and-testing}} key=out-of-stock
```

---

## 4. Fix average_grade

The starter code of `average_grade(grades)` has two bugs. It must return the
mean of a list of grades, and `None` for an empty list:
`average_grade([12, 15, 18])` is `15.0` and `average_grade([])` is `None`.
Find both bugs and fix them.

```mlarena:exercise id={{pfz-07-errors-and-testing}} key=fix-average
```

---

## 5. Fix cheapest

The starter code of `cheapest(prices)` has two bugs: one makes it crash, the
other makes it return a wrong answer once the crash is fixed. It must return
the name of the cheapest item of a dictionary `{name: price}` (the first one
in case of a tie), or `None` for an empty dictionary:
`cheapest({"tea": 3.5, "coffee": 2.8})` is `"coffee"`. Read the traceback
first, then test the fixed version on prices of your own.

```mlarena:exercise id={{pfz-07-errors-and-testing}} key=fix-cheapest
```

---

## 6. Write the tests for ticket_price (2 points)

A cinema prices its tickets by age with `ticket_price(age)`:

- a negative age raises `ValueError`;
- under 12: 5;
- from 65 on: 7;
- everyone else: 10.

The checker provides `ticket_price`: do not write it. Write plain
`def test_...():` functions that call it and check it with `assert`. Your
tests must all pass on the correct function, and catch each of three hidden
broken versions (at least one test fails on each). Cover the boundaries and
the error case.

```mlarena:exercise id={{pfz-07-errors-and-testing}} key=test-ticket-price
```
