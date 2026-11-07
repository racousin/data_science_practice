# Reading a Traceback

When an exception is not handled, Python prints a **traceback**: the chain of
function calls that led to the error, with file names and line numbers. This
lesson shows how to read one in a few seconds, how to recognise the common
messages, and what to do when the code runs but gives a wrong answer.

<!-- notes: 25 minutes. Project a real traceback and read it bottom-up with the
class. Insist: most beginners read the first line and stop there. -->

---

## Anatomy of a traceback

```python
def unit_price(total, quantity):
    return total / quantity

print(unit_price(9.0, 0))
```

```text
Traceback (most recent call last):
  File "shop.py", line 4, in <module>
    print(unit_price(9.0, 0))
  File "shop.py", line 2, in unit_price
    return total / quantity
ZeroDivisionError: division by zero
```

Each pair of lines is one **frame**: a file, a line number, the function it
was in (`<module>` means "not in a function"), and the line of code itself.

---

## Read it from the bottom

The frames are listed from the oldest call to the newest:

1. **Last line**: the exception type and message. Start here.
2. **The frame just above it**: the line where the error actually happened.
3. **The frames above**: who called that function, and with what.

In the example, `unit_price` divided by `quantity` at line 2, and line 4
called it with `quantity` equal to `0`. The fix is either in the caller (do
not pass 0) or in `unit_price` (handle 0). The traceback tells you where to
look, not which of the two you should change.

---

## Practice: find the line

```text
Traceback (most recent call last):
  File "report.py", line 9, in <module>
    report([("pens", 6.0, 3), ("ink", 9.0, 0)])
  File "report.py", line 8, in report
    print(name, unit_price(total, qty))
  File "report.py", line 4, in unit_price
    return total / quantity
ZeroDivisionError: division by zero
```

On which line of `report.py` did the division by zero happen? Answer with the
line number only.

```mlarena:exercise id={{pfz-07-errors-and-testing}} key=traceback-line
```

---

## Common messages

| Message | Usual cause |
|---|---|
| `NameError: name 'totl' is not defined` | a typo, or a variable used before it is set |
| `TypeError: can only concatenate str (not "int") to str` | `+` between text and a number |
| `TypeError: 'builtin_function_or_method' object is not iterable` | missing `()`: `d.items` instead of `d.items()` |
| `AttributeError: 'NoneType' object has no attribute ...` | a function that forgot to `return` |
| `IndexError: list index out of range` | a position past the end, often an off-by-one |
| `KeyError: 'kiwi'` | a key that is not in the dictionary |

---

## Practice: fix a TypeError

This function crashes with
`TypeError: can only concatenate str (not "float") to str`:

```python
def receipt_line(item, price):
    return item + ": " + price + " EUR"
```

Fix it so that `receipt_line("coffee", 2.5)` returns `"coffee: 2.5 EUR"` and
`receipt_line("bread", 1)` returns `"bread: 1 EUR"`. An f-string or `str()`
both work.

```mlarena:exercise id={{pfz-07-errors-and-testing}} key=fix-receipt-line
```

---

## When there is no traceback

The worst bugs raise nothing: the code runs and returns a wrong value.

```python
def total_price(prices):
    total = 0
    for p in prices:
        total = p          # bug: should be total += p
    return total

total_price([2.0, 3.5, 1.0])   # 1.0, expected 6.5
```

To find such a bug, test on a small input you can compute by hand, then add
`print(p, total)` inside the loop to watch the values change. Remove the
prints once the bug is fixed.

---

## Check yourself

1. Which line of a traceback do you read first?
2. What does `in <module>` mean in a frame?
3. A function returns a wrong number and prints no error. What do you do?

<details>
<summary>Answers</summary>

1. The last one: the exception type and its message. Then the frame just
   above it, where the error happened.
2. The line is at the top level of the file, not inside a function.
3. Call it on a small input whose answer you know, and print the
   intermediate values to see where they stop matching your expectation.

</details>
