# Exceptions

When Python meets an operation it cannot carry out, it stops and raises an
**exception**: an object that names the problem. This lesson shows the common
exceptions, how to handle one with `try` / `except` instead of crashing, and
how to raise your own.

<!-- notes: 35 minutes. Run each failing line live and let the class read the
last line of the error aloud. The custom exception class is a two-line recipe
here; classes are the topic of module 8. -->

---

## When something goes wrong

Every line below stops the program with an error message. The last line of
that message gives the exception's **type** and a short explanation.

```python
int("twelve")       # ValueError: invalid literal for int() ...
10 / 0              # ZeroDivisionError: division by zero
"Total: " + 5       # TypeError: can only concatenate str (not "int") ...
prices["kiwi"]      # KeyError: 'kiwi'
[1, 2, 3][7]        # IndexError: list index out of range
totl                # NameError: name 'totl' is not defined
```

An exception is not a crash of Python itself: it is a signal that travels up
through the functions that were running. If nothing handles it, the program
stops and prints it.

---

## Reading the type

The type tells you what kind of mistake happened:

- `ValueError`: the right type of value, but a value that makes no sense
  (`int("abc")`, a negative age).
- `TypeError`: an operation on the wrong type (`"3" + 4`, calling a number).
- `KeyError` / `IndexError`: a dictionary key or a list position that does
  not exist.
- `ZeroDivisionError`: a division or `%` by zero.
- `NameError`: a name that was never defined, often a typo.

The first step of any debugging session is to read that type and message
carefully: they usually say exactly what went wrong.

---

## Practice: name the exception

`int("twelve")` receives a string, which is a type `int()` accepts, but the
text is not a number written with digits. Which exception does it raise?

```mlarena:exercise id={{pfz-07-errors-and-testing}} key=which-exception
```

---

## try and except

To handle an exception instead of stopping, put the risky code in a `try`
block and say what to do in an `except` block:

```python
text = "12a"
try:
    quantity = int(text)
except ValueError:
    quantity = 0
    print("Not a number, using 0")
print(quantity)          # 0
```

Python runs the `try` block. If a `ValueError` happens inside it, Python
jumps to the `except` block and continues after it. If no error happens, the
`except` block is skipped. A `try` inside a function can also `return` from
either block.

---

## Catch only what you expect

Name the exception you expect. A bare `except:` catches everything, typos
included, and hides real bugs.

```python
def price_of(prices, item):
    try:
        return prices[item]
    except KeyError:
        return None

price_of({"tea": 3.5}, "tea")      # 3.5
price_of({"tea": 3.5}, "coffee")   # None
```

One `try` may have several `except` blocks, one per exception type. A
`finally:` block runs in every case, error or not; it is used to clean up,
for example to close a file.

---

## Practice: safe_get

Write `safe_get(items, index)` that returns `items[index]`, or `None` when the
index is out of range. Use `try` / `except IndexError` (the check requires a
`try`). Negative indexes work as usual: `safe_get(["a", "b", "c"], -1)` is
`"c"`, and `safe_get(["a", "b", "c"], 5)` is `None`.

```mlarena:exercise id={{pfz-07-errors-and-testing}} key=safe-get
```

---

## Raising your own errors

In module 3 you used `raise ValueError(...)` to refuse a bad argument. You
can also define your **own exception type**, with a name that says exactly
what went wrong. These two lines are a recipe; module 8 explains classes:

```python
class OutOfStockError(Exception):
    pass

def sell(stock, item):
    if stock.get(item, 0) == 0:
        raise OutOfStockError(f"no {item} left")
    stock[item] -= 1
```

`(Exception)` makes it an exception like the others: you can `raise` it, and
the caller can catch it precisely with `except OutOfStockError:`.

---

## Check yourself

1. What is the difference between a `ValueError` and a `TypeError`?
2. Why is a bare `except:` a bad idea?
3. When does the `except` block run, and when is it skipped?

<details>
<summary>Answers</summary>

1. `TypeError`: the value has a type the operation does not accept.
   `ValueError`: the type is accepted but the value is not.
2. It catches every exception, including the ones caused by bugs (a typo
   raises `NameError`), so the bug is silently hidden.
3. It runs only if an exception of the named type happens in the `try` block;
   otherwise it is skipped.

</details>
