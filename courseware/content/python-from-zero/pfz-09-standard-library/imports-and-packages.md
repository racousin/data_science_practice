# Imports and Packages

Python ships with a large **standard library**: hundreds of modules for
mathematics, dates, files, text formats and more, ready to use without
installing anything. This lesson shows how to import a module, the different
forms of `import`, and how your own files become modules and packages.

<!-- notes: 25 minutes. Show `help(math)` or the online docs once, so students
know where to look up a function. Keep packages short: one folder example. -->

---

## import

A **module** is a file of Python code that defines functions, classes and
values. `import` loads it and gives you its name:

```python
import math

math.sqrt(2)          # 1.4142135623730951
math.pi               # 3.141592653589793
math.floor(7.8)       # 7
math.ceil(7.2)        # 8
```

Everything in the module is reached through its name and a dot:
`math.sqrt`, not `sqrt`. Imports go at the top of the file, once; the module
is loaded only the first time, however often it is imported.

---

## Three forms of import

```python
import math                    # the module: math.sqrt(16)
from math import sqrt, pi      # just these names: sqrt(16), pi
import datetime as dt          # the module under a shorter name: dt.date
```

`from ... import ...` copies the chosen names into your file, and only them:
after `from math import sqrt`, the name `math` itself is not defined. Avoid
`from math import *`, which imports every name of the module: a reader can
no longer tell where a name comes from, and it may silently replace one of
yours.

---

## Practice: circle_area

Write `circle_area(radius)` that returns the area of a circle, `math.pi`
times the radius squared. Import the module `math` and use `math.pi`, not
`3.14`: `circle_area(1)` must equal `math.pi` exactly.

```mlarena:exercise id={{pfz-09-standard-library}} key=circle-area
```

---

## Practice: which call works?

A file starts with `from math import sqrt`. Which of these calls works?

```mlarena:exercise id={{pfz-09-standard-library}} key=from-import
```

---

## Your own modules

Any `.py` file is a module. If `prices.py` sits next to your program, you
import it by its file name, without `.py`:

```python
# prices.py
VAT_RATE = 0.2

def add_vat(price):
    return round(price * (1 + VAT_RATE), 2)

# shop.py, in the same folder
import prices
prices.add_vat(10)        # 12.0
```

Splitting a program into modules keeps each file short and focused, and lets
several programs reuse the same functions.

---

## Running a module as a script

When a file is imported, all its top-level code runs. To keep code that
should run only when you launch the file itself (a demo, quick tests), put
it under this test:

```python
def add_vat(price):
    return round(price * 1.2, 2)

if __name__ == "__main__":
    print(add_vat(10))    # runs for: python prices.py
                          # not for:  import prices
```

Python sets `__name__` to `"__main__"` in the file you run, and to the
module's name (`"prices"`) in a file that is imported.

---

## Packages

A **package** is a folder of modules. A file named `__init__.py` in the
folder marks it as a package (it can be empty):

```text
shop/
    __init__.py
    prices.py
    stock.py
```

You import from it with dots: `from shop.prices import add_vat`. Libraries
that are not in the standard library, such as NumPy and pandas (modules 10
and 11), are packages too; you install them once with `pip install numpy`,
then import them the same way.

---

## Check yourself

1. After `import math`, how do you call the square root function?
2. After `from math import sqrt`, does `math.sqrt(4)` work?
3. What does `if __name__ == "__main__":` protect?

<details>
<summary>Answers</summary>

1. `math.sqrt(...)`, with the module name and a dot.
2. No: only the name `sqrt` is defined, so `math` raises a `NameError`.
3. The code under it runs when the file is executed directly, not when it
   is imported by another file.

</details>
