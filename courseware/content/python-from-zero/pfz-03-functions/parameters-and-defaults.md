# Parameters and Defaults

Since module 1 you have completed functions whose `def` line was given. This
module writes them from scratch. A **function** packages a computation under
a name, so it can be reused with different inputs. This lesson covers the
inputs: parameters, arguments given by position or by name, and default
values.

<!-- notes: 35 minutes. Vocabulary first: parameter (the name in the def
line) versus argument (the value in the call). Then keyword arguments and
defaults, which the check's apply_discount uses. The SyntaxError of a
parameter without default after one with a default is a classic. -->

---

## Defining and calling a function

```python
def shipping_cost(weight_kg, rate_per_kg):
    """Cost of shipping a parcel, in euros."""
    cost = weight_kg * rate_per_kg
    return round(cost, 2)

print(shipping_cost(2.5, 4))      # 10.0
print(shipping_cost(0.8, 4))      # 3.2
```

- `def` starts the definition: the function's name, then its
  **parameters** in parentheses, then a colon.
- The indented **body** runs only when the function is **called**.
- The string under the `def` line, the **docstring**, says what the
  function does; `help(shipping_cost)` shows it.

Defining a function runs nothing: Python just remembers the recipe.

---

## Parameters and arguments

In `shipping_cost(2.5, 4)`, the values `2.5` and `4` are the **arguments**.
At the call, Python assigns each argument to its parameter, in order:
`weight_kg = 2.5`, `rate_per_kg = 4`, then runs the body.

```python
shipping_cost(2.5)
# TypeError: shipping_cost() missing 1 required positional argument: 'rate_per_kg'
shipping_cost(2.5, 4, 1)
# TypeError: shipping_cost() takes 2 positional arguments but 3 were given
```

A call must give exactly one value per parameter, unless the parameter has a
default value (see "Default values" below). The error message names what is missing.

---

## Arguments by name

An argument can also be given by **keyword**, with the name of its
parameter. Its position then no longer matters:

```python
shipping_cost(weight_kg=2.5, rate_per_kg=4)    # 10.0
shipping_cost(rate_per_kg=4, weight_kg=2.5)    # 10.0, same call
shipping_cost(2.5, rate_per_kg=4)              # positional, then keyword
```

Keyword arguments make a call readable when a function has several numbers:
`book_room(2, 3)` says little, `book_room(guests=2, nights=3)` says it all.
Positional arguments must come before keyword arguments in a call.

---

## Default values

A parameter can have a **default value**, used when the call does not give
one:

```python
def shipping_cost(weight_kg, rate_per_kg=4):
    return round(weight_kg * rate_per_kg, 2)

shipping_cost(2.5)              # 10.0 : rate_per_kg is 4
shipping_cost(2.5, 6)           # 15.0 : the default is replaced
shipping_cost(2.5, rate_per_kg=6)   # 15.0
```

Parameters with a default come **after** those without:
`def f(rate=4, weight):` is a `SyntaxError`, because Python could not tell
which value goes where in `f(2.5)`.

---

## Practice: a default greeting

The function `greet(name, greeting)` returns a line such as
`"Welcome, Ada!"`. Change its `def` line so that `greeting` is optional,
with `"Hello"` as its default value: `greet("Ada")` then gives
`"Hello, Ada!"`, and `greet("Ada", "Welcome")` still gives
`"Welcome, Ada!"`.

```mlarena:exercise id={{pfz-03-functions}} key=greet-default
```

---

## Practice: defaults and keywords

Without running it, what does this code print? Write the printed text,
without quotes.

```python
def describe(item, qty=1, unit="pcs"):
    return f"{qty} {unit} of {item}"

print(describe("rice", unit="kg"))
```

```mlarena:exercise id={{pfz-03-functions}} key=predict-keyword-args
```

---

## Functions that call functions

A function can call another one. Small functions that each do one thing are
easier to test and to reuse:

```python
def vat(price, rate=0.2):
    return price * rate

def price_with_vat(price, rate=0.2):
    return round(price + vat(price, rate), 2)

price_with_vat(50)              # 60.0
price_with_vat(50, rate=0.055)  # 52.75
```

Name functions with a verb or with what they give back (`vat`,
`price_with_vat`), in lowercase with `_`, like variables.

---

## Check yourself

1. In `def area(width, height=1):`, which parameter is optional?
2. What does `area(height=3, width=2)` pass to `width`?
3. Why is `def area(width=1, height):` refused by Python?

<details>
<summary>Answers</summary>

1. `height`: it has a default value, 1.
2. `2`: keyword arguments are matched by name, not by position.
3. A parameter without a default cannot follow one with a default: the call
   `area(5)` would be ambiguous. Python reports a `SyntaxError`.

</details>
