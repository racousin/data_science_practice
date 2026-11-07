# Variables and Numbers

Programs work with values: a price, a duration, a temperature. A **variable**
gives a value a name so you can reuse it. This lesson covers variables, the
two kinds of numbers, the arithmetic operators, and the shape of most
exercises in this course: a function whose result line you write.

<!-- notes: 35 minutes. Make students predict each result before showing it,
especially // and %, and 0.1 + 0.2. The "complete the return line" section
is the key to every exercise of modules 1 and 2: do the average exercise
together if the group is slow. -->

---

## Variables and assignment

```python
price = 4.5            # store 4.5 under the name price
quantity = 3
total = price * quantity
print(total)           # 13.5
```

`=` is an **assignment**, not an equality: Python computes the right-hand
side, then stores the result under the name on the left. So
`quantity = quantity + 1` is correct: it computes `3 + 1`, then stores `4`.

Names may contain letters, digits and `_`, must not start with a digit, and
are case-sensitive (`Price` and `price` are two names). By convention they
are lowercase with words joined by `_`, and say what they hold:
`unit_price` rather than `p`.

---

## Two kinds of numbers

Python has **integers** (`int`: `3`, `-12`, `2026`) and **floating-point
numbers** (`float`: `4.5`, `-0.25`, `3.0`), written with a dot.

```python
7 + 2                   # 9
7 - 2                   # 5
7 * 2                   # 14
7 / 2                   # 3.5   : / always gives a float
7 // 2                  # 3     : floor division, the whole part
7 % 2                   # 1     : the remainder
2 ** 10                 # 1024  : power
```

`//` and `%` go together. A film of 135 minutes lasts `135 // 60` hours
(`2`) and `135 % 60` minutes (`15`): 2 h 15. `type(7)` is `int` and
`type(3.5)` is `float`.

---

## Order of operations

Python applies the usual rules: `**` first, then `*`, `/`, `//`, `%`, then
`+` and `-`. Use parentheses to choose another order.

```python
2 + 3 * 4               # 14
(2 + 3) * 4             # 20
10 - 4 - 3              # 3   : left to right
-3 ** 2                 # -9  : the power before the minus sign
(12 + 15 + 18) / 3      # 15.0, an average
12 + 15 + 18 / 3        # 33.0, not an average
```

The last line is a classic bug: it gives no error, only a wrong number.
When in doubt, add parentheses.

---

## Floats are approximate

A float is stored in binary with about 16 significant digits. Most decimal
numbers cannot be stored exactly, so tiny errors appear:

```python
0.1 + 0.2               # 0.30000000000000004
round(0.1 + 0.2, 2)     # 0.3
round(2.675, 2)         # 2.67, not 2.68: 2.675 is stored as 2.67499...
```

This is how every programming language stores decimals, not a Python bug.
The error is far too small to matter for a price or a temperature, but it
matters when you compare two floats with `==`, as the next lesson shows.
`round(x, n)` rounds to `n` decimals.

---

## Converting between types

Values have a **type**, and Python does not convert them for you when the
meaning is unclear. Convert explicitly:

```python
int(7.9)                # 7      : int() drops the decimals
float(3)                # 3.0
int("42") + 1           # 43     : text that holds a number
str(42)                 # '42'   : the number as text
"42" + 1                # TypeError: can only concatenate str (not "int") to str
```

`int`, `float` and `str` are the names of the types and also the functions
that convert to them.

---

## Practice: variables

The editor below gives the price of one notebook and the quantity you buy.
Replace `...` with a computation that stores the total cost in `total`,
using the two variables `price` and `quantity` (do not type the result
yourself). The checker reads the value of `total`.

```mlarena:exercise id={{pfz-01-first-steps}} key=total-price
```

---

## Exercises that complete a `return` line

Most exercises give you the first line of a small **function**, and you
write the line after `return`. Functions are the topic of module 3; for now,
read this one as a recipe:

```python
def minutes_to_hours(minutes):
    return minutes / 60

print(minutes_to_hours(90))     # 1.5
print(minutes_to_hours(15))     # 0.25
```

- `def` names the recipe (`minutes_to_hours`) and its input (`minutes`).
- The indented `return` line says what result it gives back.
- `minutes_to_hours(90)` *calls* it: inside, `minutes` holds `90`.

The checker calls your function with several inputs, including some you
have not seen, and compares each result to the expected one.

---

## `return`, not `print`

The function must **give back** its result with `return`. A function that
only prints shows the number on the screen, but gives nothing back to the
code that called it: the checker receives `None`, Python's "no value".

```python
def half(x):
    print(x / 2)        # shows the value, gives back None

def half(x):
    return x / 2        # gives back the value: correct
```

Keep the indentation of 4 spaces in front of `return`: it tells Python that
the line belongs to the function.

---

## Practice: complete a return line

Complete `average(a, b, c)` so that it returns the average of its three
numbers, for example `average(2, 4, 6)` gives `4.0` and `average(1, 2, 2)`
gives `1.666...`. Mind the order of operations.

```mlarena:exercise id={{pfz-01-first-steps}} key=average-of-three
```

---

## Check yourself

1. What are the values of `17 // 5` and `17 % 5`?
2. After `x = 4` then `x = x * 2 + 1`, what does `x` hold?
3. Why does `int("3.5")` fail, while `float("3.5")` works?

<details>
<summary>Answers</summary>

1. `3` and `2`: 17 is 3 times 5, remainder 2.
2. `9`: the right-hand side is computed with the old `x` (4 × 2 + 1).
3. `int()` reads only whole numbers from text; `"3.5"` has a decimal
   point. Use `int(float("3.5"))` to get `3`.

</details>
