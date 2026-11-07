# Raising Errors and lambda

A function should refuse input that makes no sense, such as a negative
weight or a discount of 250 %, rather than return a wrong answer. This
lesson shows how a function **raises** an error, then introduces `lambda`,
a short way to write a one-line function where a function is expected.

<!-- notes: 30 minutes. Raising: why an error is better than a magic return
value ("invalid", -1). Catching errors (try/except) is module 7; here only
raise. lambda: show it with max/sorted and key=, which module 4 reuses. -->

---

## Bad input, silent result

```python
def bmi(weight_kg, height_m):
    return weight_kg / height_m ** 2

bmi(-70, 1.75)          # -22.857... : no error, a meaningless number
bmi(70, 0)              # ZeroDivisionError: division by zero
```

The first call returns nonsense that may travel far in a program before
anyone notices. The second fails, but with a message about division, not
about the real problem: a height of 0. A function should say clearly what
is wrong with its input, as soon as it receives it.

---

## `raise`: refuse bad input

```python
def bmi(weight_kg, height_m):
    if weight_kg <= 0 or height_m <= 0:
        raise ValueError("weight and height must be positive")
    return weight_kg / height_m ** 2

bmi(70, 0)
# ValueError: weight and height must be positive
```

`raise` stops the function at once and sends an **exception** to the
caller; if nothing handles it, the program stops and shows the message.
`ValueError` is the standard exception for "right type, wrong value". Check
the input first, at the top of the function, then compute.

---

## Error or special value?

Returning a special value, such as the string `"invalid"` or `-1`, looks
simpler but pushes the problem onto the caller, who must remember to test
for it:

```python
def discount(price, pct):
    if not 0 <= pct <= 100:
        return "invalid"           # the caller may not test for this
    return price * (1 - pct / 100)

discount(80, 250) + 5              # TypeError far from the cause
```

An exception cannot be ignored by accident. Module 7 shows how a caller can
**catch** an exception with `try` / `except` and recover from it.

---

## Practice: refuse a bad percentage

Complete `check_percentage(p)`: when `p` is between 0 and 100 (both
included), return `p` unchanged; otherwise raise a `ValueError` with a
message of your choice. For example `check_percentage(40)` gives `40`, and
`check_percentage(120)` raises `ValueError`.

```mlarena:exercise id={{pfz-03-functions}} key=validate-percent
```

---

## `lambda`: a function in one expression

`lambda` writes a small function without `def`: parameters before the
colon, the returned expression after it.

```python
double = lambda x: x * 2         # same as: def double(x): return x * 2
double(21)                       # 42

full = lambda first, last: f"{first} {last}"
full("Ada", "Lovelace")          # 'Ada Lovelace'
```

A lambda holds a single expression, with no `return` keyword and no other
statements. For anything longer, use `def`: it has a name in error messages
and room for a docstring.

---

## Where lambda is useful: `key=`

Some functions take another function as an argument. `max`, `min` and
`sorted` accept `key=`, a function that says what to compare:

```python
words = ["kiwi", "banana", "fig"]
max(words)                            # 'kiwi'   : alphabetical order
max(words, key=len)                   # 'banana' : the longest
sorted(words, key=lambda w: w[-1])    # ['banana', 'fig', 'kiwi']
```

The last line sorts by the last letter (`a`, `g`, `i`). A lambda fits here
because the function is used once, on the spot. Module 4 uses `key=` for
sorting records.

---

## Practice: a lambda

Write `add_tax` as a **lambda** (no `def`): it takes a price and returns the
price plus 20 % tax, rounded to 2 decimals. For example `add_tax(10)` gives
`12.0` and `add_tax(19.99)` gives `23.99`.

```mlarena:exercise id={{pfz-03-functions}} key=lambda-tax
```

---

## Check yourself

1. What happens to the lines after a `raise` in a function?
2. Which exception fits a function `sqrt(x)` called with `x = -4`?
3. Rewrite `def is_even(n): return n % 2 == 0` as a lambda.

<details>
<summary>Answers</summary>

1. They do not run: `raise` leaves the function immediately.
2. `ValueError`: the number has the right type but an invalid value.
3. `is_even = lambda n: n % 2 == 0`.

</details>
