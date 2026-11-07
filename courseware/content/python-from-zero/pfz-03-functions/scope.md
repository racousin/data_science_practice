# Scope

A name created inside a function exists only inside that function. This
rule, called **scope**, keeps functions independent: you can use `total` or
`i` in ten functions without them interfering. This lesson explains local
and global names, and a trap about default values that every Python
programmer meets once.

<!-- notes: 25 minutes. Draw two boxes on the board: the module (global
names) and one box per running call (local names, created at the call,
gone at the return). The mutable default trap is the check's fix exercise:
show it live, students rarely believe it before seeing it. -->

---

## Local names

```python
def total_with_tip(bill):
    tip = bill * 0.15            # tip is local to the function
    return bill + tip

total_with_tip(40)               # 46.0
print(tip)       # NameError: name 'tip' is not defined
```

Parameters and the variables assigned inside a function are **local**:
they are created when the function is called and disappear when it returns.
Each call gets fresh local names, so two calls never share them.

---

## Practice: a local variable

Without running it, what happens at the last line?

```python
def set_rate():
    rate = 0.2

set_rate()
print(rate)
```

```mlarena:exercise id={{pfz-03-functions}} key=predict-local
```

---

## Global names

Names assigned at the top level of the file are **global**. A function can
read them:

```python
currency = "EUR"                 # global

def label(amount):
    return f"{amount:.2f} {currency}"    # reads the global

label(3.5)                       # '3.50 EUR'
```

But an assignment inside a function always creates a **local** name, even
if a global has the same name. The global is not touched:

```python
count = 10
def reset():
    count = 0                    # a new local count
reset()
print(count)                     # 10
```

---

## Pass values in, return values out

Python has a `global` statement that lets a function assign a global name,
but code that relies on it is hard to test: the result of a call depends on
what happened before. Prefer functions that receive everything through their
parameters and give everything back with `return`.

```python
def add_points(score, points):   # instead of changing a global score
    return score + points

score = 0
score = add_points(score, 5)     # 5
score = add_points(score, 3)     # 8
```

The same call with the same arguments always gives the same result: this
function can be checked in isolation.

---

## Practice: a parameter instead of a global

The function in the editor reads the global `tax_rate`. Rewrite it so that
the rate is a second parameter, `rate`, with `0.2` as its default value, and
the function no longer uses `tax_rate`. Then `price_with_tax(100)` gives
`120.0` and `price_with_tax(100, 0.055)` gives `105.5`.

```mlarena:exercise id={{pfz-03-functions}} key=tax-parameter
```

---

## Defaults are created once

A default value is computed **once**, when Python reads the `def` line, and
then reused by every call. For a number or a string that never matters. For
a list, which can be changed in place, it does:

```python
def add_score(score, scores=[]):
    scores.append(score)
    return scores

add_score(12)               # [12]
add_score(15)               # [12, 15]   : the same list as before!
```

Every call without a second argument appends to the **same** list, created
once with the function.

---

## The fix: `None` as default

Use `None` as the default, and create a new list inside the function:

```python
def add_score(score, scores=None):
    if scores is None:
        scores = []              # a new list at each call
    scores.append(score)
    return scores

add_score(12)               # [12]
add_score(15)               # [15]
add_score(9, [10, 11])      # [10, 11, 9]
```

`is None` is the usual way to test for `None`. Rule of thumb: never use a
list (or any value that can change in place) as a default value.

---

## Check yourself

1. Two functions both use a local variable `total`. Do they interfere?
2. After `x = 1`, then `def f(): x = 2`, then `f()`, what is `x`?
3. Why is `def log(msg, lines=[]):` a trap?

<details>
<summary>Answers</summary>

1. No: each function, and each call, has its own local names.
2. Still `1`: the assignment in `f` creates a local `x`.
3. The default list is created once and shared by all calls: messages pile
   up across calls. Use `lines=None` and create the list inside.

</details>
