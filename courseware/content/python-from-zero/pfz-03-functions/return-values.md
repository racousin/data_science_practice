# Return Values

A function's result is what it gives back with `return`. This lesson shows
what `return` does exactly, what a function without `return` gives back, how
to return several values at once, and takes a first look at lists, the
input of several exercises of this module.

<!-- notes: 25 minutes. The print-versus-return confusion is the most common
beginner bug of the whole course: spend time on the predict exercise. Lists
get a full module (4); here only the six operations the check needs. -->

---

## `return` ends the function

```python
def sign(x):
    if x > 0:
        return "positive"
    if x < 0:
        return "negative"
    return "zero"

sign(-4)            # 'negative'
```

`return` gives a value back to the caller **and ends the function at once**:
the lines after it do not run. That is why the second `if` needs no `elif`:
it is only reached when `x > 0` was false. The call `sign(-4)` is an
expression whose value is the returned value: it can be stored, printed, or
used in a computation.

---

## No `return`: `None`

A function that ends without reaching a `return` gives back `None`,
Python's "no value":

```python
def show_area(width, height):
    print(width * height)            # shows 12 on the screen

area = show_area(3, 4)
area + 1
# TypeError: unsupported operand type(s) for +: 'NoneType' and 'int'
```

`print` shows a value to a human; `return` hands it to the program. A
function meant to compute something should `return` it, and leave the
printing to the code that calls it.

---

## Practice: print is not return

Without running it, what does the last line show?

```python
def show_total(a, b):
    print(a + b)

result = show_total(2, 3)
print(result)
```

```mlarena:exercise id={{pfz-03-functions}} key=predict-none
```

---

## Returning several values

Separate the values with commas: Python packs them into a **tuple**, a
fixed group of values written in parentheses.

```python
def split_price(cents):
    return cents // 100, cents % 100

split_price(1250)              # (12, 50)
euros, rest = split_price(1250)   # unpacking: euros = 12, rest = 50
```

The caller **unpacks** the tuple by writing as many names as values on the
left of `=`. Tuples get their own lesson in module 4; for now, `return a, b`
and `x, y = f(...)` are all you need.

---

## Practice: hours and minutes

Complete `to_hours_minutes(minutes)` so that it returns two whole numbers:
the hours and the remaining minutes. For example `to_hours_minutes(135)`
gives `(2, 15)` and `to_hours_minutes(59)` gives `(0, 59)`.

```mlarena:exercise id={{pfz-03-functions}} key=hours-minutes
```

---

## A first look at lists

A **list** holds several values in order, between square brackets. Six
operations are enough for this module:

```python
prices = [4.5, 12.0, 3.25]
len(prices)                 # 3     : how many values
sum(prices)                 # 19.75 : their total
min(prices), max(prices)    # (3.25, 12.0)
for p in prices:            # each value in turn
    print(p)
prices.append(8.0)          # adds 8.0 at the end: [4.5, 12.0, 3.25, 8.0]
```

`append` **changes** the list itself: unlike string methods, it does not
make a new one. Module 4 covers lists in depth.

---

## Check yourself

1. What does a function return if its body is only `print("hi")`?
2. After `q, r = 17 // 5, 17 % 5`, what are `q` and `r`?
3. What does `sum([2, 4, 6]) / len([2, 4, 6])` compute?

<details>
<summary>Answers</summary>

1. `None`: there is no `return`.
2. `q` is `3` and `r` is `2`.
3. The mean of the list: `4.0`.

</details>
