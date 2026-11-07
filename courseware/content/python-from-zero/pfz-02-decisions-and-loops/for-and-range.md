# for and range

Computers are good at doing the same thing many times. A `for` loop runs a
block once for each value of a sequence: each number of a range, each
character of a text. This lesson covers `for`, the `range` function, and the
accumulator pattern that adds up values as the loop goes.

<!-- notes: 35 minutes. The excluded end of range is the main trap (same rule
as slices in module 1). Trace the accumulator by hand on the board, one row
per turn of the loop: i, total before, total after. -->

---

## A first loop

```python
for i in range(4):
    print("Lap", i)
print("Done")
# Lap 0
# Lap 1
# Lap 2
# Lap 3
# Done
```

`for i in range(4):` runs its indented block once per value of `range(4)`:
`0`, `1`, `2`, `3`. On each turn, the **loop variable** `i` holds the current
value. Like `if`, the line ends with a colon and the block is indented.

`range(4)` gives 4 values, starting at **0** and stopping **before** 4, the
same "end excluded" rule as slices.

---

## `range(start, stop, step)`

```python
range(5)            # 0, 1, 2, 3, 4
range(1, 6)         # 1, 2, 3, 4, 5      : start included, stop excluded
range(0, 20, 5)     # 0, 5, 10, 15       : a step of 5
range(10, 0, -2)    # 10, 8, 6, 4, 2     : counting down
range(3, 3)         # nothing            : the loop body never runs
```

The comments list the values a `for` loop goes through; `print(range(5))`
would only show `range(0, 5)`, so loop over a range to see its values.

To go from 1 to `n` **included**, write `range(1, n + 1)`. Forgetting the
`+ 1` is the most common loop bug, known as an **off-by-one** error: no
crash, one value missing.

---

## Practice: predict a range

Without running it, what does this loop print? Write the numbers separated
by spaces.

```python
for i in range(2, 10, 3):
    print(i)
```

```mlarena:exercise id={{pfz-02-decisions-and-loops}} key=predict-range
```

---

## The accumulator pattern

To add up values, start a variable at 0 before the loop, and add to it
inside the loop:

```python
total = 0                       # before the loop
for day in range(1, 8):
    total = total + day         # inside: add the current value
print(total)                    # 28 : 1 + 2 + ... + 7
```

`total = total + day` can also be written `total += day`. The same pattern
counts (`count += 1` when something is true), multiplies (start at 1), or
keeps the largest value seen so far.

A typical slip: `total = day` instead of `total = total + day`. The loop
runs, but `total` ends up holding only the last value.

---

## A loop with a decision inside

The block of a loop can contain an `if`: the test runs on every turn.

```python
count = 0
for year in range(2000, 2031):
    if year % 4 == 0 and (year % 100 != 0 or year % 400 == 0):
        count += 1
print(count)                    # 8 leap years from 2000 to 2030
```

Each level of nesting adds 4 spaces: the `if` is inside the `for`, and
`count += 1` is inside the `if`.

---

## Practice: sum of even numbers

Complete `sum_even(n)` so that it returns the sum of the even numbers
`0 + 2 + 4 + ...` up to `n` **included** (when `n` is even). For example
`sum_even(10)` gives `30` (2 + 4 + 6 + 8 + 10) and `sum_even(7)` gives `12`.
Use a `for` loop over a `range` with a step of 2.

```mlarena:exercise id={{pfz-02-decisions-and-loops}} key=sum-even
```

---

## Looping over a string

A `for` loop also walks over the characters of a string, one by one:

```python
word = "banana"
count = 0
for ch in word:
    if ch == "a":
        count += 1
print(count)                    # 3
```

Here `ch` takes the values `"b"`, `"a"`, `"n"`, ... in turn. Combine it with
`in` to test a character against a set of letters: `ch in "aeiou"` is
`True` for a vowel. Lowercase the text first (`word.lower()`) to count
capitals too.

---

## Check yourself

1. Which values does `range(1, 10, 4)` give?
2. Which `range` gives the numbers 5, 4, 3, 2, 1?
3. Trace this code: what is printed?
   `p = 1`, then `for k in range(1, 5): p = p * k`, then `print(p)`.

<details>
<summary>Answers</summary>

1. `1`, `5`, `9`.
2. `range(5, 0, -1)`.
3. `24`: `1 × 1 × 2 × 3 × 4`.

</details>
