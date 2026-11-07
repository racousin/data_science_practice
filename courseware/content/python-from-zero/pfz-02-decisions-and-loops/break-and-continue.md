# break and continue

Sometimes a loop has done its job before the end: the item you were looking
for is found. Sometimes one turn should be skipped: a blank entry, a closed
day. `break` leaves a loop at once; `continue` skips the rest of the current
turn and goes on with the next one.

<!-- notes: 20 minutes. Trace the predict exercise by hand before students
answer. Mention that return inside a loop also stops it (used in functions);
break is the tool when there is code to run after the loop. -->

---

## `break`: stop the loop now

```python
for n in range(2, 100):
    if 91 % n == 0:
        print("Smallest divisor of 91:", n)
        break
print("Search over")
# Smallest divisor of 91: 7
# Search over
```

When `break` runs, the loop ends immediately, even though `range` had more
values; the program continues after the loop. `break` belongs inside an
`if`: without a condition the loop would stop on its first turn.

In a `while` loop, `break` is a common way to stop on a condition checked in
the middle of the block, with `while True:` as the loop line.

---

## Search with a default answer

A frequent shape: set a default answer, loop, and stop as soon as the answer
is found.

```python
text = "Order 4417 shipped"
first_digit = ""                 # default: no digit
for ch in text:
    if ch in "0123456789":
        first_digit = ch
        break
print(first_digit)               # 4
```

Without `break`, the loop would go on and `first_digit` would end up as the
**last** digit, `7`. Inside a function, `return ch` in the loop has the same
effect as storing and breaking: it leaves the loop and the function.

---

## Practice: the first vowel

Complete `first_vowel(word)` so that it returns the first of the letters
`a`, `e`, `i`, `o`, `u` that appears in `word` (all lowercase), or the empty
string `""` when there is none. For example `first_vowel("python")` gives
`"o"`, `first_vowel("queue")` gives `"u"` and `first_vowel("rhythm")` gives
`""`.

```mlarena:exercise id={{pfz-02-decisions-and-loops}} key=first-vowel
```

---

## `continue`: skip to the next turn

```python
total = 0
for day in range(1, 8):
    if day == 3:                 # the shop is closed on day 3
        continue
    total = total + 120          # daily sales
print(total)                     # 720 : six open days
```

When `continue` runs, the rest of the block is skipped for this turn only;
the loop goes on with the next value. It keeps the main code of the loop at
the left, instead of nesting it inside an `if`.

---

## Practice: predict `continue` and `break`

Without running it, what does this loop print? Write the numbers separated
by spaces.

```python
for n in range(1, 10):
    if n % 2 == 0:
        continue
    if n > 6:
        break
    print(n)
```

```mlarena:exercise id={{pfz-02-decisions-and-loops}} key=predict-continue
```

---

## Check yourself

1. In a loop, what is the difference between `break` and `continue`?
2. What does this print? `for c in "abc": print(c)`, with `break` placed
   after the `print` inside the loop.
3. Why must `while True:` contain a `break` (or a `return`)?

<details>
<summary>Answers</summary>

1. `break` ends the whole loop; `continue` ends only the current turn.
2. Only `a`: the loop stops after its first turn.
3. Its condition is always `True`: without `break` it never ends.

</details>
