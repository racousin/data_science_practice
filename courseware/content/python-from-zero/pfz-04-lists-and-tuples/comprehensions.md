# Comprehensions

Many loops follow one pattern: start from an empty list, walk over another
list, append a transformed value, sometimes only when a condition holds. A
**list comprehension** writes that whole pattern in one line.

<!-- notes: 30 minutes. Always show the loop version next to the
comprehension, then read the comprehension aloud left to right: "the square
of n, for each n in nums, if n is even". Warn against nested comprehensions
that no longer fit on one line. -->

---

## From a loop to a comprehension

Converting a week of temperatures from Celsius to Fahrenheit:

```python
celsius = [12, 15, 9, 21]

fahrenheit = []
for c in celsius:
    fahrenheit.append(c * 9 / 5 + 32)

fahrenheit = [c * 9 / 5 + 32 for c in celsius]
print(fahrenheit)    # [53.6, 59.0, 48.2, 69.8]
```

Both versions give the same list. The comprehension reads: *the value
`c * 9 / 5 + 32`, for each `c` in `celsius`*.

---

## Filtering with `if`

An `if` at the end keeps only the items for which the condition is true.

```python
prices = [4.5, 12.0, 0.99, 25.0]
cheap = [p for p in prices if p < 10]          # [4.5, 0.99]
with_tax = [round(p * 1.2, 2) for p in prices]  # [5.4, 14.4, 1.19, 30.0]

words = ["apple", "Kiwi", "banana", "fig"]
long_words = [w.lower() for w in words if len(w) > 3]
print(long_words)    # ['apple', 'kiwi', 'banana']
```

The general shape is `[expression for name in sequence if condition]`; the
`if` part is optional.

---

## Practice: squares of the even numbers

Write `even_squares(nums)` that returns the squares of the even numbers of
`nums`, in order, using **one list comprehension**. The check refuses a `for`
or `while` statement. A number `n` is even when `n % 2 == 0`.
Example: `even_squares([1, 2, 3, 4])` returns `[4, 16]`.

```mlarena:exercise id={{pfz-04-lists-and-tuples}} key=even-squares
```

---

## Other uses

A comprehension works over any sequence, including `range` and strings, and
the result can feed a function such as `sum`, `max` or `len`.

```python
squares = [n * n for n in range(1, 6)]     # [1, 4, 9, 16, 25]
digits = [int(ch) for ch in "2026"]        # [2, 0, 2, 6]
grades = [12, 8, 15, 9, 17]
passed = len([g for g in grades if g >= 10])   # 3
total = sum([g for g in grades if g >= 10])    # 44
```

Keep comprehensions short. If the line no longer reads like a sentence, go
back to a loop: it is not slower and it is easier to debug.

---

## Check yourself

1. Write a comprehension that gives the lengths of the words in
   `["tea", "milk", "bread"]`.
2. What is `[x for x in range(10) if x % 3 == 0]`?
3. Rewrite `[p * 2 for p in prices if p > 5]` as a loop.

<details>
<summary>Answers</summary>

1. `[len(w) for w in ["tea", "milk", "bread"]]` gives `[3, 4, 5]`.
2. `[0, 3, 6, 9]`.
3. `result = []`, then `for p in prices:`, `if p > 5:`,
   `result.append(p * 2)`.

</details>
