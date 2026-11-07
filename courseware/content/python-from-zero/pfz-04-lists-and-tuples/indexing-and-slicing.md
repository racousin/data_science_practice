# Indexing and Slicing

So far each variable has held one value. A week of temperatures, a shopping
list or the scores of a class are many values that belong together. A **list**
keeps them in one variable, in order. This lesson shows how to build a list,
reach one item by its position, and take a piece of it with a slice.

<!-- notes: 30 minutes. Students met string indexing in module 1: say early
that lists index exactly the same way. The hard point is the excluded end of
a slice; have them count positions aloud on the temps example. -->

---

## A list holds values in order

A list is written between square brackets, items separated by commas.

```python
temps = [12, 15, 9, 21, 18]          # five daily temperatures
basket = ["bread", "milk", "eggs"]
empty = []
mixed = ["Ana", 31, True]            # allowed, but rarely useful

len(temps)        # 5
"milk" in basket  # True
```

`len` gives the number of items and `in` tests whether a value is present,
as for strings. Items keep the order in which you wrote them.

---

## Indexing: one item by its position

Each item has a position, its **index**, counted from **0**. Negative indexes
count from the end: `-1` is the last item.

```python
temps = [12, 15, 9, 21, 18]
# index:  0   1  2   3   4
# end:   -5  -4 -3  -2  -1
temps[0]      # 12, the first day
temps[3]      # 21
temps[-1]     # 18, the last day
temps[5]      # IndexError: list index out of range
```

The last valid index is `len(temps) - 1`. Asking for an index that does not
exist is an error, not an empty value.

---

## Practice: the first and the last item

Write a function `ends(items)` that returns a tuple made of the first item and
the last item of the list `items`. The list has at least one item; with a
single item, that item is both the first and the last.
Example: `ends([12, 15, 9, 21])` returns `(12, 21)`.

```mlarena:exercise id={{pfz-04-lists-and-tuples}} key=ends
```

---

## Slicing: a piece of the list

A **slice** `items[start:stop]` returns a new list from `start` included to
`stop` **excluded**. An omitted bound means "from the beginning" or "to the
end".

```python
temps = [12, 15, 9, 21, 18]
temps[1:4]    # [15, 9, 21]   positions 1, 2, 3
temps[:2]     # [12, 15]      the first two days
temps[2:]     # [9, 21, 18]   from position 2 to the end
temps[-3:]    # [9, 21, 18]   the last three days
temps[::2]    # [12, 9, 18]   one item in two
temps[::-1]   # [18, 21, 9, 15, 12]  reversed
```

`temps[a:b]` has `b - a` items. A slice never raises an error: `temps[3:99]`
is simply `[21, 18]`.

---

## Practice: predict two slices

What does this code print? Type the output exactly as Python prints it.

```python
temps = [12, 15, 9, 21, 18]
print(temps[1:3], temps[-2:])
```

```mlarena:exercise id={{pfz-04-lists-and-tuples}} key=predict-slice
```

---

## Tuples: a fixed group of values

A **tuple** is written with parentheses. It is indexed and sliced like a list,
but it cannot be changed after it is made.

```python
point = (48.85, 2.35)        # latitude, longitude
point[0]                     # 48.85
lat, lon = point             # unpacking: one name per item
point[0] = 0                 # TypeError: 'tuple' object does not support item assignment
```

Use a tuple for a small group whose size and meaning are fixed (a pair of
coordinates, a `(name, score)` record); use a list for a collection that grows
or shrinks. A function that returns `a, b` returns a tuple.

---

## Check yourself

1. `days = ["Mon", "Tue", "Wed", "Thu"]`: what are `days[-2]` and `days[1:3]`?
2. Why does `days[4]` fail while `days[4:]` does not?
3. You store a date as `(2026, 11, 6)`. Why is a tuple a good fit?

<details>
<summary>Answers</summary>

1. `"Wed"` and `["Tue", "Wed"]`.
2. Index 4 does not exist (the last index is 3); a slice past the end just
   returns the items that exist, here `[]`.
3. A date always has three parts with a fixed meaning, and it should not be
   changed by accident.

</details>
