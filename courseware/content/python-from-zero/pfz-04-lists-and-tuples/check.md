# Check — Module 4

Six exercises on lists and tuples. Each one is worth 1 point, except *Top n by
score*, worth 2: 7 points in all. Press **Check** as often as you like: there is
no penalty, and a solved exercise stays solved. The module counts as validated
at **70 %**, that is 5 points out of 7.

<!-- notes: 7 points in total, 5 needed for 70 %. moving-average and rotate
are the off-by-one traps; top-n needs the tuple key from the last lesson.
The aliasing question is the b = a / c = a[:] picture from the mutability
lesson. -->

---

## 1. Moving average

Write `moving_average(values, k)` that returns the list of the averages of
every window of `k` consecutive values of `values`, from left to right. A list
of `n` values has `n - k + 1` windows; when `k` is larger than the list,
return an empty list. The averages are floats.
Example: `moving_average([1, 2, 3, 4, 5], 2)` returns `[1.5, 2.5, 3.5, 4.5]`.

```mlarena:exercise id={{pfz-04-lists-and-tuples}} key=moving-average
```

---

## 2. Second largest value

Write `second_largest(nums)` that returns the second largest **distinct** value
of the list `nums`: in `[5, 9, 9, 2]` it is `5`, because the two `9`s count as
one value. Return `None` when the list has fewer than two distinct values
(`[]`, `[42]`, `[8, 8, 8]`).
Example: `second_largest([3, 9, 4, 7])` returns `7`.

```mlarena:exercise id={{pfz-04-lists-and-tuples}} key=second-largest
```

---

## 3. Rotate a list

Write `rotate(items, k)` that returns a new list where the last `k` items have
moved to the front, the others following in their order. `k` is zero or
positive and may be larger than the length of the list: rotating a list of 3
items by 3 gives it back unchanged, by 4 is the same as by 1. An empty list
gives an empty list.
Example: `rotate([1, 2, 3, 4, 5], 2)` returns `[4, 5, 1, 2, 3]`.

```mlarena:exercise id={{pfz-04-lists-and-tuples}} key=rotate
```

---

## 4. Flatten one level

Write `flatten_once(nested)` that takes a list of lists and returns one list
with the items of the inner lists, in order. Only one level is removed: an
item that is itself a list inside an inner list stays a list.
Example: `flatten_once([[1, 2], [3], []])` returns `[1, 2, 3]`, and
`flatten_once([[1, [2, 3]], [4]])` returns `[1, [2, 3], 4]`.

```mlarena:exercise id={{pfz-04-lists-and-tuples}} key=flatten-once
```

---

## 5. Top n by score (2 points)

`scores` is a list of `(name, score)` pairs. Write `top_n(scores, n)` that
returns the list of the names of the `n` best entries, highest score first.
Entries with equal scores come in alphabetical order of name. If `n` is larger
than the number of entries, return all the names.
Example: `top_n([("Ana", 12), ("Ben", 18), ("Cy", 15)], 2)` returns
`["Ben", "Cy"]`.

```mlarena:exercise id={{pfz-04-lists-and-tuples}} key=top-n
```

---

## 6. Aliasing

What does this code print? Type the output exactly as Python prints it.

```python
a = [1, 2, 3]
b = a
b.append(4)
c = a[:]
c.append(5)
print(a, len(c))
```

```mlarena:exercise id={{pfz-04-lists-and-tuples}} key=aliasing
```
