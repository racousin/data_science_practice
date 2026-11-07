# Sets

Some questions are only about membership: who visited the site today, which
items of a packing list are still missing, which friends two people share.
A **set** keeps each value once, with no order, and answers "is it in there?"
and "what do these two collections have in common?" directly.

<!-- notes: 25 minutes. Two traps: {} is an empty dict, not a set; and a set
has no order, so a result shown to people is usually sorted() first. The
common-friends check exercise combines a dict of lists with an intersection. -->

---

## Making a set

A set is written between braces without `key:`, or built from a list with
`set(...)`. Duplicates disappear.

```python
visitors = ["ana", "ben", "ana", "cy", "ben"]
unique = set(visitors)
print(len(unique))        # 3 distinct visitors
"cy" in unique            # True
colors = {"red", "green"}
colors.add("blue")
colors.discard("red")     # no error if absent
empty = set()             # {} would be an empty dict
```

A set has no positions: `unique[0]` is an error. To show a set in a fixed
order, use `sorted(unique)`, which returns a list.

---

## Set operations

Two sets combine like the circles of a Venn diagram.

```python
a = {"tea", "milk", "bread"}
b = {"milk", "eggs"}
a | b      # union: in a or b      {'tea', 'milk', 'bread', 'eggs'}
a & b      # intersection: in both {'milk'}
a - b      # difference: in a only {'tea', 'bread'}
a ^ b      # in exactly one        {'tea', 'bread', 'eggs'}
```

The order in which Python prints a set may differ from the one above: a set
has no order. `a - b` and `b - a` are different sets.

---

## Practice: what is still missing?

Write `missing_items(needed, packed)` where `needed` and `packed` are lists of
item names. Return a **set** of the items that are in `needed` but not in
`packed`.
Example: `missing_items(["passport", "charger", "socks"], ["socks", "book"])`
returns `{"passport", "charger"}`.

```mlarena:exercise id={{pfz-05-dicts-and-sets}} key=missing-items
```

---

## Why sets are fast

Testing `x in some_list` compares `x` with the items one by one. Testing
`x in some_set` jumps straight to where `x` would be stored, so it takes the
same time for 10 items or 10 million.

```python
banned = {"spam@x.com", "bot@y.org"}        # thousands in practice
emails = ["ana@a.com", "bot@y.org", "ben@b.com"]
allowed = [e for e in emails if e not in banned]
print(allowed)     # ['ana@a.com', 'ben@b.com']
```

This is why dictionary keys and set items must be **immutable** values such
as strings, numbers or tuples: a list cannot be put in a set.

---

## Check yourself

1. What is `len({3, 1, 3, 2, 1})`?
2. `a = {1, 2, 3}`, `b = {2, 3, 4}`: what are `a & b` and `a - b`?
3. How do you turn a set of names into an alphabetical list?

<details>
<summary>Answers</summary>

1. `3`.
2. `{2, 3}` and `{1}`.
3. `sorted(names)`.

</details>
