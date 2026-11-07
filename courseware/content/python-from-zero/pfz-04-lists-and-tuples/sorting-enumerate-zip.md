# Sorting, enumerate and zip

Three tools make list code shorter and clearer: `sorted` with a `key` to choose
what to sort on, `enumerate` to get positions while looping, and `zip` to walk
over two lists side by side.

<!-- notes: 30 minutes. The key function is the new idea: show that sorted()
calls it once per item and sorts on the results. The tuple key (-score, name)
reappears in the top-n check exercise; do not give it away, show the
two-step reasoning on a different example (length then alphabet). -->

---

## Sorting on a key

`sorted(items, key=f)` sorts the items by the value `f(item)`, not by the
items themselves. The key is often a `lambda` (module 3).

```python
words = ["kiwi", "Banana", "fig", "apple"]
sorted(words)                    # ['Banana', 'apple', 'fig', 'kiwi']
sorted(words, key=len)           # ['fig', 'kiwi', 'apple', 'Banana']
sorted(words, key=str.lower)     # ['apple', 'Banana', 'fig', 'kiwi']

stock = [("rice", 12), ("tea", 3), ("jam", 7)]
sorted(stock, key=lambda item: item[1])
# [('tea', 3), ('jam', 7), ('rice', 12)]
```

Capital letters sort before lowercase ones, which is why `str.lower` helps.

---

## Sorting on two criteria

A key can return a tuple. Tuples compare item by item: the first value
decides, the second breaks ties.

```python
words = ["kiwi", "fig", "plum", "pear", "apple"]
sorted(words, key=lambda w: (len(w), w))
# ['fig', 'kiwi', 'pear', 'plum', 'apple']
```

Shortest first, and words of the same length in alphabetical order. To sort a
number in decreasing order inside such a tuple, use its negative: `-price`.
`reverse=True` reverses the whole order, every criterion at once.

---

## `enumerate`: the position and the item

`enumerate(items)` gives `(index, item)` pairs. `start=1` counts from 1, which
is what people expect in a ranking or a numbered list.

```python
podium = ["Ana", "Ben", "Cy"]
for rank, name in enumerate(podium, start=1):
    print(f"{rank}. {name}")
# 1. Ana
# 2. Ben
# 3. Cy
```

This replaces the error-prone `for i in range(len(podium)):` followed by
`podium[i]`.

---

## Practice: a numbered list

Write `numbered(names)` that returns a list of strings `"<rank>. <name>"`,
ranks starting at 1, one per name, in order.
Example: `numbered(["Ana", "Ben"])` returns `["1. Ana", "2. Ben"]`; an empty
list gives an empty list.

```mlarena:exercise id={{pfz-04-lists-and-tuples}} key=numbered
```

---

## `zip`: two lists side by side

`zip(a, b)` pairs the first item of `a` with the first of `b`, the second with
the second, and so on. It stops at the end of the shorter list.

```python
days = ["Mon", "Tue", "Wed"]
temps = [12, 15, 9]
for day, temp in zip(days, temps):
    print(f"{day}: {temp} C")
# Mon: 12 C
# Tue: 15 C
# Wed: 9 C
pairs = list(zip(days, temps))   # [('Mon', 12), ('Tue', 15), ('Wed', 9)]
```

---

## Practice: an order total

Write `order_total(prices, quantities)` where `prices[i]` is the unit price of
item `i` and `quantities[i]` the number bought. Return the total cost: the sum
of price times quantity over all items (`0` for empty lists).
Example: `order_total([2.5, 1.0, 4.0], [2, 3, 1])` returns `12.0`.

```mlarena:exercise id={{pfz-04-lists-and-tuples}} key=order-total
```

---

## Check yourself

1. Sort `["pear", "Fig", "apple"]` alphabetically, ignoring case.
2. What does `list(enumerate(["a", "b"]))` give?
3. What does `list(zip([1, 2, 3], ["x", "y"]))` give?

<details>
<summary>Answers</summary>

1. `sorted(["pear", "Fig", "apple"], key=str.lower)` gives
   `['apple', 'Fig', 'pear']`.
2. `[(0, 'a'), (1, 'b')]`.
3. `[(1, 'x'), (2, 'y')]`: zip stops at the shorter list.

</details>
