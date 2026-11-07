# Counting and Grouping

Two tasks come up again and again with data: count how often each value
appears (votes, words, product sales), and gather items into groups (orders
by customer, words by first letter). A dictionary does both, with a short loop
you will write many times.

<!-- notes: 35 minutes. The two patterns are the heart of the module check
(word-frequencies, group-by-initial, invert-dict). Write both patterns on the
board and leave them up. collections.Counter comes in module 9; here students
write the loop themselves. -->

---

## Counting with a dictionary

Start from an empty dictionary. For each item, add one to its count, starting
at 0 the first time it is seen.

```python
votes = ["tea", "coffee", "tea", "water", "tea"]
counts = {}
for vote in votes:
    counts[vote] = counts.get(vote, 0) + 1
print(counts)      # {'tea': 3, 'coffee': 1, 'water': 1}
```

`counts.get(vote, 0)` is the count so far, or 0 for a new item. Writing
`counts[vote] += 1` alone fails on the first vote with a `KeyError`.

---

## Practice: tally

Write `tally(items)` that returns a dictionary mapping each distinct item of
the list `items` to the number of times it appears. An empty list gives an
empty dictionary.
Example: `tally(["yes", "no", "yes", "yes"])` returns `{"yes": 3, "no": 1}`.

```mlarena:exercise id={{pfz-05-dicts-and-sets}} key=tally
```

---

## Reading the result

Once counted, the dictionary answers questions in one line.

```python
counts = {"tea": 3, "coffee": 1, "water": 1}
counts.get("juice", 0)               # 0: never voted
max(counts, key=counts.get)          # 'tea', the most frequent
ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
# [('tea', 3), ('coffee', 1), ('water', 1)]
sum(counts.values())                 # 5 votes in total
```

`counts.items()` gives `(item, count)` pairs, so the sorting tools of
module 4 apply directly.

---

## Grouping: a list per key

To group, each key maps to a **list**. Create the empty list the first time a
key is seen, then append.

```python
orders = [("ana", 12.5), ("ben", 8.0), ("ana", 4.0)]
by_customer = {}
for customer, amount in orders:
    if customer not in by_customer:
        by_customer[customer] = []
    by_customer[customer].append(amount)
print(by_customer)   # {'ana': [12.5, 4.0], 'ben': [8.0]}
```

`by_customer[customer] = [amount]` would be a bug: it replaces the list each
time, so only the last order would remain.

---

## `setdefault`: the same in one line

`d.setdefault(key, [])` returns the list stored under `key`, creating an empty
one first if needed.

```python
orders = [("ana", 12.5), ("ben", 8.0), ("ana", 4.0)]
by_customer = {}
for customer, amount in orders:
    by_customer.setdefault(customer, []).append(amount)

totals = {c: sum(a) for c, a in by_customer.items()}
print(totals)        # {'ana': 16.5, 'ben': 8.0}
```

The last line is a **dict comprehension**: `{key: value for ...}` builds a
dictionary the way a list comprehension builds a list.

---

## Check yourself

1. Why does `counts[x] += 1` fail on a new `x`?
2. What is the grouping bug in `groups[k] = [item]` inside a loop?
3. Write a dict comprehension that maps each word of `["tea", "milk"]` to
   its length.

<details>
<summary>Answers</summary>

1. It reads `counts[x]` first, and the key does not exist yet: `KeyError`.
2. It replaces the group each time instead of adding to it.
3. `{w: len(w) for w in ["tea", "milk"]}` gives `{'tea': 3, 'milk': 4}`.

</details>
