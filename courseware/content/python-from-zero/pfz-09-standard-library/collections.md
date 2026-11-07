# collections

The module `collections` provides containers that do common jobs in one line:
counting things, grouping them, keeping the last few items. This lesson
covers `Counter` and `defaultdict`, the two you will use most, and briefly
`namedtuple` and `deque`.

<!-- notes: 30 minutes. Start from the hand-written counting loop of module 5
and replace it with Counter: students see what the library saves them. -->

---

## Counter: counting in one line

In module 5 you counted with a dictionary and a loop. `Counter` does it for
you, from any list or string:

```python
from collections import Counter

sales = ["tea", "coffee", "tea", "juice", "tea", "coffee"]
counts = Counter(sales)
counts                  # Counter({'tea': 3, 'coffee': 2, 'juice': 1})
counts["tea"]           # 3
counts["water"]         # 0: no KeyError for a missing item
counts.most_common(2)   # [('tea', 3), ('coffee', 2)]
```

`most_common(n)` returns the `n` most frequent items as `(item, count)`
pairs, most frequent first; items with equal counts keep the order in which
they were first seen.

---

## Counter is a dictionary

A `Counter` behaves like a dictionary: `counts.items()`, `counts.keys()` and
`for item in counts` all work. Two counters can be added:

```python
week1 = Counter({"tea": 3, "coffee": 2})
week2 = Counter({"tea": 1, "juice": 4})
week1 + week2           # Counter({'tea': 4, 'juice': 4, 'coffee': 2})
dict(week1)             # {'tea': 3, 'coffee': 2}
```

When a function must return a plain dictionary, convert with `dict(...)`.

---

## Practice: best_seller

Write `best_seller(sales)` that takes a list of product names, one per item
sold, and returns the name sold most often. On a tie, return the one seen
first. Use `Counter`. Example:
`best_seller(["tea", "coffee", "tea"])` is `"tea"`.

```mlarena:exercise id={{pfz-09-standard-library}} key=best-seller
```

---

## defaultdict: grouping without checks

Grouping with a plain dictionary needs a test for the first item of each
group. A `defaultdict` creates the missing value for you:

```python
from collections import defaultdict

orders = [("ana", "pen"), ("bob", "ink"), ("ana", "pad")]
by_client = defaultdict(list)       # a missing key starts as []
for client, item in orders:
    by_client[client].append(item)

dict(by_client)       # {'ana': ['pen', 'pad'], 'bob': ['ink']}
```

`defaultdict(int)` starts missing keys at `0`, handy for sums;
`defaultdict(list)` at an empty list, for groups.

---

## Practice: group_by_length

Write `group_by_length(words)` that returns a dictionary mapping each word
length to the list of words of that length, in their original order. Use a
`defaultdict(list)` and return a plain `dict`. Example:
`group_by_length(["fig", "kiwi", "yam"])` is
`{3: ["fig", "yam"], 4: ["kiwi"]}`.

```mlarena:exercise id={{pfz-09-standard-library}} key=group-by-length
```

---

## namedtuple and deque

```python
from collections import namedtuple, deque

Point = namedtuple("Point", ["x", "y"])
p = Point(3, 4)
p.x, p[1]                 # (3, 4): by name or by position

recent = deque(maxlen=3)  # keeps only the last 3 items
for temp in [18, 19, 21, 22, 20]:
    recent.append(temp)
list(recent)              # [21, 22, 20]
```

A `namedtuple` is a tuple whose fields have names: lighter than a class for
simple records. A `deque` with `maxlen` drops the oldest item when full.

---

## Check yourself

1. What does `Counter("banana")["a"]` return?
2. What does a `defaultdict(list)` do when you read a missing key?
3. How do you turn a `Counter` into a plain dictionary?

<details>
<summary>Answers</summary>

1. `3`: a string is counted letter by letter.
2. It creates the key with an empty list as its value, then returns that
   list.
3. `dict(counter)`.

</details>
