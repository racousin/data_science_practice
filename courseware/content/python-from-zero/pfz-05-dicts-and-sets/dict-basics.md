# Dictionary Basics

A list finds a value by its position. Often you want to find it by a name
instead: the price of "milk", the phone number of "Ana", the stock of "rice".
A **dictionary** stores values under **keys** and looks them up directly.

<!-- notes: 30 minutes. Insist on two errors: d["missing"] raises KeyError,
and assigning to an existing key replaces its value (keys are unique). The
predict-dict question tests both. -->

---

## Keys and values

A dictionary (type `dict`) is written between braces, as `key: value` pairs.

```python
prices = {"bread": 1.20, "milk": 0.95, "eggs": 2.40}
prices["milk"]        # 0.95
len(prices)           # 3 pairs
"eggs" in prices      # True: `in` tests the KEYS
0.95 in prices        # False: 0.95 is a value, not a key
prices["jam"]         # KeyError: 'jam'
```

Keys are usually strings or numbers, and each key appears once. Values can be
anything, including lists and other dictionaries.

---

## Adding, changing, removing

Assigning to a key adds the pair if the key is new, and replaces the value if
it already exists.

```python
stock = {"apples": 4}
stock["pears"] = 2           # new key: added
stock["apples"] = 10         # existing key: value replaced
stock["apples"] += 1         # 11
del stock["pears"]           # removes the pair
print(stock)                 # {'apples': 11}
```

A dictionary keeps its pairs in the order they were first added.

---

## Practice: predict a dictionary update

What does this code print?

```python
stock = {"apples": 4, "pears": 2}
stock["kiwis"] = 5
stock["apples"] = stock["apples"] - 1
print(len(stock), stock["apples"])
```

```mlarena:exercise id={{pfz-05-dicts-and-sets}} key=predict-dict
```

---

## `get`: a lookup that does not fail

`d.get(key)` returns the value, or `None` when the key is missing.
`d.get(key, default)` returns `default` instead of `None`.

```python
prices = {"bread": 1.20, "milk": 0.95}
prices.get("milk")          # 0.95
prices.get("jam")           # None
prices.get("jam", 0.0)      # 0.0
```

Use `d[key]` when a missing key is a bug that should stop the program, and
`d.get(key, default)` when a missing key is a normal case.

---

## Practice: a price lookup

Write `price_of(prices, item, default=0.0)` where `prices` is a dictionary
item name to price. Return the price of `item`, or `default` when `item` is not
a key of `prices`.
Example: with `prices = {"bread": 1.2, "milk": 0.95}`,
`price_of(prices, "milk")` returns `0.95` and `price_of(prices, "jam", -1)`
returns `-1`.

```mlarena:exercise id={{pfz-05-dicts-and-sets}} key=price-of
```

---

## Looping over a dictionary

`for key in d` walks over the keys. `d.items()` gives `(key, value)` pairs,
`d.values()` the values alone.

```python
prices = {"bread": 1.20, "milk": 0.95, "eggs": 2.40}
for item, price in prices.items():
    print(f"{item:<6}{price:>6.2f}")
# bread   1.20
# milk    0.95
# eggs    2.40
total = sum(prices.values())       # 4.55
cheapest = min(prices, key=prices.get)   # 'milk'
```

`min(prices, key=prices.get)` compares the keys by their value: the key of
the smallest value.

---

## Check yourself

1. How do you test whether `"tea"` is a key of `prices`?
2. What is `{"a": 1, "a": 2}`?
3. When would you write `stock.get(item, 0)` rather than `stock[item]`?

<details>
<summary>Answers</summary>

1. `"tea" in prices`.
2. `{'a': 2}`: a key appears once, the last value wins.
3. When an item that is not in the stock is a normal case meaning
   "zero in stock", not an error.

</details>
