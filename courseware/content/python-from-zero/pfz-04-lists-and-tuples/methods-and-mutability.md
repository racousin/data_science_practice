# List Methods and Mutability

Unlike a string, a list can be changed in place: you add items, remove them,
replace them. That makes lists convenient, and it also creates the most common
surprise of this module: two names that point to the same list.

<!-- notes: 35 minutes. Draw the "two labels on one box" picture for b = a
before the aliasing slide. The sort() choice question catches the classic
`prices = prices.sort()` bug; let students guess before revealing. -->

---

## Changing a list

You can replace one item by assigning to its index.

```python
basket = ["bread", "milk", "eggs"]
basket[1] = "oat milk"
print(basket)        # ['bread', 'oat milk', 'eggs']
```

A list is **mutable**: the same list now holds different values. A string or
a tuple is **immutable**: `"milk"[0] = "s"` is an error, and every string
method returns a new string instead.

---

## Adding and removing items

Methods are called with a dot, like string methods.

```python
basket = ["bread", "milk"]
basket.append("eggs")       # add at the end
basket.insert(0, "jam")     # add at position 0
basket.extend(["tea", "rice"])  # add every item of another list
basket.remove("milk")       # remove the first "milk"
last = basket.pop()         # remove and return the last item: 'rice'
print(basket)    # ['jam', 'bread', 'eggs', 'tea']
```

`remove` deletes only the **first** matching item and raises `ValueError` if
there is none. `basket.count("tea")` and `basket.index("tea")` count and find
items without changing the list.

---

## Building a new list with a loop

A safe pattern to filter a list: start from an empty list and `append` what
you keep. The original list is not touched.

```python
prices = [4.5, 12.0, 0.99, 25.0]
cheap = []
for price in prices:
    if price < 10:
        cheap.append(price)
print(cheap)     # [4.5, 0.99]
```

Do not remove items from a list while a `for` loop walks over it: the loop
moves on by position, so the item after each removed one is skipped.

---

## Practice: remove every occurrence

Write `remove_all(items, value)` that returns a **new** list containing the
items of `items` that are not equal to `value`, in their original order. Do
not change `items` itself.
Example: `remove_all([3, 1, 4, 1, 5], 1)` returns `[3, 4, 5]`.

```mlarena:exercise id={{pfz-04-lists-and-tuples}} key=remove-all
```

---

## Sorting: `sort()` and `sorted()`

```python
prices = [4.5, 12.0, 0.99]
cheapest_first = sorted(prices)   # a new list: [0.99, 4.5, 12.0]
print(prices)                     # unchanged: [4.5, 12.0, 0.99]
prices.sort(reverse=True)         # sorts prices itself, largest first
print(prices)                     # [12.0, 4.5, 0.99]
```

`sorted(x)` works on any sequence and returns a new list. `x.sort()` changes
the list in place.

---

## Practice: what does `sort()` return?

After `prices = [4.5, 12.0, 0.99]`, a student writes
`result = prices.sort()`. What is the value of `result`?

```mlarena:exercise id={{pfz-04-lists-and-tuples}} key=sort-returns
```

---

## Two names, one list

An assignment `b = a` does not copy a list: it gives the **same** list a second
name. A change made through one name is seen through the other.

```python
a = [1, 2, 3]
b = a            # b and a are the same list
b.append(4)
print(a)         # [1, 2, 3, 4]
c = a[:]         # a copy (also: list(a) or a.copy())
c.append(99)
print(a)         # [1, 2, 3, 4], the copy is independent
```

This sharing is called **aliasing**. The same happens when you pass a list to
a function: the function receives the list itself, so `items.append(...)`
inside it changes the caller's list.

---

## Check yourself

1. What is in `basket` after `basket = ["a", "b", "a"]` then
   `basket.remove("a")`?
2. Why is `prices = prices.sort()` a bug?
3. `x = [1, 2]`, `y = x`, `y[0] = 9`: what is `x`?

<details>
<summary>Answers</summary>

1. `["b", "a"]`: only the first `"a"` is removed.
2. `sort()` returns `None`, so `prices` loses its list. Write `prices.sort()`
   alone, or `prices = sorted(prices)`.
3. `[9, 2]`: `x` and `y` are the same list.

</details>
