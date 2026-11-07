# itertools and math

The module `math` holds the mathematical functions that the operators do not
cover. The module `itertools` builds sequences you would otherwise write
with nested loops: every pair, every ordering, every combination of choices.

<!-- notes: 30 minutes. Write out combinations of A, B, C by hand on the board
before running it; then permutations; then count both. -->

---

## math

```python
import math

math.sqrt(16)             # 4.0
math.floor(2.7), math.ceil(2.1)   # (2, 3)
math.isclose(0.1 + 0.2, 0.3)      # True: compare floats safely
math.dist((0, 0), (3, 4)) # 5.0: distance between two points
math.log10(1000)          # 3.0
math.factorial(5)         # 120
```

`math.isclose` is the safe way to compare two floats, which are rarely
exactly equal after a computation. `math.dist(p, q)` computes the
straight-line distance between two points given as `(x, y)` tuples or lists.

---

## Practice: distance

Write `distance(p, q)` that returns the straight-line distance between two
points `p` and `q`, each given as `(x, y)`, rounded to 2 decimals. Use
`math.dist` (or the square root of the sum of squared differences).
Example: `distance((0, 0), (3, 4))` is `5.0` and `distance((0, 0), (1, 1))`
is `1.41`.

```mlarena:exercise id={{pfz-09-standard-library}} key=distance
```

---

## combinations, permutations, product

```python
from itertools import combinations, permutations, product

list(combinations("ABC", 2))
# [('A', 'B'), ('A', 'C'), ('B', 'C')]: order does not matter
list(permutations("ABC", 2))
# [('A', 'B'), ('A', 'C'), ('B', 'A'), ('B', 'C'), ('C', 'A'), ('C', 'B')]
list(product(["S", "M"], ["red", "blue"]))
# [('S', 'red'), ('S', 'blue'), ('M', 'red'), ('M', 'blue')]
```

- `combinations(items, k)`: groups of `k` different items, each group once.
- `permutations(items, k)`: the same, but every order counts.
- `product(a, b)`: one item from each list, every way (nested loops).

They return iterators: wrap them in `list(...)` to see or return the result.

---

## Practice: match_schedule

In a tournament, every team plays every other team once. Write
`match_schedule(teams)` that returns the list of all matches as
`(team1, team2)` tuples, in the order `combinations` gives them. Example:
`match_schedule(["A", "B", "C"])` is
`[("A", "B"), ("A", "C"), ("B", "C")]`.

```mlarena:exercise id={{pfz-09-standard-library}} key=match-schedule
```

---

## accumulate and chain

```python
from itertools import accumulate, chain

daily_sales = [120, 80, 150, 90]
list(accumulate(daily_sales))      # [120, 200, 350, 440]: running totals

morning = ["tea", "coffee"]
evening = ["juice"]
list(chain(morning, evening))      # ['tea', 'coffee', 'juice']
```

`accumulate` gives the running total of a sequence; `chain` walks through
several sequences one after the other without building a new list first.

---

## Check yourself

1. How many matches does `combinations` give for 4 teams? And
   `permutations`?
2. Why use `math.isclose(a, b)` rather than `a == b` for floats?
3. What does `combinations(...)` return before you wrap it in `list`?

<details>
<summary>Answers</summary>

1. 6 combinations (4 × 3 / 2) and 12 permutations (4 × 3).
2. Floats are approximate: `0.1 + 0.2 == 0.3` is `False`, while
   `math.isclose(0.1 + 0.2, 0.3)` is `True`.
3. An iterator: it produces the tuples one by one, only when asked.

</details>
