# Booleans and Comparisons

Is the shop open? Is the temperature below zero? Is this year a leap year?
Questions with a yes or no answer have their own type in Python: the
**boolean**, `True` or `False`. This lesson builds booleans with comparisons
and combines them with `and`, `or` and `not`.

<!-- notes: 25 minutes. Insist on = (assignment) versus == (comparison), and
on the fact that a comparison is a value you can store and return. The leap
year exercise of the check is the payoff of the and/or section. -->

---

## Comparisons give a boolean

```python
temperature = -3
temperature < 0          # True
temperature == 0         # False
temperature != 0         # True
is_freezing = temperature < 0
print(is_freezing)       # True
```

The six comparison operators are `==` (equal), `!=` (not equal), `<`, `<=`,
`>` and `>=`. A comparison is a value like any other: it can be stored in a
variable, printed, or returned by a function.

Do not confuse `=`, which stores a value, with `==`, which asks a question.
`temperature = 0` changes the variable; `temperature == 0` only compares.

---

## Comparing numbers and text

```python
3 == 3.0                 # True  : same value, int or float
0.1 + 0.2 == 0.3         # False : the float error of the last lesson
round(0.1 + 0.2, 2) == 0.3   # True
"apple" == "Apple"       # False : capitals count
"apple" < "banana"       # True  : alphabetical order
```

Never compare two computed floats with `==`: round them first, or test that
their difference is small, as in `abs(a - b) < 1e-9` (`abs` gives the
absolute value, and `1e-9` is scientific notation for 0.000000001).

Text compares letter by letter, in alphabetical order, with all capitals
before all lowercase letters: `"Zoe" < "adam"` is `True`.

---

## `and`, `or`, `not`

```python
age, has_ticket = 16, True
age >= 18 and has_ticket       # False: and needs both
age >= 18 or has_ticket        # True : or needs at least one
not has_ticket                 # False: not flips the value
```

The first line assigns two variables at once: `age` gets `16` and
`has_ticket` gets `True`, in order. The lessons use this shortcut now and
then.

`and` is `True` only when both sides are `True`; `or` is `True` when at
least one side is. `not` comes first, then `and`, then `or`: use parentheses
whenever you mix `and` and `or`, so the reader does not have to remember.

```python
day, hour = "Sunday", 11
is_open = day != "Sunday" and (9 <= hour < 19)    # False
```

---

## Chained comparisons and remainders

Python reads `9 <= hour < 19` as `9 <= hour and hour < 19`: a range check
written as in mathematics.

Many yes/no questions about whole numbers use the remainder `%`:

```python
n = 2026
n % 2 == 0               # True : n is even
n % 10 == 6              # True : n ends with 6
n % 100 == 0             # False: n is not a whole century
```

`n % k == 0` means "n is divisible by k". Combined with `and`, `or` and
`not`, it answers questions such as "divisible by 4 but not by 100".

---

## Practice: a comparison as a result

Complete `is_adult(age)` so that it returns `True` when `age` is 18 or more,
and `False` otherwise. The result is the comparison itself: no `if` is
needed. Watch the edge case: `is_adult(18)` must be `True`.

```mlarena:exercise id={{pfz-01-first-steps}} key=is-adult
```

---

## Practice: predict a chained comparison

Using what you know about chained comparisons, what does this line show?

```python
print(3 < 5 < 4)
```

```mlarena:exercise id={{pfz-01-first-steps}} key=predict-chained
```

---

## Check yourself

1. What is the value of `not (5 > 3 and 2 > 4)`?
2. Write a boolean expression that is `True` when `n` is divisible by 3 or
   by 5.
3. Why is `x = 5 == 5` not an error, and what does `x` hold?

<details>
<summary>Answers</summary>

1. `True`: `5 > 3 and 2 > 4` is `False`, and `not False` is `True`.
2. `n % 3 == 0 or n % 5 == 0`.
3. `==` is computed first and gives `True`; `=` then stores `True` in `x`.

</details>
