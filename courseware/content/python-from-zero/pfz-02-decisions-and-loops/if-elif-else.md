# if, elif, else

Until now every line of a program ran, top to bottom. Real programs choose:
apply a discount only to members, print a warning only when stock runs low.
The `if` statement runs a block of code only when a condition is `True`,
and `elif` / `else` pick one path among several.

<!-- notes: 35 minutes. Three ideas: the colon + indented block, only the
first true branch of a chain runs, and the order of the tests matters.
The ticket exercise practises exactly the order of tests; the check's
grade_letter is the same pattern with five branches. -->

---

## `if`: run a block only when

```python
stock = 3
if stock < 5:
    print("Low stock: reorder")    # runs only when stock < 5
    print("Sent to the buyer")
print("Inventory checked")         # always runs
```

The line `if condition:` ends with a colon. The lines below it that are
**indented** (4 spaces) form its **block**: they run only when the condition
is `True`. The first line back at the left margin is after the `if`, and
runs in every case.

The condition is any expression that gives a boolean: a comparison, or a
combination with `and`, `or`, `not`.

---

## Indentation is part of the code

In Python the indentation is not decoration: it says which lines belong to
the block.

```python
temperature = 25
if temperature < 0:
    print("Freezing")
    print("Roads may be icy")      # inside the if: not printed
print("Have a nice day")           # outside: printed
```

Move the last `print` four spaces to the right and it joins the block: it is
no longer printed when the temperature is 25. Mixed or missing indentation
gives an `IndentationError`. The editor indents for you after a line ending
with `:`; to leave a block, delete the indentation.

---

## `else`: the other path

```python
balance, price = 20, 35
if balance >= price:
    print("Payment accepted")
    balance = balance - price
else:
    print("Insufficient funds")
print("Balance:", balance)         # Balance: 20
```

`else:` has no condition: its block runs when the `if` condition is
`False`. Exactly one of the two blocks runs, never both, never neither.

`print` can show several values separated by commas: it puts a space
between them.

---

## `elif`: more than two paths

```python
def shipping_cost(weight_kg):
    if weight_kg <= 1:
        return 5
    elif weight_kg <= 5:
        return 9
    elif weight_kg <= 20:
        return 15
    else:
        return 40
```

Python tests the conditions **in order** and runs the first block whose
condition is `True`; the rest of the chain is skipped. That is why the
second test can simply be `weight_kg <= 5`: when it is reached, we already
know that the weight is more than 1. `shipping_cost(3)` gives `9`.

A `return` ends the function at once, so here each branch gives back its
price and nothing after it runs.

---

## Order matters

Put the tests in the wrong order and some branches can never run:

```python
def shipping_cost(weight_kg):
    if weight_kg <= 20:
        return 15                  # catches 0.5 kg too
    elif weight_kg <= 1:
        return 5                   # never reached
    else:
        return 40
```

No error, just wrong prices. With a chain of `elif`, go from the narrowest
condition to the widest (or from the highest threshold down), and test the
boundaries: does a parcel of exactly 1 kg cost 5 or 9?

---

## Practice: which branch runs?

Without running it, what does this code print?

```python
temp = 25
if temp > 20:
    print("warm")
elif temp > 10:
    print("mild")
else:
    print("cold")
```

```mlarena:exercise id={{pfz-02-decisions-and-loops}} key=predict-elif
```

---

## Practice: ticket prices

A cinema charges 5 euros for children under 12, 7 euros for people aged 65
or more, and 10 euros for everyone else. Complete `ticket_price(age)` so
that it returns the price, with `if`, `elif` and `else`. For example
`ticket_price(30)` gives `10`, and a 12-year-old pays the full price.

```mlarena:exercise id={{pfz-02-decisions-and-loops}} key=ticket-price
```

---

## Check yourself

1. In a chain `if` / `elif` / `elif` / `else`, how many blocks can run?
2. What is wrong with `if price > 100` (no colon at the end)?
3. Rewrite `if is_member == True:` in a shorter way.

<details>
<summary>Answers</summary>

1. Exactly one: the first whose condition is `True`, or the `else`.
2. The colon is missing: Python reports a `SyntaxError`.
3. `if is_member:`. The condition is already a boolean.

</details>
