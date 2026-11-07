# while Loops

A `for` loop runs a known number of times. Sometimes you do not know in
advance how many turns you need: how many years until savings double, how
many halvings until a number reaches 1. A `while` loop repeats its block
**as long as** a condition stays `True`.

<!-- notes: 25 minutes. Two ideas: the body must change something the
condition depends on, otherwise the loop never ends; and the digit-peeling
pattern with % 10 and // 10, which the check's digit_sum uses. Show what the
checker answers when a loop never stops (a timeout after 5 seconds). -->

---

## `while`: repeat while true

```python
balance = 1000
years = 0
while balance < 2000:
    balance = balance * 1.07     # 7 % interest per year
    years = years + 1
print(years)                     # 11
```

Before each turn, Python tests the condition. If it is `True`, the block
runs, then Python tests again; if it is `False`, the loop ends and the
program continues after the block. If the condition is `False` from the
start, the block never runs.

Here nobody knows the answer, 11 years, before the loop runs: that is the
typical job of a `while` loop.

---

## A loop must make progress

The block must change something the condition depends on. This loop never
ends, because `balance` never changes:

```python
balance = 1000
years = 0
while balance < 2000:
    years = years + 1            # forgot to update balance
```

A loop that never ends is an **infinite loop**. On your computer you stop
it with Ctrl+C; in this course the checker stops your code after 5 seconds
and reports a timeout. When you see a timeout, look first at the condition
of your `while` and at the line that should move it towards `False`.

---

## Peeling off digits

`n % 10` is the last digit of a whole number, and `n // 10` removes it.
Repeating both, until nothing is left, visits every digit:

```python
n = 2026
while n > 0:
    print(n % 10)                # 6, then 2, then 0, then 2
    n = n // 10                  # 202, then 20, then 2, then 0
```

The loop stops when `n` reaches 0. The digits come out from right to left.
The same pattern counts the digits of a number, or adds them up.

---

## `while` or `for`?

- Use `for` when you can say what to go through: the numbers 1 to 100, the
  characters of a text.
- Use `while` when you can only say when to stop: until the balance
  reaches a target, until the number is 0.

Any `for` loop can be written as a `while` loop with a counter, but the
`for` version is shorter and cannot forget to update its counter:

```python
i = 1
while i <= 5:                    # same as: for i in range(1, 6):
    print(i)
    i = i + 1
```

---

## Practice: years until a target

Complete `years_to_reach(balance, rate, target)`. Each year the balance
grows by `rate` (`0.05` means 5 %): it is multiplied by `1 + rate`. Return
the number of years until the balance reaches the target. If it already
does, the answer is `0`. For example `years_to_reach(1000, 0.05, 2000)`
gives `15`, and `years_to_reach(100, 1.0, 200)` gives `1`.

```mlarena:exercise id={{pfz-02-decisions-and-loops}} key=years-to-reach
```

---

## Check yourself

1. How many times does the block of `while 10 < 5:` run?
2. Starting from `n = 100`, how many turns does `while n > 1: n = n // 2`
   make?
3. Which line is missing to make this loop end?
   `count = 10`, then `while count > 0: print(count)`.

<details>
<summary>Answers</summary>

1. Zero times: the condition is `False` from the start.
2. 6 turns: 50, 25, 12, 6, 3, 1.
3. `count = count - 1` inside the loop: without it `count` stays 10.

</details>
