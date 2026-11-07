# Check — Module 2

Six exercises on decisions and loops. Each is worth 1 point, except the
Collatz steps (2 points): 7 points in all. Press Check as often as you like;
a solved exercise stays solved. The module counts as validated at **70 %**,
that is 5 points out of 7.

<!-- notes: 60 minutes. Expected sticking points: grade_letter (the order of
the tests and >= at each boundary), fizzbuzz (test 15 before 3 and 5; print,
do not return), digit_sum (while n > 0, not n > 9), collatz (counting the
steps, not the values). A timeout means a while loop that never ends. -->

## 1. A letter grade

Complete `grade_letter(score)` for a score between 0 and 100 (it may have
decimals). Return `"A"` for 90 and above, `"B"` from 80 to under 90, `"C"`
from 70 to under 80, `"D"` from 60 to under 70, and `"F"` below 60. For
example `grade_letter(85)` gives `"B"` and `grade_letter(90)` gives `"A"`.

```mlarena:exercise id={{pfz-02-decisions-and-loops}} key=grade-letter
```

## 2. FizzBuzz

Complete `fizzbuzz(n)` so that it **prints** one line for each number from
1 to `n` included: `FizzBuzz` if the number is divisible by both 3 and 5,
`Fizz` if it is divisible by 3 only, `Buzz` if by 5 only, and the number
itself otherwise. The function returns nothing. `fizzbuzz(5)` prints:

```text
1
2
Fizz
4
Buzz
```

```mlarena:exercise id={{pfz-02-decisions-and-loops}} key=fizzbuzz
```

## 3. The sum of the digits

Complete `digit_sum(n)` so that it returns the sum of the digits of the whole
number `n` (0 or more), using a `while` loop with `% 10` and `// 10`. For
example `digit_sum(1234)` gives `10` (1 + 2 + 3 + 4) and `digit_sum(0)`
gives `0`.

```mlarena:exercise id={{pfz-02-decisions-and-loops}} key=digit-sum
```

## 4. Count the vowels

Complete `count_vowels(text)` so that it returns how many of the letters
`a`, `e`, `i`, `o`, `u` the text contains, in lowercase or capitals (`y` is
not counted). For example `count_vowels("Hello World")` gives `3` and
`count_vowels("AEIOU aeiou")` gives `10`.

```mlarena:exercise id={{pfz-02-decisions-and-loops}} key=count-vowels
```

## 5. Collatz steps (2 points)

Start from a whole number `n` of at least 1. If it is even, halve it; if it
is odd, replace it by `3 * n + 1`. Repeat until it reaches 1. Complete
`collatz_steps(n)` so that it returns the number of steps taken. For
example, from 6: 6 → 3 → 10 → 5 → 16 → 8 → 4 → 2 → 1, so
`collatz_steps(6)` gives `8`; `collatz_steps(1)` gives `0`.

```mlarena:exercise id={{pfz-02-decisions-and-loops}} key=collatz-steps
```

## 6. Fix the bug

The function `sum_up_to(n)` in the editor should return `1 + 2 + ... + n`
(and `0` when `n` is 0), but it gives wrong results: `sum_up_to(4)` returns
`6` instead of `10`. Find the bug and fix it.

```mlarena:exercise id={{pfz-02-decisions-and-loops}} key=fix-range
```
