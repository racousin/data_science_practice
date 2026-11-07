# Check — Module 1

Six exercises on numbers, booleans and strings. Each is worth 1 point, except
the leap year (2 points): 7 points in all. Press Check as often as you like;
a solved exercise stays solved. The module counts as validated at **70 %**,
that is 5 points out of 7.

<!-- notes: 60 minutes. Expected sticking points: seconds-to-hms (minutes
must be reduced with % 3600 before // 60), is-leap-year (the 400 rule, and
the ban on if), price-line (the .2f format on both numbers). Every exercise
has been covered by a practice exercise of the module's lessons. -->

## 1. Celsius to Fahrenheit

Complete `c_to_f(celsius)` so that it returns the temperature in degrees
Fahrenheit: multiply by 9, divide by 5, then add 32. For example
`c_to_f(100)` gives `212.0` and `c_to_f(0)` gives `32.0`.

```mlarena:exercise id={{pfz-01-first-steps}} key=c-to-f
```

## 2. Seconds to hours, minutes, seconds

Complete `seconds_to_hms(seconds)`: compute `hours`, `minutes` (0 to 59) and
`secs` (0 to 59) from a whole number of seconds, with `//` and `%`. The
`return` line is given: it writes them as `H:MM:SS`. For example
`seconds_to_hms(3725)` gives `"1:02:05"` (1 hour, 2 minutes, 5 seconds).

```mlarena:exercise id={{pfz-01-first-steps}} key=seconds-to-hms
```

## 3. Leap years, without `if` (2 points)

A year is a leap year when it is divisible by 4, except the years divisible
by 100, which are leap years only when they are also divisible by 400.
So 2024 and 2000 are leap years; 2023 and 1900 are not.

Complete `is_leap_year(year)` so that it returns `True` or `False`, with a
single boolean expression using `%`, `and`, `or` (the keyword `if` is not
allowed).

```mlarena:exercise id={{pfz-01-first-steps}} key=is-leap-year
```

## 4. Initials

Complete `initials(first, last)` so that it returns the first letter of each
name in capitals, each followed by a dot. The names may be written in any
case: `initials("ada", "lovelace")` gives `"A.L."` and
`initials("Grace", "Hopper")` gives `"G.H."`.

```mlarena:exercise id={{pfz-01-first-steps}} key=initials
```

## 5. A receipt line

Complete `price_line(item, quantity, unit_price)` so that it returns a line
of a receipt: the item, a colon, the quantity, `x`, the unit price, `=`, and
the total (quantity times unit price). Both prices are written with exactly
two decimals. For example `price_line("Apples", 3, 0.5)` gives
`"Apples: 3 x 0.50 = 1.50"`.

```mlarena:exercise id={{pfz-01-first-steps}} key=price-line
```

## 6. Read the code

Without running it, what does this line show? Write the three values as
they appear, separated by spaces.

```python
print(7 // 2, 7 % 2, 0.1 + 0.2 == 0.3)
```

```mlarena:exercise id={{pfz-01-first-steps}} key=predict-operators
```
