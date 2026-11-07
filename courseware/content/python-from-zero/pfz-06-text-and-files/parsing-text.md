# Parsing Text

**Parsing** means turning a line of text into structured values: a time
`"14:05"` into a number of minutes, a log line into its date, level and
message. The recipe is always the same: clean, split, name the pieces,
convert them, and reject what does not fit.

<!-- notes: 30 minutes. Insist on the last step: a parser that silently
accepts garbage passes bad values downstream. Raising ValueError was seen in
module 3; normalize-phone in the check relies on it. split(maxsplit=...) is
the trick for parse-log-line. -->

---

## Split, unpack, convert

Everything read from text is a string, even `"31"`. Convert before you
compute.

```python
line = "Ana;31;1.68"
name, age, height = line.split(";")   # three pieces, three names
age = int(age)                        # 31
height = float(height)                # 1.68
print(f"{name} is {age}, {height} m") # Ana is 31, 1.68 m
```

Unpacking needs exactly as many names as pieces: with a line of four fields,
`name, age, height = ...` raises `ValueError: too many values to unpack`.

---

## Practice: a time of day in minutes

Write `parse_time(text)` that takes a time written `"HH:MM"`, possibly with
spaces around it, and returns the number of minutes since midnight as an
`int`.
Example: `parse_time("14:05")` returns `845` (14 × 60 + 5), and
`parse_time("00:00")` returns `0`.

```mlarena:exercise id={{pfz-06-text-and-files}} key=parse-time
```

---

## Limiting the number of cuts

`split(sep, maxsplit)` stops after `maxsplit` cuts: the rest stays in one
piece. Useful when the last field may contain the separator.

```python
entry = "2026-11-06 Paid rent for November"
date, text = entry.split(" ", 1)
# date = '2026-11-06', text = 'Paid rent for November'

"a=b=c".split("=", 1)          # ['a', 'b=c']
"k = v".partition("=")         # ('k ', '=', ' v')
```

`split(maxsplit=2)` (no separator) cuts on whitespace at most twice.
`partition` always returns three parts: before, separator, after.

---

## Several records in one line

Split on the record separator first, then on the field separator.

```python
text = "rice=12; tea=3; jam=7"
stock = {}
for part in text.split(";"):
    item, qty = part.split("=")
    stock[item.strip()] = int(qty)
print(stock)          # {'rice': 12, 'tea': 3, 'jam': 7}
```

`strip()` after splitting removes the spaces that followed each `;`.

---

## Practice: key=value pairs

Write `key_values(text)` for a text made of `key=value` pairs separated by
`;`. Return a dictionary of the pairs, keys and values as strings with the
spaces around them removed. Ignore empty pieces, so a trailing `;` or an
empty text are fine.
Example: `key_values("name=Ana; age=31")` returns
`{"name": "Ana", "age": "31"}`.

```mlarena:exercise id={{pfz-06-text-and-files}} key=key-values
```

---

## Rejecting bad input

When the text does not have the expected shape, raise a `ValueError` with a
message that says why, instead of returning a wrong value.

```python
def parse_percent(text):
    text = text.strip()
    if not text.endswith("%"):
        raise ValueError(f"not a percentage: {text!r}")
    return float(text[:-1]) / 100

parse_percent(" 12.5% ")   # 0.125
parse_percent("12.5")      # ValueError: not a percentage: '12.5'
```

`int("abc")` and `float("")` already raise `ValueError` by themselves.

---

## Check yourself

1. What does `"10:30:15".split(":", 1)` return?
2. Why must you write `int(qty)` before adding quantities?
3. What happens with `a, b = "x".split(",")`?

<details>
<summary>Answers</summary>

1. `['10', '30:15']`.
2. `qty` is a string: `"3" + "4"` is `"34"`, not `7`.
3. `ValueError`: one piece for two names.

</details>
