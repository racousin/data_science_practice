# Strings and f-strings

Names, addresses, product codes, messages: much of the data a program
handles is text. Python stores text in **strings** (type `str`). This lesson
shows how to pick characters out of a string, clean it with methods, and
build new text with f-strings.

<!-- notes: 35 minutes. Indexing from 0 and the excluded end of a slice are
the two hard points: have students say the positions aloud. The format
specifiers :.2f and :02d are needed in the check (price-line,
seconds-to-hms). -->

---

## Writing strings

A string is text between double quotes `"..."` or single quotes `'...'`;
both mean the same.

```python
city = "Lyon"
message = 'It is 18 °C in ' + city     # + joins two strings
print(message)                         # It is 18 °C in Lyon
print("-" * 10)                        # ----------
len(city)                              # 4 : the number of characters
"yo" in city                           # True : "yo" appears in "Lyon"
```

`+` between strings **concatenates** (joins) them, `*` repeats a string, and
`in` tests whether a piece of text appears inside another. A number must be
converted before joining: `"Total: " + str(12)`.

---

## Indexing: one character

Each character has a position, its **index**, counted from **0**. Negative
indexes count from the end.

```python
word = "Python"
#       P  y  t  h  o  n
#       0  1  2  3  4  5
#      -6 -5 -4 -3 -2 -1
word[0]                 # 'P'
word[3]                 # 'h'
word[-1]                # 'n' : the last character
word[6]                 # IndexError: string index out of range
```

The last character of a string of length 6 is at index 5, or `-1`.

---

## Slicing: a piece of a string

`s[start:end]` takes the characters from `start` **included** to `end`
**excluded**. A missing bound means "from the beginning" or "to the end".

```python
code = "FR-75-2026"
code[0:2]               # 'FR'
code[3:5]               # '75'
code[:2]                # 'FR' : same as code[0:2]
code[6:]                # '2026'
code[-4:]               # '2026' : the last four characters
```

`end - start` is the length of the slice: `code[3:5]` has 2 characters.
A slice never fails: `code[6:100]` is simply `'2026'`.

---

## Practice: predict a slice

Without running it, what does this code show? Type the characters that
appear (without quotes).

```python
word = "Python"
print(word[1:4])
```

```mlarena:exercise id={{pfz-01-first-steps}} key=predict-slice
```

---

## String methods

A **method** is a function attached to a value, called with a dot.

```python
name = "  ada LOVELACE "
name.strip()            # 'ada LOVELACE'   : spaces removed at both ends
name.strip().lower()    # 'ada lovelace'
name.strip().title()    # 'Ada Lovelace'
"ada".upper()           # 'ADA'
"3,50".replace(",", ".")    # '3.50'
"ada"[0].upper()        # 'A'
```

Methods can be chained, as in `name.strip().lower()`. A string never
changes: `name.strip()` gives back a *new* string and leaves `name` as it
was. To keep the result, store it: `name = name.strip()`.

---

## f-strings: text with values inside

An **f-string** starts with `f` before the quote. Each `{...}` inside is
computed and replaced by its value.

```python
item, qty, price = "Pens", 3, 1.2
f"{qty} {item}"                  # '3 Pens'
f"Total: {qty * price} euros"    # 'Total: 3.5999999999999996 euros'
```

The second line shows the float error of the previous lessons. A **format**
after a colon fixes how a number is written:

```python
f"Total: {qty * price:.2f} euros"   # 'Total: 3.60 euros' : 2 decimals
f"{7:02d}"                          # '07' : int, at least 2 digits
f"{9.5:.1f} °C"                     # '9.5 °C'
```

---

## Practice: a temperature line

Complete `temperature_line(city, temp)` so that it returns the city, a colon
and a space, the temperature with exactly one decimal, then ` °C`.
For example `temperature_line("Oslo", 3.456)` gives `"Oslo: 3.5 °C"` and
`temperature_line("Cairo", 31)` gives `"Cairo: 31.0 °C"`. Use an f-string
with the format `.1f`.

```mlarena:exercise id={{pfz-01-first-steps}} key=temperature-line
```

---

## Check yourself

1. With `s = "2026-11-09"`, which slices give the year, the month and the
   day?
2. What does `f"{3.14159:.3f}"` give?
3. After `s = "hello"` and `s.upper()`, what does `s` hold?

<details>
<summary>Answers</summary>

1. `s[:4]` (`'2026'`), `s[5:7]` (`'11'`), `s[8:]` (`'09'`).
2. `'3.142'`: three decimals, rounded.
3. Still `'hello'`: `upper()` returns a new string, which was not stored.

</details>
