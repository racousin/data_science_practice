# String Methods

Text typed by people or exported by other programs is rarely clean: extra
spaces, mixed case, commas where you expect dots. Module 1 introduced
strings; this lesson collects the string methods that clean text and cut it
into pieces, the first step before any calculation on it.

<!-- notes: 30 minutes. Repeat that strings are immutable: every method
returns a new string, so the result must be stored. split() without an
argument versus split(" ") is the detail that matters most later (the
word-frequencies exercise of module 5 used it). -->

---

## Cleaning: case and spaces

```python
raw = "  Ana MARIA\n"
raw.strip()             # 'Ana MARIA'   spaces and line breaks at both ends
raw.strip().lower()     # 'ana maria'
raw.strip().upper()     # 'ANA MARIA'
raw.strip().title()     # 'Ana Maria'   first letter of each word
"ana maria".capitalize()  # 'Ana maria' first letter of the text only
"--42--".strip("-")     # '42'          strip given characters
```

`lstrip` and `rstrip` clean only the left or the right end. None of these
change `raw`: they return a new string, which you store
(`name = raw.strip()`).

---

## Searching and replacing

```python
line = "Order 1042: 3 x coffee beans"
"coffee" in line            # True
line.startswith("Order")    # True
line.endswith(".csv")       # False
line.find(":")              # 10, the index of the first ':' (-1 if absent)
line.count("e")             # 4
line.replace("coffee", "tea")  # 'Order 1042: 3 x tea beans'
"7,5".replace(",", ".")     # '7.5', a decimal comma made readable by float()
```

Testing characters: `"2026".isdigit()` is `True`, `"ab".isalpha()` is `True`,
`" ".isspace()` is `True`.

---

## Splitting and joining

`split` cuts a string into a list of pieces; `join` glues a list of strings
back together with a separator.

```python
"bread milk  eggs".split()      # ['bread', 'milk', 'eggs']
"bread milk  eggs".split(" ")   # ['bread', 'milk', '', 'eggs']
"12;15;9".split(";")            # ['12', '15', '9']
", ".join(["bread", "milk"])    # 'bread, milk'
" ".join("  too   many  spaces ".split())   # 'too many spaces'
```

`split()` without an argument splits on any run of whitespace and drops empty
pieces. `split(" ")` splits on each single space, so two spaces in a row give
an empty string.

---

## Practice: clean up a typed name

Write `clean_name(raw)` that returns the name with no spaces at either end,
exactly one space between words (tabs and line breaks count as spaces), and
each word with a capital first letter and the rest in lowercase. A text with
only spaces gives `""`.
Example: `clean_name("  aNA   maria ")` returns `"Ana Maria"`.

```mlarena:exercise id={{pfz-06-text-and-files}} key=clean-name
```

---

## Practice: predict a split

What does this code print? Type the output exactly as Python prints it.

```python
print("a,b,,c".split(","))
```

```mlarena:exercise id={{pfz-06-text-and-files}} key=predict-split
```

---

## Check yourself

1. What is `"  Hello  ".strip() + "!"`?
2. What does `"-".join(["2026", "11", "06"])` return?
3. A user typed `"12,50"` for a price. How do you get the float `12.5`?

<details>
<summary>Answers</summary>

1. `'Hello!'`.
2. `'2026-11-06'`.
3. `float("12,50".replace(",", "."))`.

</details>
