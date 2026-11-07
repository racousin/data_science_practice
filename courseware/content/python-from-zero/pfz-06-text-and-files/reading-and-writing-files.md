# Reading and Writing Files

Variables disappear when a program stops. A **file** keeps data between runs
and lets programs exchange it: a list of scores, a log, a report. This lesson
shows how to write text to a file, read it back, and add to it without losing
what is already there.

<!-- notes: 35 minutes. Always use `with`. The three modes r / w / a are the
key idea; demonstrate that "w" empties the file before writing. Explain the
given save_text helper before the count-lines practice: the platform cannot
put files in the student's folder, so the student's own code writes them. -->

---

## Writing a file

`open(path, "w")` opens a file for writing; `with` closes it automatically at
the end of the block.

```python
with open("shopping.txt", "w") as f:
    f.write("bread\n")
    f.write("milk\n")
```

`write` adds exactly the text you give it, nothing more: without `"\n"` the
two words would end up on one line, `breadmilk`. The path `"shopping.txt"` is
relative: the file is created in the folder where the program runs.

---

## Reading a file

`open(path)` opens for reading (mode `"r"`, the default). A `for` loop gives
the file line by line, each line **with** its `"\n"`.

```python
with open("shopping.txt") as f:
    text = f.read()            # the whole file: 'bread\nmilk\n'

with open("shopping.txt") as f:
    for line in f:
        print(line.strip())    # strip() removes the '\n'
# bread
# milk
```

Opening a file that does not exist for reading raises `FileNotFoundError`.
`f.read().splitlines()` gives the lines as a list, without the `"\n"`.

---

## The three modes

| Mode | If the file exists | If it does not |
|---|---|---|
| `"r"` read | read from the start | `FileNotFoundError` |
| `"w"` write | **emptied**, then written | created |
| `"a"` append | written **at the end** | created |

```python
with open("log.txt", "a") as f:
    f.write("2026-11-06 backup done\n")   # one more line, old ones kept
```

Use `"w"` to produce a file from scratch (a report), `"a"` to add to a
growing file (a log). A rarer fourth mode, `"x"`, creates a new file and
raises `FileExistsError` if the file already exists.

---

## Practice: write lines to a file

Write `save_lines(lines, path)` that writes each string of the list `lines`
to the file `path`, one per line: each string followed by `"\n"`. An empty
list gives an empty file. The check then reads the file back.
Example: `save_lines(["bread", "milk"], "shopping.txt")` creates a file
holding `"bread\nmilk\n"`.

```mlarena:exercise id={{pfz-06-text-and-files}} key=save-lines
```

---

## How the reading exercises get their files

On the platform your code runs in a fresh, empty folder, so there is no file
to read until your code writes one. The starters of the reading exercises
therefore contain a small function marked **given, do not change**:

```python
def save_text(path, text):
    with open(path, "w") as f:
        f.write(text)
```

The check calls your `save_text` to create several test files, then calls
your reading function on each path. Keep `save_text` as it is and write the
other function below it.

---

## Practice: count the non-blank lines

Write `count_lines(path)` that returns the number of lines of the file
`path` that are not blank (a blank line is empty or holds only spaces). A
last line without `"\n"` still counts. Keep the given `save_text` in your
code.
Example: for a file holding `"a\n\n   \nb\n"`, `count_lines(path)` returns `2`.

```mlarena:exercise id={{pfz-06-text-and-files}} key=count-lines
```

---

## Check yourself

1. You open an existing report with `"w"` and write one line. What is left
   of the old content?
2. Why does `for line in f: print(line)` show empty lines between the
   lines of the file?
3. Which mode do you use to add an entry to a diary file?

<details>
<summary>Answers</summary>

1. Nothing: `"w"` empties the file first.
2. Each `line` ends with `"\n"` and `print` adds another one; print
   `line.strip()` or `line.rstrip("\n")`.
3. `"a"`.

</details>
