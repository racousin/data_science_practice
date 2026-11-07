# Running Python

A program is a list of instructions that a computer carries out one after the
other. Python is a language for writing those instructions in a form close to
plain English. This lesson runs a first program and shows how the exercises
of this course are checked, directly inside the lesson.

<!-- notes: 25 minutes. Goal: every student presses Check at least twice
(once failing, once passing) before the end of the lesson. Show the error
message on purpose: a red message is information, not a punishment. -->

---

## What Python does

Python reads your code from top to bottom and runs each line in turn. A line
can compute a value, store it under a name, or show something on the screen.

```python
print("Hello")        # shows: Hello
print(2 + 3)          # shows: 5
print("2 + 3")        # shows: 2 + 3
```

`print(...)` shows what is between its parentheses. Text goes between quotes
(`"Hello"`); without quotes, Python computes: `2 + 3` becomes `5`, but
`"2 + 3"` is just three characters of text that Python leaves alone.

Everything after `#` on a line is a **comment**: Python ignores it. Comments
are notes for the human reader. In this course they also show what a line
prints, as above. In later examples, a comment after a line without `print`
shows the value that line computes: to see it when you run the code, put the
line inside `print(...)`, because a value alone on a line is not shown.

---

## Where Python runs

You can run Python in several places:

- **in this course**: an editor sits under each exercise; your code is sent
  to a server that runs it and checks it, nothing to install;
- **in a notebook** such as Google Colab or Jupyter: you type code in cells
  and run them one by one, useful to experiment freely;
- **on your own computer**: install Python from python.org, then type
  `python3` in a terminal for an interactive prompt (`>>>`), or run a file
  with `python3 my_script.py`.

The language is the same everywhere. This course needs only the editor in
the lesson; a notebook is handy when you want to try ideas that are not an
exercise.

---

## When Python does not understand

Python is strict. A missing quote or parenthesis stops the program before it
starts, with a **SyntaxError**:

```python
print("Hello)
# SyntaxError: unterminated string literal (detected at line 1)
```

A name Python does not know stops it when it reaches that line, with a
**NameError**:

```python
prnt("Hello")
# NameError: name 'prnt' is not defined. Did you mean: 'print'?
```

Read the last line of an error first: it names the kind of error and, often,
the fix. The line number tells you where to look.

---

## How an exercise works

Each exercise in the lessons is a box with a title, a points badge, and an
editor that already contains some **starter code**.

1. Read the statement written above the box: it says what to write.
2. Type your code in the editor (it indents and colours code for you).
3. Press **Check** (or Ctrl+Enter). Within a second the server runs your
   code against hidden tests and answers:
   - **passed**: the box is marked *Solved*, and stays solved;
   - **failed**: a message says which test failed and what was expected,
     with the line of a syntax error marked in the editor.
4. Fix, and press Check again: there is no limit and no penalty.

**Starter code** restores the original code if you get lost. Some exercises
ask for a short answer (a text field) or a choice (buttons) instead of code.

---

## Practice and points

The badge on each box says what it is worth:

- **Practice** exercises (0 points) sit inside the lessons, right after the
  idea they practise. They do not count, but they are the best way to learn:
  do them all.
- **Scored** exercises sit in the last lesson of each module, the *Check*.
  The module is validated when you reach **70 %** of its points.

What your code prints is shown under the verdict (*Printed output*). Use it
to look inside your code: add a `print(...)` line, press Check, read what it
shows, then remove the line.

---

## Your first line of code

Write a single line that prints exactly this text, with its comma, capital
letters and exclamation mark:

```text
Hello, Python!
```

The text goes between quotes, inside `print(...)`. Then press **Check**.

```mlarena:exercise id={{pfz-01-first-steps}} key=hello-print
```

---

## Read before you run

Being able to predict what code does is half of programming. Without running
anything, what does this line show?

```python
print(2 + 3 * 4)
```

Python follows the usual rules of arithmetic: multiplication before
addition. Type the number that appears, then press **Check**.

```mlarena:exercise id={{pfz-01-first-steps}} key=predict-print
```

---

## Check yourself

1. What is the difference between `print(10 - 4)` and `print("10 - 4")`?
2. Your code fails with `NameError: name 'pirnt' is not defined`. What is
   wrong?
3. How many times may you press Check on a scored exercise?

<details>
<summary>Answers</summary>

1. The first computes and shows `6`; the second shows the text `10 - 4`.
2. `print` is misspelt: Python does not know the name `pirnt`.
3. As often as you like: there is no penalty, and a solved exercise stays
   solved.

</details>
