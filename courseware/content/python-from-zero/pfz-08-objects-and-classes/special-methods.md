# Special Methods

Methods whose names start and end with two underscores, such as `__init__`,
are **special methods** (or *dunder* methods). You rarely call them yourself:
Python calls them when you use `print`, `==`, `+`, `len` or `in` on your
objects. This lesson shows the most useful ones.

<!-- notes: 35 minutes. Show print(book) before and after adding __str__.
Stress that __add__ returns a NEW object and does not change self. -->

---

## Python calls them for you

Each operation on an object is translated into a special method call:

| You write | Python calls |
|---|---|
| `print(x)`, `str(x)`, f-string | `x.__str__()` |
| `x == y` | `x.__eq__(y)` |
| `x + y` | `x.__add__(y)` |
| `len(x)` | `x.__len__()` |
| `item in x` | `x.__contains__(item)` |

Defining one of these methods in your class gives your objects the matching
behaviour. Without it, Python uses a default or raises a `TypeError`.

---

## __str__ and __repr__

`__str__` returns the text shown to a user by `print`. `__repr__` returns a
text for the programmer, shown in the console and inside lists; when there
is no `__str__`, `print` uses `__repr__`.

```python
class Book:
    def __init__(self, title, pages):
        self.title = title
        self.pages = pages

    def __str__(self):
        return f"{self.title} ({self.pages} pages)"

    def __repr__(self):
        return f"Book({self.title!r}, {self.pages})"

print(Book("Dune", 412))       # Dune (412 pages)
```

In the console, or inside a list, the same book shows as `Book('Dune', 412)`:
that is `__repr__`, written so that it reads like the code that builds it.

---

## Practice: printing without __str__

Suppose the class `Book` above had neither `__str__` nor `__repr__`. What
would `print(Book("Dune", 412))` show?

```mlarena:exercise id={{pfz-08-objects-and-classes}} key=print-without-str
```

---

## __eq__: when are two objects equal?

By default, `==` between two objects of your class is `True` only if they
are the **same** object: `Book("Dune", 412) == Book("Dune", 412)` is `False`.
Add `__eq__` to say which attributes define equality:

```python
class Book:
    def __init__(self, title, pages):
        self.title = title
        self.pages = pages

    def __eq__(self, other):
        return self.title == other.title and self.pages == other.pages

Book("Dune", 412) == Book("Dune", 412)       # True
Book("Dune", 412) == Book("Emma", 474)       # False
```

`__eq__` receives the other object and returns `True` or `False`. Decide
which attributes define equality and compare all of them.

---

## __add__: combining two objects

`__add__` defines `+`. It returns a **new** object and leaves both operands
unchanged, as `+` does for numbers.

```python
class Duration:
    def __init__(self, minutes):
        self.minutes = minutes

    def __add__(self, other):
        return Duration(self.minutes + other.minutes)

    def __str__(self):
        return f"{self.minutes // 60} h {self.minutes % 60:02d}"

print(Duration(50) + Duration(25))       # 1 h 15
```

---

## __len__ and __contains__

A class that holds a collection can answer `len()` and `in`:

```python
class Playlist:
    def __init__(self):
        self.songs = []

    def add(self, song):
        self.songs.append(song)

    def __len__(self):
        return len(self.songs)

    def __contains__(self, song):
        return song in self.songs
```

With `p = Playlist()` and `p.add("Intro")`: `len(p)` is `1` and
`"Intro" in p` is `True`. `__len__` must return an `int`, `__contains__` a
`bool`.

---

## Practice: Money

Write the class `Money`:

- `Money(amount, currency)` stores `amount` and `currency`;
- `__str__` returns the amount with two decimals, a space and the currency:
  `str(Money(12.5, "EUR"))` is `"12.50 EUR"`;
- `__eq__` returns `True` when both the amount and the currency are equal:
  `Money(5, "EUR") == Money(5, "USD")` is `False`.

```mlarena:exercise id={{pfz-08-objects-and-classes}} key=money
```

---

## Check yourself

1. Which special method does `print(x)` call?
2. What does `==` compare when a class has no `__eq__`?
3. Should `__add__` change `self`?

<details>
<summary>Answers</summary>

1. `__str__`, or `__repr__` if there is no `__str__`.
2. Identity: it is `True` only if both sides are the very same object.
3. No: it returns a new object and leaves both operands unchanged.

</details>
