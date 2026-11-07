# Classes and Methods

A **class** bundles data and the functions that work on that data into one
new type. You have used objects since module 1: a string knows how to
`upper()` itself, a list how to `append`. This lesson shows how to define
your own: attributes, `__init__`, methods and `self`.

<!-- notes: 35 minutes. Draw two Product objects on the board, each with its
own boxes for name, price, quantity, and an arrow from self to the object.
The class-attribute trap in the last section is the scored predict question. -->

---

## Objects you already use

Every value in Python is an **object**: it has a type, data, and **methods**,
functions attached to it that you call with a dot.

```python
name = "ada lovelace"
name.title()          # 'Ada Lovelace'
prices = [2.5, 1.0]
prices.append(4.0)    # the list changes itself
type(prices)          # <class 'list'>
```

`str` and `list` are **classes**; `name` and `prices` are **instances** of
them. A class is the blueprint, an instance is one object built from it.
With `class`, you write your own blueprints.

---

## Defining a class

A shop keeps, for each product, a name, a price and a quantity in stock.

```python
class Product:
    def __init__(self, name, price, quantity=0):
        self.name = name
        self.price = price
        self.quantity = quantity

pen = Product("pen", 1.5, 10)
ink = Product("ink", 4.0)
print(pen.name, pen.quantity)    # pen 10
print(ink.quantity)              # 0
```

Calling `Product(...)` creates a new object and runs `__init__` on it, the
**initialiser**. Each `self.name = ...` stores an **attribute** on that
object. `pen` and `ink` each have their own attributes.

---

## Methods and self

A **method** is a function written inside the class. Its first parameter,
`self` by convention, is the object the method is called on.

```python
class Product:
    def __init__(self, name, price, quantity=0):
        self.name = name
        self.price = price
        self.quantity = quantity

    def total_value(self):
        return self.price * self.quantity

pen = Product("pen", 1.5, 10)
pen.total_value()                # 15.0
```

`pen.total_value()` is a shortcut for `Product.total_value(pen)`: Python
passes `pen` as `self`. Inside a method, the object's data is always reached
through `self`: `self.price`, not `price`.

---

## Practice: what is self?

Suppose `Product` also has a method `def restock(self, amount):` (it comes in
the next section). In `pen.restock(5)`, Python calls `restock` with two
arguments. What does the parameter `self` receive?

```mlarena:exercise id={{pfz-08-objects-and-classes}} key=what-is-self
```

---

## Methods that change the object

A method can change the object's attributes. The change stays on the object
after the call:

```python
    def restock(self, amount):
        self.quantity += amount

pen.restock(5)
pen.quantity                     # 15
```

A common mistake is `quantity = self.quantity + amount`: this creates a local
variable that disappears when the method returns, and the object does not
change. To change an object, assign to `self.<attribute>`.

---

## Practice: a Product class

Write the class `Product`:

- `Product(name, price, quantity=0)` stores the three attributes `name`,
  `price` and `quantity`;
- `total_value()` returns `price * quantity`;
- `restock(amount)` adds `amount` to `quantity`.

Example: `Product("pen", 1.5, 10).total_value()` is `15.0`, and after
`restock(5)` it is `22.5`.

```mlarena:exercise id={{pfz-08-objects-and-classes}} key=product-class
```

---

## Class attributes

A variable written in the class body, outside any method, is a **class
attribute**: one value shared by all instances.

```python
class Product:
    vat_rate = 0.2                       # shared by every product

    def __init__(self, name, price):
        self.name = name                 # one per product
        self.price = price

    def price_with_vat(self):
        return self.price * (1 + self.vat_rate)
```

This is fine for a constant. For a list or a dictionary it is a trap: every
instance appends to the **same** list. Data that belongs to one object is
created in `__init__`, with `self.items = []`.

---

## Check yourself

1. What is the difference between a class and an instance?
2. Why does every method have `self` as its first parameter?
3. Where should a list that belongs to each object be created?

<details>
<summary>Answers</summary>

1. The class is the blueprint (`Product`); an instance is one object built
   from it (`Product("pen", 1.5)`), with its own attribute values.
2. Python passes the object the method is called on as the first argument;
   `self` is how the method reaches that object's data.
3. In `__init__`, as `self.items = []`, so that each object gets its own.

</details>
