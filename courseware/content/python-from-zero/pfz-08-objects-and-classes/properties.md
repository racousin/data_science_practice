# Properties

An attribute can be read and changed by any code, including code that puts
an impossible value in it. A **property** is a method that looks like an
attribute: it can compute a value on the fly, or check every new value
before storing it.

<!-- notes: 25 minutes. Start from the broken example (a negative price) and
let students propose a fix before showing the setter. The scored Temperature
exercise is this lesson's setter pattern with a different limit. -->

---

## The problem

```python
class Product:
    def __init__(self, name, price):
        self.name = name
        self.price = price

pen = Product("pen", 1.5)
pen.price = -3          # accepted: nothing stops it
```

A negative price makes no sense, and the mistake will only show later, far
from the line that caused it. We want the object to refuse the bad value at
the moment it is set. We also often want values that are **computed** from
other attributes and stay up to date when those change.

---

## A computed property

`@property` above a method turns it into a read-only attribute: you write
`basket.total`, without parentheses, and Python runs the method.

```python
class Basket:
    def __init__(self):
        self.prices = []

    @property
    def total(self):
        return sum(self.prices)

basket = Basket()
basket.prices.append(2.5)
basket.prices.append(4.0)
basket.total            # 6.5
```

The value is computed at each read, so it is never out of date. Storing it
once in `__init__` would be wrong as soon as `prices` changes.

---

## Practice: Circle

Write the class `Circle`:

- `Circle(radius)` stores `radius`;
- `diameter` is a property: twice the radius;
- `area` is a property: `math.pi * radius ** 2` (import `math`).

Both are read without parentheses: `Circle(2).diameter` is `4`. After
`c.radius = 3`, `c.diameter` must be `6`: compute it in the property.

```mlarena:exercise id={{pfz-08-objects-and-classes}} key=circle-properties
```

---

## A setter that checks values

A property can also have a **setter**, run on every assignment. The value
itself is stored under another name, by convention with a leading `_`:

```python
class Product:
    @property
    def price(self):                 # runs on: pen.price
        return self._price

    @price.setter
    def price(self, value):          # runs on: pen.price = value
        if value < 0:
            raise ValueError("a price cannot be negative")
        self._price = value
```

The getter and the setter have the same name, `price`. The getter is marked
`@property`; the setter is marked `@price.setter`, after the getter.

---

## The constructor uses the setter

The class still needs an `__init__`. It assigns `self.price`, the property,
not `self._price`, so that the starting value is checked too:

```python
    def __init__(self, name, price):     # inside class Product
        self.name = name
        self.price = price               # goes through the setter

pen = Product("pen", 1.5)
pen.price = -3          # ValueError: a price cannot be negative
Product("ink", -1)      # ValueError as well
```

Writing `self._price = price` in `__init__` would skip the check: an
impossible value could still enter through the constructor.

---

## Conventions

- `self._price`: the leading underscore means "internal, do not use from
  outside the class". Python does not enforce it; it is a convention.
- A property with no setter is **read-only**: `basket.total = 10` raises
  `AttributeError`.
- Use a property when reading should look like an attribute and is cheap to
  compute. A method with parentheses says "this does some work".

---

## Check yourself

1. How do you read a property called `total`: `basket.total` or
   `basket.total()`?
2. Why does `__init__` assign `self.price` rather than `self._price`?
3. What happens when you assign to a property that has no setter?

<details>
<summary>Answers</summary>

1. `basket.total`, without parentheses.
2. So that the value given to the constructor is checked by the setter too.
3. Python raises an `AttributeError`: the property is read-only.

</details>
