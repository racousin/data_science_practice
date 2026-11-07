# Check — Module 8

Six exercises on classes. Each is worth 1 point, except *Fraction* (2 points):
7 points in all. Press **Check** as often as you like: there is no penalty,
and a solved exercise stays solved. The module counts as validated at
**70 %**, that is 5 points out of 7.

<!-- notes: 7 points in total, 5 needed. The checker builds the students'
objects and calls their methods; it compares two objects only through the
student's own __eq__, so a missing __eq__ shows up as "should be True". -->

---

## 1. BankAccount

Write the class `BankAccount`:

- `BankAccount(owner, balance=0)` stores `owner` and `balance`;
- `deposit(amount)` adds `amount` to the balance and returns the new
  balance; it raises `ValueError` if `amount` is 0 or negative;
- `withdraw(amount)` subtracts `amount` and returns the new balance; it
  raises `ValueError` if `amount` is 0 or negative, or larger than the
  balance (withdrawing the whole balance is allowed). A refused operation
  leaves the balance unchanged.

Example: `BankAccount("Ana", 50).withdraw(20)` returns `30`.

```mlarena:exercise id={{pfz-08-objects-and-classes}} key=bank-account
```

---

## 2. Fraction (2 points)

Write the class `Fraction` for exact fractions such as 3/4:

- `Fraction(num, den)` raises `ValueError` if `den` is 0. Otherwise it stores
  the reduced fraction in the attributes `num` and `den`: divide both by
  their greatest common divisor (`math.gcd`), and keep `den` positive
  (`Fraction(3, -6)` stores `num=-1`, `den=2`; `Fraction(0, 5)` stores 0/1);
- `__add__(other)` returns a **new** reduced `Fraction`, the sum
  (a/b + c/d = (ad + cb) / bd);
- `__eq__(other)` is `True` when both fractions are equal:
  `Fraction(1, 2) == Fraction(2, 4)`;
- `__str__` returns `"num/den"`: `str(Fraction(6, 8))` is `"3/4"`, and
  `str(Fraction(4, 2))` is `"2/1"`.

```mlarena:exercise id={{pfz-08-objects-and-classes}} key=fraction
```

---

## 3. Temperature

Write the class `Temperature` with a property `celsius` that refuses
temperatures below absolute zero:

- `Temperature(celsius)` stores the temperature through the property's
  setter, so `Temperature(-274)` raises `ValueError`;
- assigning `t.celsius = value` raises `ValueError` if `value` is below
  `-273.15` and leaves the temperature unchanged; `-273.15` itself is
  allowed;
- `fahrenheit` is a read-only property: `celsius * 9 / 5 + 32`.

Example: `Temperature(25).fahrenheit` is `77.0`.

```mlarena:exercise id={{pfz-08-objects-and-classes}} key=temperature
```

---

## 4. Rectangle and Square

Write the class `Rectangle`:

- `Rectangle(width, height)` stores `width` and `height`;
- `area()` and `perimeter()` return the area and the perimeter;
- `__str__` returns `"Rectangle(3, 4)"` for `Rectangle(3, 4)`.

Then write `Square`, a subclass of `Rectangle`: `Square(side)` calls the
parent's `__init__` with `side` as width and height, reuses `area()` and
`perimeter()` without redefining them, and overrides `__str__` to return
`"Square(5)"` for `Square(5)`. Example: `Square(5).area()` is `25`.

```mlarena:exercise id={{pfz-08-objects-and-classes}} key=rectangle-square
```

---

## 5. Inventory

Write the class `Inventory`, a stock of items with their quantities:

- `Inventory()` starts empty; each inventory has its own items;
- `add(item, quantity=1)` adds `quantity` units of `item`;
- `count(item)` returns the quantity of `item`, `0` if it is not there;
- `len(inv)` (`__len__`) is the number of **different** items;
- `item in inv` (`__contains__`) is `True` if the item is there;
- the class method `Inventory.from_list(items)` returns a new `Inventory`
  where each name of the list `items` counts once per occurrence.

Example: `Inventory.from_list(["apple", "pear", "apple"])` has
`count("apple") == 2` and a length of `2`.

```mlarena:exercise id={{pfz-08-objects-and-classes}} key=inventory
```

---

## 6. What does this print?

```python
class Basket:
    items = []

    def add(self, item):
        self.items.append(item)

a = Basket()
b = Basket()
a.add("apple")
b.add("pear")
print(len(a.items))
```

Without running it, what does the last line print?

```mlarena:exercise id={{pfz-08-objects-and-classes}} key=shared-list
```
