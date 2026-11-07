"""Python from Zero — Module 8 (objects and classes): the exercise set.

Practice exercises (points=0) are embedded in the module's lessons right after
the concept they practise; the scored ones (points >= 1) in its check lesson
(`content/python-from-zero/pfz-08-objects-and-classes/check.md`). Keys are the
lesson directives' `key=`.

The checks work on proxies: `student.cls("X")(...)` builds an object in the
student's process and hands back a handle. A check reads its attributes and
calls its methods (each an RPC that returns a plain value or another handle),
never uses a handle in an operator, compares two student objects only with
`student.eq(a, b)` (the student's `__eq__`), and calls the other dunders
explicitly: `p.call("__str__")`, `p.call("__add__", q)`, `p.call("__len__")`.
An assignment to an attribute is `p.call("__setattr__", "name", value)`, which
goes through a property's setter.
"""
from __future__ import annotations

import ast
import math

from exercisekit import Exercise


def class_def(code: str, name: str):
    """The `class name` statement of the student's code (asserts it exists)."""
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"Your code must define the class {name}.")


def base_names(code: str, name: str) -> list[str]:
    return [b.id for b in class_def(code, name).bases if isinstance(b, ast.Name)]


def method_names(code: str, name: str) -> list[str]:
    return [n.name for n in class_def(code, name).body if isinstance(n, ast.FunctionDef)]


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def must_raise(student, exc_name: str, call, what: str) -> None:
    """`call()` must raise `exc_name` in the student's process; `what` names the call."""
    try:
        with student.raises(exc_name):
            call()
    except AssertionError:
        raise AssertionError(f"{what}: expected a {exc_name}, but nothing was raised") from None


# --------------------------------------------------------------------------- #
# Practice 1 (classes and methods): a Product class
# --------------------------------------------------------------------------- #

PRODUCT_STARTER = """\
class Product:
    def __init__(self, name, price, quantity=0):
        ...

    def total_value(self):
        # price times quantity
        ...

    def restock(self, amount):
        # add amount to the quantity
        ...
"""

PRODUCT_SOLUTION = """\
class Product:
    def __init__(self, name, price, quantity=0):
        self.name = name
        self.price = price
        self.quantity = quantity

    def total_value(self):
        return self.price * self.quantity

    def restock(self, amount):
        self.quantity += amount
"""

PRODUCT_WRONG = [
    # restock changes a local variable, not the object
    PRODUCT_SOLUTION.replace("self.quantity += amount", "quantity = self.quantity + amount"),
    # forgets self: NameError
    PRODUCT_SOLUTION.replace("return self.price * self.quantity", "return price * quantity"),
]


def check_product(student):
    Product = student.cls("Product")
    pen = Product("pen", 1.5, 10)
    assert pen.name == "pen", f"Product('pen', 1.5, 10).name: expected 'pen', got {pen.name!r}"
    r = pen.total_value()
    assert r == 15.0, f"Product('pen', 1.5, 10).total_value(): expected 15.0, got {r!r}"
    pen.restock(5)
    assert pen.quantity == 15, f"after restock(5), quantity: expected 15, got {pen.quantity!r}"
    r = pen.total_value()
    assert r == 22.5, f"after restock(5), total_value(): expected 22.5, got {r!r}"
    ink = Product("ink", 4.0)
    assert ink.quantity == 0, f"Product('ink', 4.0).quantity: expected 0 (the default), got {ink.quantity!r}"
    assert pen.quantity == 15, "creating a second product must not change the first one"


# --------------------------------------------------------------------------- #
# Practice 2 (classes and methods): what is self? — choice
# --------------------------------------------------------------------------- #

SELF_CHOICES = [
    "the object the method is called on",
    "the class itself",
    "the first argument written between the parentheses of the call",
    "a keyword that makes the method private",
]


def check_self(answer: str):
    assert answer == SELF_CHOICES[0], (
        "In pen.restock(5), Python passes pen as self and 5 as amount: "
        "self is the object the method is called on"
    )


# --------------------------------------------------------------------------- #
# Practice 3 (special methods): print an object without __str__ — choice
# --------------------------------------------------------------------------- #

PRINT_CHOICES = [
    "<__main__.Book object at 0x7f3a2c1b9d50>",
    "Book",
    "Book(title='Dune', pages=412)",
    "an AttributeError",
]


def check_print(answer: str):
    assert answer == PRINT_CHOICES[0], (
        "Without __str__ or __repr__, Python prints the class name and the "
        "object's memory address"
    )


# --------------------------------------------------------------------------- #
# Practice 4 (special methods): Money with __str__ and __eq__
# --------------------------------------------------------------------------- #

MONEY_STARTER = """\
class Money:
    def __init__(self, amount, currency):
        self.amount = amount
        self.currency = currency

    def __str__(self):
        # "12.50 EUR": two decimals, a space, the currency
        ...

    def __eq__(self, other):
        # equal when both the amount and the currency are equal
        ...
"""

MONEY_SOLUTION = """\
class Money:
    def __init__(self, amount, currency):
        self.amount = amount
        self.currency = currency

    def __str__(self):
        return f"{self.amount:.2f} {self.currency}"

    def __eq__(self, other):
        return self.amount == other.amount and self.currency == other.currency
"""

MONEY_WRONG = [
    # no __eq__: two equal amounts are different objects
    "class Money:\n    def __init__(self, amount, currency):\n        self.amount = amount\n"
    "        self.currency = currency\n\n    def __str__(self):\n"
    "        return f'{self.amount:.2f} {self.currency}'\n",
    # compares the amounts only
    MONEY_SOLUTION.replace(" and self.currency == other.currency", ""),
    # no two decimals
    MONEY_SOLUTION.replace("{self.amount:.2f}", "{self.amount}"),
]


def check_money(student):
    Money = student.cls("Money")
    for amount, currency, text in [(12.5, "EUR", "12.50 EUR"), (3, "USD", "3.00 USD"),
                                   (0.1, "GBP", "0.10 GBP")]:
        r = Money(amount, currency).call("__str__")
        assert r == text, f"str(Money({amount}, {currency!r})): expected {text!r}, got {r!r}"
    assert student.eq(Money(5, "EUR"), Money(5, "EUR")), \
        "Money(5, 'EUR') == Money(5, 'EUR') should be True"
    assert not student.eq(Money(5, "EUR"), Money(5, "USD")), \
        "Money(5, 'EUR') == Money(5, 'USD') should be False: the currencies differ"
    assert not student.eq(Money(5, "EUR"), Money(6, "EUR")), \
        "Money(5, 'EUR') == Money(6, 'EUR') should be False"


# --------------------------------------------------------------------------- #
# Practice 5 (properties): Circle with computed properties
# --------------------------------------------------------------------------- #

CIRCLE_STARTER = """\
import math


class Circle:
    def __init__(self, radius):
        self.radius = radius

    # diameter: a property, twice the radius
    # area: a property, math.pi times the radius squared
"""

CIRCLE_SOLUTION = """\
import math


class Circle:
    def __init__(self, radius):
        self.radius = radius

    @property
    def diameter(self):
        return 2 * self.radius

    @property
    def area(self):
        return math.pi * self.radius ** 2
"""

CIRCLE_WRONG = [
    # computed once in __init__: stale after the radius changes
    "import math\n\n\nclass Circle:\n    def __init__(self, radius):\n"
    "        self.radius = radius\n        self.diameter = 2 * radius\n"
    "        self.area = math.pi * radius ** 2\n",
    # area is a method, not a property
    CIRCLE_SOLUTION.replace("    @property\n    def area", "    def area"),
]


def check_circle(student):
    Circle = student.cls("Circle")
    c = Circle(2)
    d = c.diameter
    assert is_number(d), "diameter must be a property: c.diameter, without parentheses"
    assert d == 4, f"Circle(2).diameter: expected 4, got {d!r}"
    a = c.area
    assert is_number(a), "area must be a property: c.area, without parentheses"
    assert math.isclose(a, math.pi * 4), f"Circle(2).area: expected {math.pi * 4:.4f}, got {a!r}"
    c.call("__setattr__", "radius", 3)
    assert c.diameter == 6, "after c.radius = 3, c.diameter should be 6: compute it in the property"
    assert math.isclose(c.area, math.pi * 9), f"after c.radius = 3, c.area should be {math.pi * 9:.4f}"


# --------------------------------------------------------------------------- #
# Practice 6 (inheritance): Employee and Manager
# --------------------------------------------------------------------------- #

MANAGER_STARTER = """\
class Employee:
    def __init__(self, name, monthly_salary):
        self.name = name
        self.monthly_salary = monthly_salary

    def annual_pay(self):
        return 12 * self.monthly_salary


class Manager(Employee):
    # __init__(self, name, monthly_salary, bonus)
    # annual_pay(): the employee's annual pay plus the bonus
    ...
"""

MANAGER_SOLUTION = """\
class Employee:
    def __init__(self, name, monthly_salary):
        self.name = name
        self.monthly_salary = monthly_salary

    def annual_pay(self):
        return 12 * self.monthly_salary


class Manager(Employee):
    def __init__(self, name, monthly_salary, bonus):
        super().__init__(name, monthly_salary)
        self.bonus = bonus

    def annual_pay(self):
        return super().annual_pay() + self.bonus
"""

MANAGER_WRONG = [
    # the bonus replaces the pay instead of adding to it
    MANAGER_SOLUTION.replace("return super().annual_pay() + self.bonus", "return self.bonus"),
    # forgets to call the parent __init__: no name, no salary
    MANAGER_SOLUTION.replace("        super().__init__(name, monthly_salary)\n", ""),
    # not a subclass: a copy of Employee
    MANAGER_SOLUTION.replace("class Manager(Employee):", "class Manager:").replace(
        "super().__init__(name, monthly_salary)",
        "self.name = name\n        self.monthly_salary = monthly_salary").replace(
        "super().annual_pay()", "12 * self.monthly_salary"),
]


def check_manager(student):
    assert "Employee" in base_names(student.code, "Manager"), \
        "Manager must inherit from Employee: class Manager(Employee):"
    Employee, Manager = student.cls("Employee"), student.cls("Manager")
    r = Employee("Ana", 2000).annual_pay()
    assert r == 24000, f"Employee('Ana', 2000).annual_pay(): expected 24000, got {r!r}"
    boss = Manager("Bob", 3000, 5000)
    assert boss.name == "Bob", "Manager('Bob', 3000, 5000).name should be 'Bob' (call the parent __init__)"
    r = boss.annual_pay()
    assert r == 41000, f"Manager('Bob', 3000, 5000).annual_pay(): expected 41000, got {r!r}"
    r = Manager("Eve", 2500, 0).annual_pay()
    assert r == 30000, f"Manager('Eve', 2500, 0).annual_pay(): expected 30000, got {r!r}"


# --------------------------------------------------------------------------- #
# Scored 1: BankAccount
# --------------------------------------------------------------------------- #

BANK_STARTER = """\
class BankAccount:
    def __init__(self, owner, balance=0):
        ...

    def deposit(self, amount):
        # refuse amount <= 0 with ValueError; return the new balance
        ...

    def withdraw(self, amount):
        # refuse amount <= 0 or more than the balance with ValueError;
        # return the new balance
        ...
"""

BANK_SOLUTION = """\
class BankAccount:
    def __init__(self, owner, balance=0):
        self.owner = owner
        self.balance = balance

    def deposit(self, amount):
        if amount <= 0:
            raise ValueError("a deposit must be positive")
        self.balance += amount
        return self.balance

    def withdraw(self, amount):
        if amount <= 0:
            raise ValueError("a withdrawal must be positive")
        if amount > self.balance:
            raise ValueError("insufficient funds")
        self.balance -= amount
        return self.balance
"""

BANK_WRONG = [
    # an overdraft is allowed
    BANK_SOLUTION.replace(
        '        if amount > self.balance:\n            raise ValueError("insufficient funds")\n', ""),
    # a negative deposit is accepted
    BANK_SOLUTION.replace(
        '        if amount <= 0:\n            raise ValueError("a deposit must be positive")\n', ""),
    # withdrawing the whole balance is refused
    BANK_SOLUTION.replace("if amount > self.balance", "if amount >= self.balance"),
]


def check_bank(student):
    BankAccount = student.cls("BankAccount")
    ana = BankAccount("Ana")
    assert ana.owner == "Ana", f"BankAccount('Ana').owner: expected 'Ana', got {ana.owner!r}"
    assert ana.balance == 0, f"BankAccount('Ana').balance: expected 0 (the default), got {ana.balance!r}"
    r = ana.deposit(100)
    assert r == 100, f"deposit(100) on an empty account: expected to return 100, got {r!r}"
    r = ana.withdraw(30)
    assert r == 70, f"then withdraw(30): expected to return 70, got {r!r}"
    assert ana.balance == 70, f"then balance: expected 70, got {ana.balance!r}"
    bob = BankAccount("Bob", 50)
    assert bob.balance == 50, f"BankAccount('Bob', 50).balance: expected 50, got {bob.balance!r}"
    assert ana.balance == 70, "creating a second account must not change the first one"
    must_raise(student, "ValueError", lambda: ana.withdraw(1000), "withdraw(1000) with a balance of 70")
    assert ana.balance == 70, "a refused withdrawal must leave the balance unchanged"
    must_raise(student, "ValueError", lambda: ana.deposit(-5), "deposit(-5)")
    must_raise(student, "ValueError", lambda: ana.withdraw(0), "withdraw(0)")
    r = bob.withdraw(50)
    assert r == 0, f"BankAccount('Bob', 50).withdraw(50): expected 0 (the whole balance is allowed), got {r!r}"


# --------------------------------------------------------------------------- #
# Scored 2 (2 points): Fraction with normalisation, __add__, __eq__, __str__
# --------------------------------------------------------------------------- #

FRACTION_STARTER = """\
import math


class Fraction:
    def __init__(self, num, den):
        # ValueError if den is 0; store num and den reduced
        # (math.gcd), with a positive den
        ...

    def __add__(self, other):
        ...

    def __eq__(self, other):
        ...

    def __str__(self):
        # "3/4"
        ...
"""

FRACTION_SOLUTION = """\
import math


class Fraction:
    def __init__(self, num, den):
        if den == 0:
            raise ValueError("the denominator cannot be 0")
        if den < 0:
            num, den = -num, -den
        g = math.gcd(num, den)
        self.num = num // g
        self.den = den // g

    def __add__(self, other):
        return Fraction(self.num * other.den + other.num * self.den,
                        self.den * other.den)

    def __eq__(self, other):
        return self.num == other.num and self.den == other.den

    def __str__(self):
        return f"{self.num}/{self.den}"
"""

FRACTION_WRONG = [
    # the sign is not moved to the numerator
    FRACTION_SOLUTION.replace("        if den < 0:\n            num, den = -num, -den\n", ""),
    # adds numerators and denominators
    FRACTION_SOLUTION.replace(
        "Fraction(self.num * other.den + other.num * self.den,\n                        self.den * other.den)",
        "Fraction(self.num + other.num, self.den + other.den)"),
    # no __eq__: compares identities
    FRACTION_SOLUTION.replace(
        "    def __eq__(self, other):\n        return self.num == other.num and self.den == other.den\n\n", ""),
    # no reduction
    FRACTION_SOLUTION.replace("g = math.gcd(num, den)", "g = 1"),
]


def check_fraction(student):
    Fraction = student.cls("Fraction")
    for (n, d), (en, ed) in [((2, 4), (1, 2)), ((3, -6), (-1, 2)), ((0, 5), (0, 1)), ((6, 8), (3, 4))]:
        f = Fraction(n, d)
        assert (f.num, f.den) == (en, ed), (
            f"Fraction({n}, {d}): expected num={en}, den={ed}, got num={f.num!r}, den={f.den!r}"
        )
    must_raise(student, "ValueError", lambda: Fraction(1, 0), "Fraction(1, 0)")
    half, third = Fraction(1, 2), Fraction(1, 3)
    s = half.call("__add__", third)
    assert student.typename(s) == "Fraction", \
        f"Fraction(1, 2) + Fraction(1, 3) should return a Fraction, got a {student.typename(s)}"
    assert (s.num, s.den) == (5, 6), f"Fraction(1, 2) + Fraction(1, 3): expected 5/6, got {s.num!r}/{s.den!r}"
    assert (half.num, half.den) == (1, 2), "a + b must not change a"
    q = Fraction(1, 4).call("__add__", Fraction(1, 4))
    assert student.typename(q) == "Fraction" and (q.num, q.den) == (1, 2), \
        "Fraction(1, 4) + Fraction(1, 4): expected 1/2, reduced"
    assert student.eq(Fraction(1, 2), Fraction(2, 4)), "Fraction(1, 2) == Fraction(2, 4) should be True"
    assert student.eq(Fraction(1, 2), Fraction(-1, -2)), "Fraction(1, 2) == Fraction(-1, -2) should be True"
    assert not student.eq(half, third), "Fraction(1, 2) == Fraction(1, 3) should be False"
    for (n, d), text in [((6, 8), "3/4"), ((1, -2), "-1/2"), ((4, 2), "2/1")]:
        r = Fraction(n, d).call("__str__")
        assert r == text, f"str(Fraction({n}, {d})): expected {text!r}, got {r!r}"


# --------------------------------------------------------------------------- #
# Scored 3: Temperature, a property that refuses impossible values
# --------------------------------------------------------------------------- #

TEMPERATURE_STARTER = """\
class Temperature:
    def __init__(self, celsius):
        self.celsius = celsius        # goes through the setter below

    @property
    def celsius(self):
        ...

    @celsius.setter
    def celsius(self, value):
        # ValueError below -273.15 (absolute zero)
        ...

    # fahrenheit: a read-only property, celsius * 9 / 5 + 32
"""

TEMPERATURE_SOLUTION = """\
class Temperature:
    def __init__(self, celsius):
        self.celsius = celsius

    @property
    def celsius(self):
        return self._celsius

    @celsius.setter
    def celsius(self, value):
        if value < -273.15:
            raise ValueError("below absolute zero")
        self._celsius = value

    @property
    def fahrenheit(self):
        return self._celsius * 9 / 5 + 32
"""

TEMPERATURE_WRONG = [
    # __init__ bypasses the setter: Temperature(-300) is accepted
    TEMPERATURE_SOLUTION.replace(
        "    def __init__(self, celsius):\n        self.celsius = celsius",
        "    def __init__(self, celsius):\n        self._celsius = celsius"),
    # absolute zero itself is refused
    TEMPERATURE_SOLUTION.replace("if value < -273.15", "if value <= -273.15"),
    # fahrenheit is a method, not a property
    TEMPERATURE_SOLUTION.replace("    @property\n    def fahrenheit", "    def fahrenheit"),
    # wrong formula
    TEMPERATURE_SOLUTION.replace("self._celsius * 9 / 5 + 32", "(self._celsius + 32) * 9 / 5"),
]


def check_temperature(student):
    Temperature = student.cls("Temperature")
    t = Temperature(25)
    assert t.celsius == 25, f"Temperature(25).celsius: expected 25, got {t.celsius!r}"
    f = t.fahrenheit
    assert is_number(f), "fahrenheit must be a property: t.fahrenheit, without parentheses"
    assert f == 77.0, f"Temperature(25).fahrenheit: expected 77.0, got {f!r}"
    t.call("__setattr__", "celsius", 100)
    assert t.fahrenheit == 212.0, f"after t.celsius = 100, fahrenheit: expected 212.0, got {t.fahrenheit!r}"
    must_raise(student, "ValueError", lambda: t.call("__setattr__", "celsius", -300), "t.celsius = -300")
    assert t.celsius == 100, "a refused value must leave celsius unchanged"
    must_raise(student, "ValueError", lambda: Temperature(-274),
               "Temperature(-274) (the constructor must use the setter)")
    z = Temperature(-273.15)
    assert z.celsius == -273.15, "Temperature(-273.15) is absolute zero: it must be accepted"
    r = z.fahrenheit
    assert math.isclose(r, -459.67), f"Temperature(-273.15).fahrenheit: expected -459.67, got {r!r}"


# --------------------------------------------------------------------------- #
# Scored 4: Rectangle and its subclass Square
# --------------------------------------------------------------------------- #

RECTANGLE_STARTER = """\
class Rectangle:
    def __init__(self, width, height):
        ...

    def area(self):
        ...

    def perimeter(self):
        ...

    def __str__(self):
        # "Rectangle(3, 4)"
        ...


# class Square: a Rectangle whose width and height are both side
"""

RECTANGLE_SOLUTION = """\
class Rectangle:
    def __init__(self, width, height):
        self.width = width
        self.height = height

    def area(self):
        return self.width * self.height

    def perimeter(self):
        return 2 * (self.width + self.height)

    def __str__(self):
        return f"Rectangle({self.width}, {self.height})"


class Square(Rectangle):
    def __init__(self, side):
        super().__init__(side, side)

    def __str__(self):
        return f"Square({self.width})"
"""

RECTANGLE_WRONG = [
    # perimeter forgets the parentheses
    RECTANGLE_SOLUTION.replace("2 * (self.width + self.height)", "2 * self.width + self.height"),
    # Square inherits __str__ unchanged
    RECTANGLE_SOLUTION.replace(
        '\n    def __str__(self):\n        return f"Square({self.width})"\n', ""),
    # Square stores only its side: width and height do not exist
    RECTANGLE_SOLUTION.replace("        super().__init__(side, side)", "        self.side = side").replace(
        'f"Square({self.width})"', 'f"Square({self.side})"'),
    # not a subclass
    RECTANGLE_SOLUTION.replace("class Square(Rectangle):", "class Square:"),
]


def check_rectangle(student):
    assert "Rectangle" in base_names(student.code, "Square"), \
        "Square must inherit from Rectangle: class Square(Rectangle):"
    own = method_names(student.code, "Square")
    assert "area" not in own and "perimeter" not in own, \
        "Square should reuse area() and perimeter() from Rectangle: do not redefine them"
    Rectangle, Square = student.cls("Rectangle"), student.cls("Square")
    r = Rectangle(3, 4)
    assert r.area() == 12, f"Rectangle(3, 4).area(): expected 12, got {r.area()!r}"
    assert r.perimeter() == 14, f"Rectangle(3, 4).perimeter(): expected 14, got {r.perimeter()!r}"
    text = r.call("__str__")
    assert text == "Rectangle(3, 4)", f"str(Rectangle(3, 4)): expected 'Rectangle(3, 4)', got {text!r}"
    s = Square(5)
    assert (s.width, s.height) == (5, 5), f"Square(5): expected width=5 and height=5, got {s.width!r}, {s.height!r}"
    assert s.area() == 25, f"Square(5).area(): expected 25, got {s.area()!r}"
    assert s.perimeter() == 20, f"Square(5).perimeter(): expected 20, got {s.perimeter()!r}"
    text = s.call("__str__")
    assert text == "Square(5)", f"str(Square(5)): expected 'Square(5)', got {text!r}"
    r = Rectangle(2.5, 1).area()
    assert r == 2.5, f"Rectangle(2.5, 1).area(): expected 2.5, got {r!r}"


# --------------------------------------------------------------------------- #
# Scored 5: Inventory with __len__, __contains__ and a classmethod
# --------------------------------------------------------------------------- #

INVENTORY_STARTER = """\
class Inventory:
    def __init__(self):
        ...

    def add(self, item, quantity=1):
        ...

    def count(self, item):
        # 0 for an item that is not there
        ...

    def __len__(self):
        # the number of different items
        ...

    def __contains__(self, item):
        ...

    @classmethod
    def from_list(cls, items):
        # an Inventory with each name of items counted once per occurrence
        ...
"""

INVENTORY_SOLUTION = """\
class Inventory:
    def __init__(self):
        self.items = {}

    def add(self, item, quantity=1):
        self.items[item] = self.items.get(item, 0) + quantity

    def count(self, item):
        return self.items.get(item, 0)

    def __len__(self):
        return len(self.items)

    def __contains__(self, item):
        return item in self.items

    @classmethod
    def from_list(cls, items):
        inventory = cls()
        for item in items:
            inventory.add(item)
        return inventory
"""

INVENTORY_WRONG = [
    # __len__ counts units, not different items
    INVENTORY_SOLUTION.replace("return len(self.items)", "return sum(self.items.values())"),
    # one dictionary shared by every Inventory (a class attribute)
    INVENTORY_SOLUTION.replace(
        "class Inventory:\n    def __init__(self):\n        self.items = {}\n",
        "class Inventory:\n    items = {}\n\n    def __init__(self):\n        pass\n"),
    # count fails on a missing item
    INVENTORY_SOLUTION.replace("return self.items.get(item, 0)", "return self.items[item]"),
    # a staticmethod that does not use cls
    INVENTORY_SOLUTION.replace("    @classmethod\n    def from_list(cls, items):\n        inventory = cls()",
                               "    @staticmethod\n    def from_list(items):\n        inventory = Inventory()"),
]


def check_inventory(student):
    node = class_def(student.code, "Inventory")
    from_list = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "from_list"]
    assert from_list and any(isinstance(d, ast.Name) and d.id == "classmethod"
                             for d in from_list[0].decorator_list), \
        "from_list must be a class method: put @classmethod above it"
    Inventory = student.cls("Inventory")
    inv = Inventory.from_list(["apple", "pear", "apple"])
    assert student.typename(inv) == "Inventory", \
        f"Inventory.from_list([...]) should return an Inventory, got a {student.typename(inv)}"
    for item, expected in [("apple", 2), ("pear", 1), ("kiwi", 0)]:
        r = inv.count(item)
        assert r == expected, f"from_list(['apple', 'pear', 'apple']).count({item!r}): expected {expected}, got {r!r}"
    r = inv.call("__len__")
    assert r == 2, f"len(from_list(['apple', 'pear', 'apple'])): expected 2 different items, got {r!r}"
    # `in` turns whatever __contains__ returns into a bool: truthiness is what counts.
    assert inv.call("__contains__", "pear"), "'pear' in from_list(['apple', 'pear', 'apple']) should be True"
    assert not inv.call("__contains__", "kiwi"), "'kiwi' in from_list(['apple', 'pear', 'apple']) should be False"
    inv.add("kiwi", 3)
    inv.add("apple")
    assert inv.count("kiwi") == 3, "after add('kiwi', 3): count('kiwi') should be 3"
    assert inv.count("apple") == 3, "after add('apple'): count('apple') should be 3 (default quantity 1)"
    assert inv.call("__len__") == 3, "after adding kiwi: 3 different items"
    empty = Inventory()
    r = empty.call("__len__")
    assert r == 0, f"len(Inventory()): expected 0 (each inventory has its own items), got {r!r}"
    assert not empty.call("__contains__", "apple"), "'apple' in Inventory() should be False"


# --------------------------------------------------------------------------- #
# Scored 6: predict a shared class attribute — text
# --------------------------------------------------------------------------- #

def check_shared_list(answer: str):
    assert answer.strip() == "2", (
        "items is a class attribute: one list shared by every Basket, so both "
        "add calls append to the same list"
    )


class Env:
    def __init__(self):
        pass

    def exercises(self):
        return [
            # --- practice, in lesson order -------------------------------------
            Exercise(
                key="what-is-self", kind="choice", points=0,
                title="In a method, what is self?",
                choices=SELF_CHOICES, check=check_self, solution=SELF_CHOICES[0],
                wrong=SELF_CHOICES[1:3],
            ),
            Exercise(
                key="product-class", title="A Product class", points=0,
                starter=PRODUCT_STARTER,
                examples=['Product("pen", 1.5, 10).total_value() == 15.0'],
                check=check_product, solution=PRODUCT_SOLUTION, wrong=PRODUCT_WRONG,
            ),
            Exercise(
                key="print-without-str", kind="choice", points=0,
                title="What does print(book) show for a class without __str__?",
                choices=PRINT_CHOICES, check=check_print, solution=PRINT_CHOICES[0],
                wrong=PRINT_CHOICES[1:3],
            ),
            Exercise(
                key="money", title="Money: __str__ and __eq__", points=0,
                starter=MONEY_STARTER, examples=['str(Money(12.5, "EUR")) == "12.50 EUR"'],
                check=check_money, solution=MONEY_SOLUTION, wrong=MONEY_WRONG,
            ),
            Exercise(
                key="circle-properties", title="Circle: computed properties", points=0,
                starter=CIRCLE_STARTER, examples=["Circle(2).diameter == 4"],
                check=check_circle, solution=CIRCLE_SOLUTION, wrong=CIRCLE_WRONG,
            ),
            Exercise(
                key="manager-pay", title="Manager, a subclass of Employee", points=0,
                starter=MANAGER_STARTER, examples=['Manager("Bob", 3000, 5000).annual_pay() == 41000'],
                check=check_manager, solution=MANAGER_SOLUTION, wrong=MANAGER_WRONG,
            ),
            # --- scored check ----------------------------------------------------
            Exercise(
                key="bank-account", title="BankAccount: deposit and withdraw", points=1,
                starter=BANK_STARTER,
                examples=['BankAccount("Ana", 50).withdraw(20) == 30'],
                check=check_bank, solution=BANK_SOLUTION, wrong=BANK_WRONG,
            ),
            Exercise(
                key="fraction", title="Fraction: reduce, add, compare, print", points=2,
                starter=FRACTION_STARTER,
                examples=["Fraction(2, 4).num == 1 and Fraction(2, 4).den == 2",
                          'str(Fraction(1, 2) + Fraction(1, 3)) == "5/6"'],
                check=check_fraction, solution=FRACTION_SOLUTION, wrong=FRACTION_WRONG,
            ),
            Exercise(
                key="temperature", title="Temperature: a property that refuses impossible values",
                points=1, starter=TEMPERATURE_STARTER, examples=["Temperature(25).fahrenheit == 77.0"],
                check=check_temperature, solution=TEMPERATURE_SOLUTION, wrong=TEMPERATURE_WRONG,
            ),
            Exercise(
                key="rectangle-square", title="Rectangle and its subclass Square", points=1,
                starter=RECTANGLE_STARTER, examples=["Square(5).area() == 25"],
                check=check_rectangle, solution=RECTANGLE_SOLUTION, wrong=RECTANGLE_WRONG,
            ),
            Exercise(
                key="inventory", title="Inventory: len, in and a class method", points=1,
                starter=INVENTORY_STARTER,
                examples=['Inventory.from_list(["apple", "apple"]).count("apple") == 2'],
                check=check_inventory, solution=INVENTORY_SOLUTION, wrong=INVENTORY_WRONG,
            ),
            Exercise(
                key="shared-list", kind="text", points=1,
                title="What does this print? A list defined in the class",
                check=check_shared_list, solution="2", wrong=["1", "0"],
            ),
        ]
