# Inheritance

Two classes often share most of their code: a manager is an employee with a
bonus, a square is a rectangle with equal sides. **Inheritance** lets a new
class reuse an existing one and change only what differs. This lesson also
introduces class methods, an alternative way to build objects.

<!-- notes: 30 minutes. Keep hierarchies shallow: one parent, one child. The
classmethod section prepares the Inventory exercise of the check. -->

---

## A subclass

The parent class goes between parentheses after the new class's name:

```python
class Employee:
    def __init__(self, name, monthly_salary):
        self.name = name
        self.monthly_salary = monthly_salary

    def annual_pay(self):
        return 12 * self.monthly_salary

class Intern(Employee):
    pass

Intern("Lea", 900).annual_pay()      # 10800
```

`Intern` is a **subclass** of `Employee`: it has every method of its parent,
including `__init__`, without writing them again.

---

## Overriding a method

A subclass can define a method with the same name as one of its parent's. It
**overrides** it: the subclass's version is used for its objects.

```python
class Volunteer(Employee):
    def annual_pay(self):
        return 0

Volunteer("Sam", 0).annual_pay()     # 0
Employee("Ana", 2000).annual_pay()   # 24000: the parent is unchanged
```

When Python looks up a method on an object, it searches the object's class
first, then its parent, then the parent's parent.

---

## super(): extending the parent

Often the subclass wants to do what the parent does, plus something.
`super()` gives access to the parent's version of a method:

```python
class PartTimer(Employee):
    def __init__(self, name, monthly_salary, share):
        super().__init__(name, monthly_salary)    # name and salary
        self.share = share                        # the extra attribute

    def annual_pay(self):
        return super().annual_pay() * self.share

PartTimer("Kim", 2000, 0.5).annual_pay()          # 12000.0
```

Forgetting `super().__init__(...)` is a classic bug: the object then has no
`name` and no `monthly_salary`.

---

## "Is a" and isinstance

A subclass object **is an** object of its parent class too:

```python
kim = PartTimer("Kim", 2000, 0.5)
isinstance(kim, PartTimer)       # True
isinstance(kim, Employee)        # True: a part-timer is an employee
issubclass(PartTimer, Employee)  # True
```

Use inheritance only when this "is a" sentence is true. A shop *has* products
but is not a product: it stores them in an attribute instead.

---

## Practice: Manager

Given the class `Employee` above (in the starter), write the subclass
`Manager(Employee)`:

- `Manager(name, monthly_salary, bonus)` calls the parent's `__init__` and
  stores `bonus`;
- `annual_pay()` returns the employee's annual pay plus the bonus.

Example: `Manager("Bob", 3000, 5000).annual_pay()` is `41000`.

```mlarena:exercise id={{pfz-08-objects-and-classes}} key=manager-pay
```

---

## Class methods

A **class method** receives the class itself, named `cls`, instead of an
object. Its main use is an alternative constructor:

```python
class Employee:
    def __init__(self, name, monthly_salary):
        self.name = name
        self.monthly_salary = monthly_salary

    @classmethod
    def from_annual(cls, name, annual_salary):
        return cls(name, annual_salary / 12)

Employee.from_annual("Ana", 30000).monthly_salary    # 2500.0
```

Calling `cls(...)` rather than `Employee(...)` means that
`Intern.from_annual("Lea", 10800)` builds an `Intern`: class methods work for
subclasses too.

---

## Check yourself

1. What does a subclass get from its parent without writing anything?
2. What does `super().annual_pay()` call?
3. What is the first parameter of a class method, and what is it?

<details>
<summary>Answers</summary>

1. All of the parent's methods and class attributes, `__init__` included.
2. The parent class's version of `annual_pay`, on the same object.
3. `cls`: the class the method is called on (which may be a subclass).

</details>
