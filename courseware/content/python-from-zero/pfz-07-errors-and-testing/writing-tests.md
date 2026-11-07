# Writing Tests

A function that runs without an error is not necessarily correct. A **test**
is a small piece of code that calls your function on chosen inputs and checks
the answers automatically. This lesson shows the `assert` statement, test
functions, how to choose good test cases, and how the platform grades the
tests you write.

<!-- notes: 40 minutes. The key idea for the check: their tests are run against
hidden broken versions of the function. Spend time on boundary cases: they
catch most of the broken versions. -->

---

## The assert statement

`assert` checks that a condition is true. If it is, nothing happens. If it is
false, Python raises an `AssertionError`, with the optional message after the
comma.

```python
def c_to_f(celsius):
    return celsius * 9 / 5 + 32

assert c_to_f(100) == 212.0          # true: nothing happens
assert c_to_f(0) == 32.0, "0 C is 32 F"
assert c_to_f(-40) == 40.0, "-40 C should be 40 F"
# AssertionError: -40 C should be 40 F
```

The last line fails because `c_to_f(-40)` is `-40.0`: here the mistake is in
the test, not in the function. A failing test means "the code and the
expectation disagree"; you then decide which one is wrong.

---

## A test function

A **test function** is an ordinary function whose name starts with `test_`.
It takes no parameters, calls the code under test and checks the results
with `assert`. It returns nothing.

```python
def test_freezing_point():
    assert c_to_f(0) == 32.0

def test_boiling_point():
    assert c_to_f(100) == 212.0

def test_same_value_at_minus_forty():
    assert c_to_f(-40) == -40.0
```

A test **passes** when it runs to the end with no exception. It **fails**
when an `assert` is false, or when the code under test raises an error.

---

## Running the tests

You can run test functions yourself by calling them: silence means success.
In a real project, a **test runner** such as `pytest` does it for you: it
finds every function whose name starts with `test_`, runs each one, and
reports which passed and which failed.

```text
$ pytest test_temperature.py
test_temperature.py ...                       [100%]
=============== 3 passed in 0.01s ===============
```

The name matters: a function called `check_zero` is not found by the runner.
Give each test a name that says what it checks, so that a failure report
such as `FAILED test_boiling_point` already tells you where to look.

---

## Choosing test cases

A good set of tests covers:

- **typical** inputs: an ordinary case you can compute by hand;
- **boundaries**: the values where the behaviour changes. If children under
  12 pay less, test 11 and 12;
- **edge cases**: empty list, zero, a negative number, a single element;
- **errors**: an input the function must refuse.

```python
def grade_letter(score):
    return "pass" if score >= 10 else "fail"

def test_boundary():
    assert grade_letter(10) == "pass"
    assert grade_letter(9.5) == "fail"
```

Most bugs sit on a boundary: `>` written instead of `>=`, a range that stops
one step too early.

---

## Testing that an error is raised

To check that a function refuses a bad input, call it inside `try` and
return as soon as the expected exception is caught. If no exception came,
the line after the `try` block fails the test.

```python
def test_negative_weight_is_refused():
    try:
        shipping_cost(-2)
    except ValueError:
        return                      # raised as expected: pass
    assert False, "shipping_cost(-2) should raise ValueError"
```

`pytest` offers a shorter form, `with pytest.raises(ValueError):`, but the
plain `try` version works everywhere, including in the exercises below.

---

## How your tests are graded

In a test exercise, the checker **gives** the function: you do not write it,
you only write `def test_...():` functions with `assert`. The checker then
runs your tests twice over:

1. against the **correct** function: every test must pass;
2. against several **hidden broken versions** of it (each with one small
   bug, such as `>` instead of `>=`): for each one, at least one of your
   tests must fail.

A test that expects a wrong value fails on the correct function. A set of
tests that only checks easy cases lets a broken version through. Testing
boundaries and errors is what catches the bugs.

---

## Practice: tests for max_of_three

The checker provides `max_of_three(a, b, c)`, which returns the largest of
three numbers. Write test functions for it, plain `def test_...():` functions
with `assert`. They must pass on the correct function and catch two hidden
broken versions. Think about where the largest number sits, and about ties:
`max_of_three(5, 5, 1)` must return `5`.

```mlarena:exercise id={{pfz-07-errors-and-testing}} key=tests-max-of-three
```

---

## Check yourself

1. When does a test function pass?
2. Children under 12 pay a reduced price. Which ages must a test use?
3. Your test fails on the correct function. What does that tell you?

<details>
<summary>Answers</summary>

1. When it runs to the end without an exception: every `assert` is true and
   the code under test raised nothing unexpected.
2. At least 11 and 12, the two sides of the boundary, plus a typical age.
3. The test's expectation is wrong: fix the expected value in the test.

</details>
