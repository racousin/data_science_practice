# Nested Data

Real data is rarely a flat list of numbers. A class is a list of students,
each student has a name and a list of grades; a shop has an address that has
a city. Lists and dictionaries nest inside each other to describe such
records, and you reach a value by chaining lookups.

<!-- notes: 30 minutes. The skill is reading a lookup chain from left to
right and knowing the type at each step ("a list, so an index; a dict, so a
key"). JSON (module 9) has exactly this shape, so this lesson prepares it. -->

---

## A list of records

Each record is a dictionary with the same keys; the records sit in a list.

```python
students = [
    {"name": "Ana", "grades": [12, 15, 14]},
    {"name": "Ben", "grades": [9, 11]},
]
students[0]                 # {'name': 'Ana', 'grades': [12, 15, 14]}
students[0]["name"]         # 'Ana'
students[1]["grades"][-1]   # 11: Ben's last grade
```

Read a chain step by step: `students[1]` is a dict, `["grades"]` gives its
list, `[-1]` the last item of that list.

---

## Looping over records

A `for` loop over the list gives one record per turn.

```python
for s in students:
    avg = sum(s["grades"]) / len(s["grades"])
    print(f'{s["name"]}: {avg:.1f}')
# Ana: 13.7
# Ben: 10.0

names = [s["name"] for s in students]           # ['Ana', 'Ben']
passed = [s["name"] for s in students
          if min(s["grades"]) >= 10]            # ['Ana']
```

The f-string is written with single quotes because the keys inside it use
double quotes: using the other kind of quote outside keeps the line easy to
read, and works in every version of Python.

---

## Practice: one student's average

`students` is a list of dictionaries `{"name": ..., "grades": [...]}`; every
student has at least one grade. Write `average_grade(students, name)` that
returns the average grade of the student called `name`, rounded to 1 decimal
with `round`, or `None` if no student has that name.
Example: `average_grade([{"name": "Ana", "grades": [12, 15, 14]}], "Ana")`
returns `13.7`.

```mlarena:exercise id={{pfz-05-dicts-and-sets}} key=average-grade
```

---

## Dictionaries inside dictionaries

A value can itself be a dictionary, several levels deep.

```python
shop = {
    "name": "Corner Store",
    "address": {"city": "Lyon", "zip": "69001"},
    "stock": {"apples": 0, "pears": 12},
}
shop["address"]["city"]           # 'Lyon'
shop["stock"]["pears"] += 3       # 15
shop["address"].get("country")    # None: no such key
shop["owner"]["name"]             # KeyError: 'owner'
```

A missing key in the middle of a chain stops it with a `KeyError`. When some
records may lack a key, check with `in` or `get` at each level.

---

## Walking down a path of keys

A list of keys can describe where a value lives. A loop follows it one level
at a time.

```python
path = ["address", "city"]
current = shop
for key in path:
    current = current[key]
print(current)        # Lyon
```

At each turn `current` moves one level down. This is the idea behind the
`nested-get` exercise of the module check, which must also handle a missing
key.

---

## Check yourself

1. With `students` above, what is `students[0]["grades"][1]`?
2. Write the expression for the zip code of `shop`.
3. Why does `shop["owner"]["name"]` fail, and what does
   `shop.get("owner", {}).get("name")` return?

<details>
<summary>Answers</summary>

1. `15`.
2. `shop["address"]["zip"]`.
3. There is no `"owner"` key. The `get` version returns `None`: the first
   `get` gives an empty dict, the second finds no `"name"` in it.

</details>
