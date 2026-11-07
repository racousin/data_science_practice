# Check — Module 5

Six exercises on dictionaries and sets. Each is worth 1 point, except *A safe
lookup in nested data*, worth 2: 7 points in all. Press **Check** as often as
you like: there is no penalty, and a solved exercise stays solved. The module
counts as validated at **70 %**, that is 5 points out of 7.

<!-- notes: 7 points in total, 5 needed for 70 %. word-frequencies,
group-by-initial and invert-dict are the counting and grouping patterns;
common-friends needs a set intersection and a safe lookup; nested-get must
tell a missing key from a stored 0. -->

---

## 1. Word frequencies

Write `word_frequencies(text)` that returns a dictionary mapping each word of
the string `text` to the number of times it appears. Words are separated by
any whitespace (spaces, several spaces, new lines). Compare words in
lowercase, and remove the punctuation characters `.,!?;:` from the start and
end of each word; ignore a word that becomes empty. An empty text gives `{}`.
Two string methods do the cutting and the cleaning: `text.split()` (no
argument) cuts a string at any run of whitespace, and `word.strip(".,!?;:")`
removes those characters from both ends of `word`.

```python
"Wait...  what?!\nyes".split()   # ['Wait...', 'what?!', 'yes']
"what?!".strip(".,!?;:")         # 'what'
```

Example: `word_frequencies("The cat sat. The CAT ran!")` returns
`{"the": 2, "cat": 2, "sat": 1, "ran": 1}`.

```mlarena:exercise id={{pfz-05-dicts-and-sets}} key=word-frequencies
```

---

## 2. Group words by initial

Write `group_by_initial(words)` that returns a dictionary mapping each first
letter, in lowercase, to the list of the words that start with it, in their
original order. Words keep their own spelling in the lists; every word has at
least one letter.
Example: `group_by_initial(["Kiwi", "fig", "kale"])` returns
`{"k": ["Kiwi", "kale"], "f": ["fig"]}`.

```mlarena:exercise id={{pfz-05-dicts-and-sets}} key=group-by-initial
```

---

## 3. Invert a dictionary

Write `invert_dict(d)` that turns `{key: value}` into `{value: [keys]}`: each
value of `d` maps to the list of the keys that had that value, in the order
they appear in `d`. Several keys may share a value.
Example: `invert_dict({"ana": "math", "ben": "art", "cy": "math"})` returns
`{"math": ["ana", "cy"], "art": ["ben"]}`.

```mlarena:exercise id={{pfz-05-dicts-and-sets}} key=invert-dict
```

---

## 4. Common friends

`friends` is a dictionary mapping a name to the list of that person's
friends. Write `common_friends(friends, a, b)` that returns the
alphabetically sorted list of the people who are friends of both `a` and `b`.
A name that is not a key of `friends` has no friends.
Example: with `friends = {"ana": ["cy", "dan"], "ben": ["dan", "eva"]}`,
`common_friends(friends, "ana", "ben")` returns `["dan"]`.

```mlarena:exercise id={{pfz-05-dicts-and-sets}} key=common-friends
```

---

## 5. Merge two inventories

`a` and `b` are dictionaries mapping an item to a quantity. Write
`merge_inventories(a, b)` that returns a **new** dictionary with every item
of `a` and of `b`; an item present in both gets the sum of its two
quantities.
Example: `merge_inventories({"apples": 3, "pears": 2}, {"apples": 5,
"kiwis": 4})` returns `{"apples": 8, "pears": 2, "kiwis": 4}`.

```mlarena:exercise id={{pfz-05-dicts-and-sets}} key=merge-inventories
```

---

## 6. A safe lookup in nested data (2 points)

`data` is a dictionary whose values may be dictionaries, several levels
deep; `path` is a list of keys, one per level. Write
`nested_get(data, path, default=None)` that follows the keys of `path` one by
one and returns the value reached, or `default` as soon as a key is missing.
A stored value such as `0` or `""` is a real value, not a missing key. An
empty path returns `data` itself.
Example: `nested_get({"a": {"b": 1}}, ["a", "b"])` returns `1`, and
`nested_get({"a": {"b": 1}}, ["a", "x"], 0)` returns `0`.

```mlarena:exercise id={{pfz-05-dicts-and-sets}} key=nested-get
```
