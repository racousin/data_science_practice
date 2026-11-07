# Read and Inspect

pandas is the library for **tables**: rows of records, named columns, each
column with its own type. It is built on NumPy and reads CSV files, Excel
sheets and databases. This lesson introduces its two objects, the
`DataFrame` and the `Series`, then shows how to load a table and get a first
look at it.

<!-- notes: 30 minutes. Students have written CSV parsing by hand in module 6:
start from that, then show read_csv doing it in one line. pandas is imported
as pd by convention. The exercises cannot read a data folder, so they read
CSV *text* through io.StringIO: explain that this is exactly what read_csv
does with a file. -->

---

## DataFrame and Series

A **DataFrame** is a table. Each column is a **Series**: a 1-D array of
values with an **index**, the labels of the rows.

```python
import pandas as pd

shop = pd.DataFrame({
    "product": ["milk", "bread", "eggs"],
    "price": [1.15, 2.3, 3.5],
    "stock": [40, 12, 0],
})
shop["price"]          # a Series: 0 1.15, 1 2.30, 2 3.50
```

```text
  product  price  stock
0    milk   1.15     40
1   bread   2.30     12
2    eggs   3.50      0
```

The left column `0, 1, 2` is the index. By default it numbers the rows.

---

## Reading a CSV file

`pd.read_csv` reads a CSV file into a DataFrame: the first line gives the
column names, and each column gets a type (numbers become `int64` or
`float64`, text stays `object`).

```python
shop = pd.read_csv("shop.csv")
shop = pd.read_csv("sales.csv", sep=";")     # another separator
```

When the CSV is already in a string (downloaded, or typed in a test),
`io.StringIO` wraps the text so that `read_csv` reads it like a file:

```python
import io

text = "product,price\nmilk,1.15\nbread,2.3\n"
shop = pd.read_csv(io.StringIO(text))
```

---

## Practice: read CSV text

Write `read_prices(csv_text)`. `csv_text` is the whole content of a CSV file,
as one string, whose first line holds the column names. Return it as a
DataFrame. For example, with the text `"product,price\nmilk,1.15\n"`, the
result has one row and the two columns `product` and `price`. Passing the
text directly to `pd.read_csv` does not work: `read_csv` would take it for a
file name.

```mlarena:exercise id={{pfz-11-pandas}} key=read-prices
```

---

## A first look

Before any analysis, look at the table:

```python
shop.head()        # the first 5 rows (head(10): the first 10)
shop.tail(3)       # the last 3 rows
shop.shape         # (3, 3): rows, columns
shop.columns       # Index(['product', 'price', 'stock'], dtype='object')
shop.dtypes        # the type of each column
```

`shape` and `columns` are attributes: no parentheses.

---

## info and describe

`info()` prints one line per column: its name, its count of **non-missing**
values and its dtype. It is the fastest way to spot missing values and
columns read with the wrong type.

```text
 #   Column   Non-Null Count  Dtype
 0   product  3 non-null      object
 1   price    3 non-null      float64
 2   stock    3 non-null      int64
```

`describe()` gives statistics of the numeric columns: count, mean, standard
deviation, minimum, quartiles and maximum. A column of a single Series also
has `value_counts()`, the count of each distinct value:

```python
shop.describe()
shop["product"].value_counts()
```

---

## Practice: choose the inspection

You have just loaded a table and want to see, for **every column**, its
dtype and how many values are present. Which call do you use?

```mlarena:exercise id={{pfz-11-pandas}} key=inspect-choice
```

---

## Check yourself

1. What is the difference between a DataFrame and a Series?
2. How do you read a CSV whose values are separated by `;`?
3. What does `df.shape` return for a table of 120 rows and 5 columns?

<details>
<summary>Answers</summary>

1. A DataFrame is a whole table; a Series is one column (or one row) of it,
   with the index as labels.
2. `pd.read_csv("file.csv", sep=";")`.
3. The tuple `(120, 5)`.

</details>
