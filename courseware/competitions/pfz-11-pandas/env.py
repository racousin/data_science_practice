"""Python from Zero — Module 11 (pandas): the module's exercise_v1 set.

Practice exercises (points=0) are embedded in the four content lessons of
content/python-from-zero/pfz-11-pandas/, right after the concept they practise;
the scored check (`load-and-clean`, `mean-by-group`, `top-k-per-group`,
`merge-and-aggregate`, `pivot-wide`, docs/plan_python_course.md row 11) is
embedded in check.md.

No data folder is shipped: every input is a DataFrame built here, in the
grader, and sent to the student's function (the codec carries DataFrames and
Series both ways), or CSV text the student reads with `io.StringIO`. Results
are compared grader-side with `pandas.testing` inside `_expect_frame` /
`_expect_series`, which first test the shape of the answer (type, columns,
length, index) to give a precise hint, then re-raise a pandas AssertionError as
a message that shows the expected and the returned table.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from exercisekit import Exercise


def _table(obj) -> str:
    text = obj.to_string()
    return text if len(text) <= 600 else text[:600] + "\n..."


def _first_line(error: AssertionError) -> str:
    lines = [line.strip() for line in str(error).splitlines() if line.strip()]
    return lines[0] if lines else "values differ"


def _expect_frame(student, got, expected: pd.DataFrame, what: str, **kwargs) -> None:
    """`got` must be a DataFrame equal to `expected` (pandas.testing)."""
    assert isinstance(got, pd.DataFrame), (
        f"{what}: return a DataFrame, got {student.typename(got)}"
    )
    assert list(got.columns) == list(expected.columns), (
        f"{what}: expected the columns {list(expected.columns)}, got {list(got.columns)}"
    )
    assert len(got) == len(expected), (
        f"{what}: expected {len(expected)} rows, got {len(got)}.\n"
        f"Expected:\n{_table(expected)}\nGot:\n{_table(got)}"
    )
    if isinstance(expected.index, pd.RangeIndex):
        assert list(got.index) == list(range(len(expected))), (
            f"{what}: the index should be 0, 1, 2, ... (use reset_index(drop=True)), "
            f"got {list(got.index)}"
        )
    try:
        pd.testing.assert_frame_equal(got, expected, **kwargs)
    except AssertionError as e:
        raise AssertionError(
            f"{what}: {_first_line(e)}.\nExpected:\n{_table(expected)}\nGot:\n{_table(got)}"
        ) from None


def _expect_series(student, got, expected: pd.Series, what: str) -> None:
    """`got` must be a Series with `expected`'s index and values (names not checked)."""
    assert isinstance(got, pd.Series), (
        f"{what}: return a Series, got {student.typename(got)}"
    )
    assert list(got.index) == list(expected.index), (
        f"{what}: expected the index {list(expected.index)}, got {list(got.index)}"
    )
    try:
        pd.testing.assert_series_equal(got, expected, check_names=False, check_dtype=False,
                                       check_index_type=False)
    except AssertionError as e:
        raise AssertionError(
            f"{what}: {_first_line(e)}.\nExpected:\n{_table(expected)}\nGot:\n{_table(got)}"
        ) from None


# =========================================================================== #
#  Practice — lesson "Read and Inspect"
# =========================================================================== #

# --------------------------------------------------------------------------- #
# P1. Read CSV text into a DataFrame
# --------------------------------------------------------------------------- #

READ_PRICES_STARTER = """\
import io

import pandas as pd


def read_prices(csv_text):
    # csv_text: the content of a CSV file, as one string
    # Return it as a DataFrame (first line = column names).
    ...
"""

READ_PRICES_SOLUTION = """\
import io

import pandas as pd


def read_prices(csv_text):
    return pd.read_csv(io.StringIO(csv_text))
"""

READ_PRICES_WRONG = [
    # the text is taken as a file name
    "import pandas as pd\n\n\ndef read_prices(csv_text):\n    return pd.read_csv(csv_text)\n",
    # header=None: the column names become a data row
    "import io\n\nimport pandas as pd\n\n\ndef read_prices(csv_text):\n"
    "    return pd.read_csv(io.StringIO(csv_text), header=None)\n",
]

PRICES_CSV = "product,price,stock\nmilk,1.15,40\nbread,2.3,12\neggs,3.5,0\n"
TOOLS_CSV = "tool,weight_kg\nhammer,0.6\nsaw,1.1\n"


def check_read_prices(student):
    read_prices = student.function("read_prices")
    for text, label in ((PRICES_CSV, "the 3-product price list"), (TOOLS_CSV, "a 2-row tool list")):
        _expect_frame(student, read_prices(text), pd.read_csv(io.StringIO(text)),
                      f"read_prices of {label}")
    empty = "product,price\n"
    got = read_prices(empty)
    assert isinstance(got, pd.DataFrame) and list(got.columns) == ["product", "price"] and len(got) == 0, (
        "read_prices('product,price\\n'): expected an empty DataFrame with the columns "
        "['product', 'price']"
    )


# --------------------------------------------------------------------------- #
# P2. Choose the inspection method (kind choice)
# --------------------------------------------------------------------------- #

INSPECT_CHOICES = ["df.head()", "df.info()", "df.describe()", "df.shape"]


def check_inspect_choice(answer: str):
    assert answer == "df.info()", (
        "df.info() prints one line per column with its dtype and its count of non-missing "
        "values; describe() gives statistics, head() the first rows, shape the size"
    )


# =========================================================================== #
#  Practice — lesson "Select and Filter"
# =========================================================================== #

# --------------------------------------------------------------------------- #
# P3. Filter rows, keep two columns
# --------------------------------------------------------------------------- #

CHEAP_STARTER = """\
import pandas as pd


def cheap_products(df, max_price):
    # df: a DataFrame with (at least) the columns "name" and "price"
    # Return the rows whose price is at most max_price, with only the
    # columns "name" and "price", and the index reset to 0, 1, 2, ...
    ...
"""

CHEAP_SOLUTION = """\
import pandas as pd


def cheap_products(df, max_price):
    rows = df[df["price"] <= max_price]
    return rows[["name", "price"]].reset_index(drop=True)
"""

CHEAP_WRONG = [
    # < leaves out the products priced exactly max_price
    "import pandas as pd\n\n\ndef cheap_products(df, max_price):\n"
    "    rows = df[df[\"price\"] < max_price]\n"
    "    return rows[[\"name\", \"price\"]].reset_index(drop=True)\n",
    # the index is not reset
    "import pandas as pd\n\n\ndef cheap_products(df, max_price):\n"
    "    return df[df[\"price\"] <= max_price][[\"name\", \"price\"]]\n",
    # every column kept
    "import pandas as pd\n\n\ndef cheap_products(df, max_price):\n"
    "    return df[df[\"price\"] <= max_price].reset_index(drop=True)\n",
]


def check_cheap_products(student):
    cheap_products = student.function("cheap_products")
    shop = pd.DataFrame({
        "name": ["milk", "cheese", "bread", "coffee", "eggs"],
        "price": [1.15, 6.4, 2.3, 7.9, 3.5],
        "stock": [40, 5, 12, 8, 0],
    })
    expected = pd.DataFrame({"name": ["milk", "bread", "eggs"], "price": [1.15, 2.3, 3.5]})
    _expect_frame(student, cheap_products(shop, 3.5), expected, "cheap_products(shop, 3.5)")
    expected = pd.DataFrame({"name": ["milk"], "price": [1.15]})
    _expect_frame(student, cheap_products(shop, 2.0), expected, "cheap_products(shop, 2.0)")
    got = cheap_products(shop, 0.5)
    assert isinstance(got, pd.DataFrame) and len(got) == 0 and list(got.columns) == ["name", "price"], (
        "cheap_products(shop, 0.5): no product is that cheap; expected an empty DataFrame "
        "with the columns ['name', 'price']"
    )


# --------------------------------------------------------------------------- #
# P4. Predict: loc and iloc (kind text)
# --------------------------------------------------------------------------- #

def check_loc_iloc(answer: str):
    words = answer.replace(",", " ").replace("'", " ").replace('"', " ").split()
    assert words == ["Rome", "22"], (
        "df.loc[20, 'city'] looks up the row whose LABEL is 20 (Rome); df.iloc[2] is the row "
        "at POSITION 2, the third one (Lima, 22): print shows  Rome 22"
    )


# =========================================================================== #
#  Practice — lesson "Cleaning Data"
# =========================================================================== #

# --------------------------------------------------------------------------- #
# P5. Price strings to numbers
# --------------------------------------------------------------------------- #

PARSE_PRICES_STARTER = """\
import pandas as pd


def parse_prices(prices):
    # prices: a Series of strings such as "$1,299.00" or "$4.50"
    # Return a Series of floats (same index): 1299.0, 4.5, ...
    ...
"""

PARSE_PRICES_SOLUTION = """\
import pandas as pd


def parse_prices(prices):
    cleaned = prices.str.replace("$", "", regex=False)
    cleaned = cleaned.str.replace(",", "", regex=False)
    return cleaned.astype(float)
"""

PARSE_PRICES_WRONG = [
    # the thousands separator is left in: "1,299.00" cannot become a float
    "import pandas as pd\n\n\ndef parse_prices(prices):\n"
    "    return prices.str.replace(\"$\", \"\", regex=False).astype(float)\n",
    # cleaned but still strings
    "import pandas as pd\n\n\ndef parse_prices(prices):\n"
    "    return prices.str.replace(\"$\", \"\", regex=False).str.replace(\",\", \"\", regex=False)\n",
]


def check_parse_prices(student):
    parse_prices = student.function("parse_prices")
    s = pd.Series(["$4.50", "$1,299.00", "$12"])
    got = parse_prices(s)
    assert isinstance(got, pd.Series), f"parse_prices: return a Series, got {student.typename(got)}"
    assert pd.api.types.is_float_dtype(got), (
        f"parse_prices({list(s)}): expected a Series of floats, got dtype {got.dtype}"
    )
    _expect_series(student, got, pd.Series([4.5, 1299.0, 12.0]), f"parse_prices({list(s)})")
    s = pd.Series(["$0.99", "$10,000.00"], index=[7, 3])
    _expect_series(student, parse_prices(s), pd.Series([0.99, 10000.0], index=[7, 3]),
                   "parse_prices(['$0.99', '$10,000.00'], index [7, 3]) (keep the index)")


# --------------------------------------------------------------------------- #
# P6. Count the missing values of each column
# --------------------------------------------------------------------------- #

MISSING_STARTER = """\
import pandas as pd


def missing_per_column(df):
    # Return a Series: for each column of df, its number of missing values.
    ...
"""

MISSING_SOLUTION = """\
import pandas as pd


def missing_per_column(df):
    return df.isna().sum()
"""

MISSING_WRONG = [
    # counts the values that are present
    "import pandas as pd\n\n\ndef missing_per_column(df):\n    return df.count()\n",
    # one total for the whole table
    "import pandas as pd\n\n\ndef missing_per_column(df):\n    return df.isna().sum().sum()\n",
]


def check_missing(student):
    missing_per_column = student.function("missing_per_column")
    survey = pd.DataFrame({
        "name": ["Ana", "Ben", None, "Dee"],
        "age": [34, np.nan, 51, np.nan],
        "city": ["Lyon", "Oslo", "Rome", "Lima"],
    })
    _expect_series(student, missing_per_column(survey),
                   pd.Series({"name": 1, "age": 2, "city": 0}), "missing_per_column(survey)")
    full = pd.DataFrame({"x": [1, 2], "y": [3.0, 4.0]})
    _expect_series(student, missing_per_column(full), pd.Series({"x": 0, "y": 0}),
                   "missing_per_column of a table with no missing value")


# =========================================================================== #
#  Practice — lesson "groupby and merge"
# =========================================================================== #

# --------------------------------------------------------------------------- #
# P7. Total per category
# --------------------------------------------------------------------------- #

TOTAL_STARTER = """\
import pandas as pd


def total_by_category(expenses):
    # expenses: a DataFrame with the columns "category" and "amount"
    # Return a Series: the total amount of each category
    # (index = the categories, in alphabetical order).
    ...
"""

TOTAL_SOLUTION = """\
import pandas as pd


def total_by_category(expenses):
    return expenses.groupby("category")["amount"].sum()
"""

TOTAL_WRONG = [
    # the number of expenses, not their total
    "import pandas as pd\n\n\ndef total_by_category(expenses):\n"
    "    return expenses.groupby(\"category\")[\"amount\"].count()\n",
    # the average expense
    "import pandas as pd\n\n\ndef total_by_category(expenses):\n"
    "    return expenses.groupby(\"category\")[\"amount\"].mean()\n",
]


def check_total(student):
    total_by_category = student.function("total_by_category")
    expenses = pd.DataFrame({
        "category": ["food", "rent", "food", "transport", "food", "transport"],
        "amount": [42.5, 800.0, 17.5, 30.0, 25.0, 12.0],
    })
    _expect_series(student, total_by_category(expenses),
                   pd.Series({"food": 85.0, "rent": 800.0, "transport": 42.0}),
                   "total_by_category(expenses)")
    one = pd.DataFrame({"category": ["books", "books"], "amount": [9.0, 11.0]})
    _expect_series(student, total_by_category(one), pd.Series({"books": 20.0}),
                   "total_by_category of two 'books' expenses (9.0 and 11.0)")


# --------------------------------------------------------------------------- #
# P8. How many rows after an inner merge? (kind choice)
# --------------------------------------------------------------------------- #

MERGE_CHOICES = ["2", "3", "5", "7"]


def check_merge_rows(answer: str):
    assert answer == "3", (
        "an inner merge keeps only the orders whose customer_id is found in customers: "
        "5 orders minus the 2 unknown ones = 3 rows"
    )


# =========================================================================== #
#  Scored check (check.md)
# =========================================================================== #

# --------------------------------------------------------------------------- #
# 1. load-and-clean: duplicates, missing values, dtypes (2 points)
# --------------------------------------------------------------------------- #

LOAD_STARTER = """\
import io

import pandas as pd


def load_and_clean(csv_text):
    # csv_text: CSV text with the columns date, store, product, quantity, price
    # 1. read it into a DataFrame
    # 2. drop the exact duplicate rows (keep the first)
    # 3. drop the rows where quantity is missing (keep the others,
    #    even when their price is missing)
    # 4. quantity as int, date as datetime (pd.to_datetime)
    # 5. index reset to 0, 1, 2, ...
    ...
"""

LOAD_SOLUTION = """\
import io

import pandas as pd


def load_and_clean(csv_text):
    df = pd.read_csv(io.StringIO(csv_text))
    df = df.drop_duplicates()
    df = df.dropna(subset=["quantity"])
    df["quantity"] = df["quantity"].astype(int)
    df["date"] = pd.to_datetime(df["date"])
    return df.reset_index(drop=True)
"""

LOAD_WRONG = [
    # dropna() on every column also drops the row whose price is missing
    "import io\n\nimport pandas as pd\n\n\ndef load_and_clean(csv_text):\n"
    "    df = pd.read_csv(io.StringIO(csv_text)).drop_duplicates().dropna()\n"
    "    df[\"quantity\"] = df[\"quantity\"].astype(int)\n"
    "    df[\"date\"] = pd.to_datetime(df[\"date\"])\n"
    "    return df.reset_index(drop=True)\n",
    # quantity stays float
    "import io\n\nimport pandas as pd\n\n\ndef load_and_clean(csv_text):\n"
    "    df = pd.read_csv(io.StringIO(csv_text)).drop_duplicates()\n"
    "    df = df.dropna(subset=[\"quantity\"])\n"
    "    df[\"date\"] = pd.to_datetime(df[\"date\"])\n"
    "    return df.reset_index(drop=True)\n",
    # the index keeps its gaps
    "import io\n\nimport pandas as pd\n\n\ndef load_and_clean(csv_text):\n"
    "    df = pd.read_csv(io.StringIO(csv_text)).drop_duplicates()\n"
    "    df = df.dropna(subset=[\"quantity\"])\n"
    "    df[\"quantity\"] = df[\"quantity\"].astype(int)\n"
    "    df[\"date\"] = pd.to_datetime(df[\"date\"])\n"
    "    return df\n",
    # duplicates kept
    "import io\n\nimport pandas as pd\n\n\ndef load_and_clean(csv_text):\n"
    "    df = pd.read_csv(io.StringIO(csv_text)).dropna(subset=[\"quantity\"])\n"
    "    df[\"quantity\"] = df[\"quantity\"].astype(int)\n"
    "    df[\"date\"] = pd.to_datetime(df[\"date\"])\n"
    "    return df.reset_index(drop=True)\n",
]

SALES_CSV = """\
date,store,product,quantity,price
2026-03-01,North,apples,12,0.5
2026-03-01,North,pears,,0.8
2026-03-01,South,apples,7,0.55
2026-03-01,South,apples,7,0.55
2026-03-02,North,apples,10,
2026-03-02,South,pears,4,0.75
"""

SALES_CSV_2 = """\
date,store,product,quantity,price
2026-04-10,East,plums,3,1.2
2026-04-10,East,plums,3,1.2
2026-04-10,East,plums,3,1.2
2026-04-11,West,figs,,2.0
2026-04-11,West,figs,,2.0
2026-04-12,East,figs,5,2.1
"""

CLEAN_CSV = """\
date,store,product,quantity,price
2026-05-01,North,kiwis,20,0.3
2026-05-02,North,kiwis,18,0.3
"""


def _load_and_clean(text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text)).drop_duplicates().dropna(subset=["quantity"])
    df["quantity"] = df["quantity"].astype("int64")
    df["date"] = pd.to_datetime(df["date"])
    return df.reset_index(drop=True)


def check_load_and_clean(student):
    load_and_clean = student.function("load_and_clean")
    cases = (
        (SALES_CSV, "load_and_clean of the 6-line sales file shown in the lesson"),
        (SALES_CSV_2, "load_and_clean of a file with a row repeated 3 times"),
        (CLEAN_CSV, "load_and_clean of a file with nothing to clean"),
    )
    for text, what in cases:
        got = load_and_clean(text)
        expected = _load_and_clean(text)
        assert isinstance(got, pd.DataFrame), f"{what}: return a DataFrame, got {student.typename(got)}"
        if "quantity" in got.columns:
            assert pd.api.types.is_integer_dtype(got["quantity"]), (
                f"{what}: the quantity column should be int, got {got['quantity'].dtype}"
            )
        if "date" in got.columns:
            assert pd.api.types.is_datetime64_any_dtype(got["date"]), (
                f"{what}: the date column should be datetime (pd.to_datetime), got {got['date'].dtype}"
            )
        _expect_frame(student, got, expected, what, check_dtype=False)


# --------------------------------------------------------------------------- #
# 2. mean-by-group
# --------------------------------------------------------------------------- #

MEAN_STARTER = """\
import pandas as pd


def mean_by_group(df, group_col, value_col):
    # Return a Series: the mean of value_col for each value of group_col,
    # rounded to 2 decimals, with the groups as index (sorted).
    ...
"""

MEAN_SOLUTION = """\
import pandas as pd


def mean_by_group(df, group_col, value_col):
    return df.groupby(group_col)[value_col].mean().round(2)
"""

MEAN_WRONG = [
    # not rounded
    "import pandas as pd\n\n\ndef mean_by_group(df, group_col, value_col):\n"
    "    return df.groupby(group_col)[value_col].mean()\n",
    # the sum, not the mean
    "import pandas as pd\n\n\ndef mean_by_group(df, group_col, value_col):\n"
    "    return df.groupby(group_col)[value_col].sum().round(2)\n",
    # column names written in, not the parameters
    "import pandas as pd\n\n\ndef mean_by_group(df, group_col, value_col):\n"
    "    return df.groupby(\"class\")[\"grade\"].mean().round(2)\n",
]


def check_mean_by_group(student):
    mean_by_group = student.function("mean_by_group")
    grades = pd.DataFrame({
        "class": ["B", "A", "A", "B", "A", "C"],
        "grade": [14.0, 12.5, 9.0, 11.0, 16.0, 13.0],
    })
    _expect_series(student, mean_by_group(grades, "class", "grade"),
                   pd.Series({"A": 12.5, "B": 12.5, "C": 13.0}),
                   'mean_by_group(grades, "class", "grade")')
    temps = pd.DataFrame({
        "city": ["Oslo", "Lima", "Oslo", "Oslo", "Lima"],
        "temp": [4.0, 19.0, 5.0, 7.0, 20.5],
    })
    _expect_series(student, mean_by_group(temps, "city", "temp"),
                   pd.Series({"Lima": 19.75, "Oslo": 5.33}),
                   'mean_by_group(temps, "city", "temp") (Oslo: 16 / 3 = 5.333...)')
    single = pd.DataFrame({"team": ["red"] * 3, "score": [1, 2, 2]})
    _expect_series(student, mean_by_group(single, "team", "score"), pd.Series({"red": 1.67}),
                   'mean_by_group of one group "red" with scores 1, 2, 2')


# --------------------------------------------------------------------------- #
# 3. top-k-per-group
# --------------------------------------------------------------------------- #

TOPK_STARTER = """\
import pandas as pd


def top_k_per_group(df, group_col, value_col, k):
    # Return the k rows with the largest value_col in each group of
    # group_col (all the rows of a group that has fewer than k).
    # Keep every column. Order: group ascending, then value descending.
    # Index reset to 0, 1, 2, ...
    ...
"""

TOPK_SOLUTION = """\
import pandas as pd


def top_k_per_group(df, group_col, value_col, k):
    ordered = df.sort_values([group_col, value_col], ascending=[True, False])
    return ordered.groupby(group_col).head(k).reset_index(drop=True)
"""

TOPK_WRONG = [
    # the k largest of the whole table, not of each group
    "import pandas as pd\n\n\ndef top_k_per_group(df, group_col, value_col, k):\n"
    "    top = df.nlargest(k, value_col)\n"
    "    return top.sort_values([group_col, value_col], ascending=[True, False])"
    ".reset_index(drop=True)\n",
    # ascending values: the k smallest
    "import pandas as pd\n\n\ndef top_k_per_group(df, group_col, value_col, k):\n"
    "    ordered = df.sort_values([group_col, value_col])\n"
    "    return ordered.groupby(group_col).head(k).reset_index(drop=True)\n",
    # the index is not reset
    "import pandas as pd\n\n\ndef top_k_per_group(df, group_col, value_col, k):\n"
    "    ordered = df.sort_values([group_col, value_col], ascending=[True, False])\n"
    "    return ordered.groupby(group_col).head(k)\n",
]


def _top_k(df, g, v, k):
    ordered = df.sort_values([g, v], ascending=[True, False])
    return ordered.groupby(g).head(k).reset_index(drop=True)


def check_top_k(student):
    top_k_per_group = student.function("top_k_per_group")
    sales = pd.DataFrame({
        "category": ["fruit", "dairy", "fruit", "dairy", "fruit", "bakery", "dairy"],
        "product": ["apples", "milk", "pears", "cheese", "plums", "bread", "butter"],
        "sold": [120, 95, 80, 40, 150, 60, 70],
    })
    for k in (2, 1):
        _expect_frame(student, top_k_per_group(sales, "category", "sold", k),
                      _top_k(sales, "category", "sold", k),
                      f'top_k_per_group(sales, "category", "sold", {k})')
    players = pd.DataFrame({
        "team": ["red", "blue", "red", "blue", "blue"],
        "name": ["Ana", "Ben", "Cy", "Dee", "Eli"],
        "points": [7, 12, 3, 9, 15],
    })
    _expect_frame(student, top_k_per_group(players, "team", "points", 3),
                  _top_k(players, "team", "points", 3),
                  'top_k_per_group(players, "team", "points", 3) (team red has only 2 players)')


# --------------------------------------------------------------------------- #
# 4. merge-and-aggregate (2 points)
# --------------------------------------------------------------------------- #

MERGE_STARTER = """\
import pandas as pd


def merge_and_aggregate(orders, products):
    # orders: columns order_id, product_id, quantity
    # products: columns product_id, name, unit_price
    # Return a DataFrame with the columns "name" and "revenue":
    # revenue = total of quantity * unit_price for each product name,
    # only for products that were ordered and orders whose product is
    # known; sorted by revenue, largest first; index 0, 1, 2, ...
    ...
"""

MERGE_SOLUTION = """\
import pandas as pd


def merge_and_aggregate(orders, products):
    both = orders.merge(products, on="product_id")
    both["revenue"] = both["quantity"] * both["unit_price"]
    totals = both.groupby("name", as_index=False)["revenue"].sum()
    totals = totals.sort_values("revenue", ascending=False)
    return totals.reset_index(drop=True)
"""

MERGE_WRONG = [
    # a left merge from products keeps products that were never ordered
    "import pandas as pd\n\n\ndef merge_and_aggregate(orders, products):\n"
    "    both = products.merge(orders, on=\"product_id\", how=\"left\")\n"
    "    both[\"revenue\"] = both[\"quantity\"] * both[\"unit_price\"]\n"
    "    totals = both.groupby(\"name\", as_index=False)[\"revenue\"].sum()\n"
    "    return totals.sort_values(\"revenue\", ascending=False).reset_index(drop=True)\n",
    # quantities summed, prices forgotten
    "import pandas as pd\n\n\ndef merge_and_aggregate(orders, products):\n"
    "    both = orders.merge(products, on=\"product_id\")\n"
    "    totals = both.groupby(\"name\", as_index=False)[\"quantity\"].sum()\n"
    "    totals = totals.rename(columns={\"quantity\": \"revenue\"})\n"
    "    return totals.sort_values(\"revenue\", ascending=False).reset_index(drop=True)\n",
    # not sorted by revenue
    "import pandas as pd\n\n\ndef merge_and_aggregate(orders, products):\n"
    "    both = orders.merge(products, on=\"product_id\")\n"
    "    both[\"revenue\"] = both[\"quantity\"] * both[\"unit_price\"]\n"
    "    return both.groupby(\"name\", as_index=False)[\"revenue\"].sum()\n",
]


def _merge_aggregate(orders, products):
    both = orders.merge(products, on="product_id")
    both["revenue"] = both["quantity"] * both["unit_price"]
    totals = both.groupby("name", as_index=False)["revenue"].sum()
    return totals.sort_values("revenue", ascending=False).reset_index(drop=True)


def check_merge(student):
    merge_and_aggregate = student.function("merge_and_aggregate")
    products = pd.DataFrame({
        "product_id": [1, 2, 3, 4],
        "name": ["pen", "notebook", "stapler", "eraser"],
        "unit_price": [1.5, 3.0, 12.0, 0.5],
    })
    orders = pd.DataFrame({
        "order_id": [101, 102, 103, 104, 105, 106],
        "product_id": [1, 2, 1, 3, 99, 2],
        "quantity": [10, 2, 4, 1, 5, 3],
    })
    _expect_frame(student, merge_and_aggregate(orders, products),
                  _merge_aggregate(orders, products),
                  "merge_and_aggregate(orders, products) (product 99 is unknown, the eraser "
                  "was never ordered)", check_dtype=False, check_exact=False)
    products2 = pd.DataFrame({"product_id": [7, 8], "name": ["mug", "plate"],
                              "unit_price": [4.25, 6.0]})
    orders2 = pd.DataFrame({"order_id": [1, 2, 3], "product_id": [8, 7, 7],
                            "quantity": [1, 3, 1]})
    _expect_frame(student, merge_and_aggregate(orders2, products2),
                  _merge_aggregate(orders2, products2),
                  "merge_and_aggregate of 3 orders of mugs (4.25) and plates (6.0)",
                  check_dtype=False, check_exact=False)


# --------------------------------------------------------------------------- #
# 5. pivot-wide: long table to wide table
# --------------------------------------------------------------------------- #

PIVOT_STARTER = """\
import pandas as pd


def pivot_wide(df):
    # df: a long table with the columns date, city, temp
    #     (at most one row per date and city)
    # Return a wide table: one row per date (the index), one column per
    # city, the temperatures as values; NaN where a reading is missing.
    ...
"""

PIVOT_SOLUTION = """\
import pandas as pd


def pivot_wide(df):
    return df.pivot(index="date", columns="city", values="temp")
"""

PIVOT_WRONG = [
    # rows and columns swapped
    "import pandas as pd\n\n\ndef pivot_wide(df):\n"
    "    return df.pivot(index=\"city\", columns=\"date\", values=\"temp\")\n",
    # missing readings filled with 0
    "import pandas as pd\n\n\ndef pivot_wide(df):\n"
    "    return df.pivot_table(index=\"date\", columns=\"city\", values=\"temp\", fill_value=0)\n",
    # the date becomes the index, nothing is pivoted
    "import pandas as pd\n\n\ndef pivot_wide(df):\n    return df.set_index(\"date\")\n",
]


def _pivot(df):
    return df.pivot(index="date", columns="city", values="temp")


def check_pivot(student):
    pivot_wide = student.function("pivot_wide")
    readings = pd.DataFrame({
        "date": ["2026-01-01", "2026-01-01", "2026-01-02", "2026-01-02", "2026-01-03"],
        "city": ["Oslo", "Lima", "Oslo", "Lima", "Oslo"],
        "temp": [-3.0, 24.5, -5.5, 23.0, -1.0],
    })
    cases = (
        (readings, "pivot_wide(readings) (Lima has no reading on 2026-01-03)"),
        (pd.DataFrame({"date": ["d2", "d1", "d1"], "city": ["Rome", "Rome", "Cairo"],
                       "temp": [14.0, 12.0, 21.0]}),
         "pivot_wide of 3 readings for Rome and Cairo"),
        (pd.DataFrame({"date": ["2026-07-14"], "city": ["Paris"], "temp": [28.0]}),
         "pivot_wide of a single reading"),
    )
    for df, what in cases:
        got = pivot_wide(df)
        expected = _pivot(df)
        assert isinstance(got, pd.DataFrame), f"{what}: return a DataFrame, got {student.typename(got)}"
        assert list(got.index) == list(expected.index), (
            f"{what}: expected one row per date {list(expected.index)} as the index, "
            f"got the index {list(got.index)}"
        )
        _expect_frame(student, got, expected, what, check_names=False, check_dtype=False)


class Env:
    def __init__(self):
        pass

    def exercises(self):
        return [
            # -- practice: Read and Inspect --
            Exercise(
                key="read-prices", title="Read CSV text into a DataFrame", points=0,
                starter=READ_PRICES_STARTER,
                examples=['read_prices("product,price\\nmilk,1.15\\n")  # 1 row, 2 columns'],
                check=check_read_prices, solution=READ_PRICES_SOLUTION, wrong=READ_PRICES_WRONG,
            ),
            Exercise(
                key="inspect-choice", kind="choice", points=0,
                title="Which call lists every column with its dtype and non-missing count?",
                choices=INSPECT_CHOICES, check=check_inspect_choice,
                solution="df.info()", wrong=["df.describe()", "df.head()"],
            ),
            # -- practice: Select and Filter --
            Exercise(
                key="cheap-products", title="Filter rows and keep two columns", points=0,
                starter=CHEAP_STARTER,
                examples=["cheap_products(shop, 3.5)  # milk, bread, eggs (price <= 3.5)"],
                check=check_cheap_products, solution=CHEAP_SOLUTION, wrong=CHEAP_WRONG,
            ),
            Exercise(
                key="loc-iloc", kind="text", points=0,
                title="Predict: one value with loc, one with iloc",
                check=check_loc_iloc, solution="Rome 22",
                wrong=["Lima 22", "Rome 18", "Oslo 22"],
            ),
            # -- practice: Cleaning Data --
            Exercise(
                key="parse-prices", title="Price strings to numbers", points=0,
                starter=PARSE_PRICES_STARTER,
                examples=['parse_prices(pd.Series(["$4.50", "$1,299.00"]))  # 4.5, 1299.0'],
                check=check_parse_prices, solution=PARSE_PRICES_SOLUTION, wrong=PARSE_PRICES_WRONG,
            ),
            Exercise(
                key="missing-per-column", title="Count the missing values of each column", points=0,
                starter=MISSING_STARTER,
                examples=["missing_per_column(survey)  # name 1, age 2, city 0"],
                check=check_missing, solution=MISSING_SOLUTION, wrong=MISSING_WRONG,
            ),
            # -- practice: groupby and merge --
            Exercise(
                key="total-by-category", title="Total amount per category", points=0,
                starter=TOTAL_STARTER,
                examples=["total_by_category(expenses)  # food 85.0, rent 800.0, transport 42.0"],
                check=check_total, solution=TOTAL_SOLUTION, wrong=TOTAL_WRONG,
            ),
            Exercise(
                key="merge-rows", kind="choice", points=0,
                title="How many rows does the inner merge have?",
                choices=MERGE_CHOICES, check=check_merge_rows, solution="3", wrong=["5", "7"],
            ),
            # -- scored check --
            Exercise(
                key="load-and-clean", title="Load and clean a sales file", points=2,
                starter=LOAD_STARTER,
                examples=["load_and_clean(SALES)  # 4 rows: the duplicate and the row without "
                          "quantity are gone"],
                check=check_load_and_clean, solution=LOAD_SOLUTION, wrong=LOAD_WRONG,
            ),
            Exercise(
                key="mean-by-group", title="Mean of a column per group", points=1,
                starter=MEAN_STARTER,
                examples=['mean_by_group(grades, "class", "grade")  # A 12.5, B 12.5, C 13.0'],
                check=check_mean_by_group, solution=MEAN_SOLUTION, wrong=MEAN_WRONG,
            ),
            Exercise(
                key="top-k-per-group", title="The top k rows of each group", points=1,
                starter=TOPK_STARTER,
                examples=['top_k_per_group(sales, "category", "sold", 1)  # one row per category'],
                check=check_top_k, solution=TOPK_SOLUTION, wrong=TOPK_WRONG,
            ),
            Exercise(
                key="merge-and-aggregate", title="Revenue per product: merge, then aggregate",
                points=2, starter=MERGE_STARTER,
                examples=["merge_and_aggregate(orders, products)  # columns name, revenue"],
                check=check_merge, solution=MERGE_SOLUTION, wrong=MERGE_WRONG,
            ),
            Exercise(
                key="pivot-wide", title="From a long table to a wide table", points=1,
                starter=PIVOT_STARTER,
                examples=["pivot_wide(readings)  # index = dates, columns = Lima, Oslo"],
                check=check_pivot, solution=PIVOT_SOLUTION, wrong=PIVOT_WRONG,
            ),
        ]
