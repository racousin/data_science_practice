# Check — Game Helpers

Five exercises on the board functions every Connect Four player relies on.
Each is worth 1 point, except `is_winning` and `winning_move`, worth 2
each (7 points in all).
Write your code under the exercise and press **Check** as often as you
like: hidden tests call your function on many boards, including cases not
shown here. The module is validated at **70 %** of the points. These are
the functions of your tournament agent: once they pass, copy them into
your `agent.py`.

---

## The board

Every function receives the board exactly as the tournament agent does: the
**observation**, a NumPy array of shape `(6, 7, 2)` with values 0 or 1.
`observation[:, :, 0]` holds my tokens, `observation[:, :, 1]` the
opponent's; `channel` is 0 for me and 1 for the opponent. Row 0 is the
**top** row, row 5 the bottom; column 0 is on the left.

When a check fails, its message draws the board as six lines of seven
characters, row 0 first: `X` for channel 0, `O` for channel 1, `.` for an
empty cell (the `from_text` drawing of the lesson *The Game*).

<!-- notes: About 40 minutes. Each exercise is checked on its own code, so
play-move and winning-move need the earlier functions pasted above them
(the starters say so). The messages print the failing board as text, X =
channel 0, O = channel 1, row 0 first. Most frequent fails: the bottom row
checked instead of the top row (valid-moves), a scan from the top
(drop-row), only one diagonal or a line ending in the last column missed
(is-winning), the last winning column returned instead of the first
(winning-move). -->

---

## 1. valid_moves: the playable columns

Write `valid_moves(observation)`. Return the list of the columns, in
increasing order, where a token can still be dropped: those whose **top**
cell (row 0) is empty in both channels. On an empty board it returns
`[0, 1, 2, 3, 4, 5, 6]`; on a full board, `[]`.

```mlarena:exercise id={{pfz-12-project-connect-four}} key=valid-moves
```

---

## 2. drop_row: where the token lands

Write `drop_row(observation, col)`. Return the row where a token dropped in
column `col` lands: the **lowest** cell of that column that is empty in
both channels (look from row 5 upwards). Return `None` if the column is
full. On an empty board, `drop_row(observation, 3)` is `5`; if column 3
holds two tokens, it is `3`.

```mlarena:exercise id={{pfz-12-project-connect-four}} key=drop-row
```

---

## 3. play_move: a new board with one more token

Write `play_move(observation, col, channel)`. Return a **new** array: a
copy of `observation` with one token of `channel` added in the cell where
it lands in column `col` (use your `drop_row`, pasted above it in the same
code). Do not modify `observation`. If the column is full, raise a
`ValueError`. Example: on an empty board, `play_move(observation, 3, 0)`
returns a board whose only token is at `[5, 3, 0]`.

```mlarena:exercise id={{pfz-12-project-connect-four}} key=play-move
```

---

## 4. is_winning: four in a row (2 points)

Write `is_winning(observation, channel)`. Return `True` if the tokens of
`channel` contain four in a row — horizontally, vertically, on a diagonal
going down to the right or on a diagonal going down to the left — and
`False` otherwise. Return a real `bool`. Only that channel counts: four
tokens in a row of which one is the opponent's is not a win. Example: with
the bottom row `...XXXX`, `is_winning(observation, 0)` is `True` and
`is_winning(observation, 1)` is `False`.

```mlarena:exercise id={{pfz-12-project-connect-four}} key=is-winning
```

---

## 5. winning_move: a column that wins now (2 points)

Write `winning_move(observation, channel)`. Return the **smallest** column
where dropping a token of `channel` wins the game at once, or `None` if no
column does. Paste your `valid_moves`, `drop_row`, `play_move` and
`is_winning` above it: try each valid column on a copy of the board and test
for a win. Example: with `XXX....` in the bottom row (and the opponent's
tokens above), `winning_move(observation, 0)` is `3`. Remember that a token
falls: a line of three in row 4 is completed only if the cell below the
fourth one is already filled.

```mlarena:exercise id={{pfz-12-project-connect-four}} key=winning-move
```
