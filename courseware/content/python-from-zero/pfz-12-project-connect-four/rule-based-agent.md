# A Rule-Based Agent

A random player loses to anyone who pays attention. A few rules, applied in
order, already make a strong beginner: win when you can, block when you
must, avoid giving the opponent a win, prefer the centre. Each rule is a few
lines on top of small functions about the board, which this lesson
introduces.

<!-- notes: 40 minutes. The four board helpers (valid_moves, drop_row,
play_move, is_winning) are graded in the module check: here, describe them
and let students write them, do not hand out full solutions. The is_winning
idea (start cell + direction, stay inside the board) is the core: draw the
four directions. Ask why "win" must come before "block" before revealing the
practice answer. -->

---

## Four helper functions

Every rule needs the same questions about a board. Write each as a function
of the observation, so that it can be tested alone:

| function | returns |
|---|---|
| `valid_moves(observation)` | the list of columns whose top cell is empty |
| `drop_row(observation, col)` | the row where a token in `col` lands, or `None` |
| `play_move(observation, col, channel)` | a **new** board with one more token |
| `is_winning(observation, channel)` | `True` if `channel` has four in a row |

`channel` is 0 for me and 1 for the opponent, as in the observation. You
write and check these four functions (and one more) in the lesson *Check —
Game Helpers*: start them now, in that lesson's exercises.

---

## Landing and playing a move

A token falls to the lowest empty cell: scan the column **from the bottom**
(row 5) up to row 0, and stop at the first cell that is empty in **both**
channels. If no cell is empty, the column is full.

To play a move without spoiling the current board, work on a copy:

```python
new = observation.copy()       # an independent array
new[row, col, channel] = 1     # one more token
```

Without `.copy()`, `new` would be the same array as `observation`, and
trying a move would change the board you are reasoning about.

---

## Four in a row: start and direction

Every line of four starts at some cell `(row, col)` and goes in one of four
directions `(dr, dc)`: right `(0, 1)`, down `(1, 0)`, down-right `(1, 1)`,
down-left `(1, -1)`. The four cells are `(row + i*dr, col + i*dc)` for
`i` in 0 to 3, and the last one must stay inside the board. For the
horizontal direction only, it reads:

```python
def has_horizontal_four(grid):
    for row in range(6):
        for col in range(4):          # start columns 0 to 3 only
            if all(grid[row, col + i] == 1 for i in range(4)):
                return True
    return False
```

`grid` is one channel, `observation[:, :, channel]`. `all(...)` is `True`
when every test inside it is `True`; the `for` inside the parentheses works
as in a list comprehension, without the brackets. `is_winning` does the same
for the four directions.

---

## The rules, in order

1. **Win**: if a move makes four in a row for me, play it.
2. **Block**: otherwise, if the opponent could make four in a row by playing
   a column, play that column first.
3. **Do not give a win**: avoid a column after which the opponent wins at
   once (often, playing just below the cell they need).
4. **Centre**: among the remaining columns, prefer the central ones; column
   3 belongs to more lines of four than any other.

```python
def choose_action(self, observation, reward=0.0, terminated=False,
                  truncated=False, info=None, action_mask=None):
    moves = valid_moves(observation)
    for channel in (0, 1):            # 0: can I win? 1: must I block?
        for col in moves:
            if is_winning(play_move(observation, col, channel), channel):
                return col
    return prefer_center(moves)
```

---

## Practice: prefer the centre

Write `prefer_center(moves)`. `moves` is a non-empty list of playable
columns (ints from 0 to 6). Return the column closest to the centre column
3. When two columns are at the same distance (2 and 4, for example), return
the smaller one. For example, `prefer_center([0, 1, 2, 4, 5, 6])` returns
`2`, and `prefer_center([5, 6])` returns `5`. Hint: `min` accepts a `key`
function, and the key can be a tuple.

```mlarena:exercise id={{pfz-12-project-connect-four}} key=prefer-center
```

---

## Practice: win or block?

It is your turn. Playing column 2 makes four in a row for you. The opponent
has three in a row and would win next turn by playing column 5. Which
column does a good agent play?

```mlarena:exercise id={{pfz-12-project-connect-four}} key=win-or-block
```

---

## Rule 3: do not give a win

After my move, the opponent moves. A column is **safe** if, once I have
played it, the opponent has no winning move. With `winning_move(board,
channel)`, the column where `channel` wins at once (or `None`), the safe
moves are:

```python
safe = [col for col in moves
        if winning_move(play_move(observation, col, 0), 1) is None]
candidates = safe if safe else moves    # all lose: play anyway
return prefer_center(candidates)
```

This rule replaces the last line of `choose_action`. When every move is
unsafe, the game is lost against a careful opponent; still return a legal
column.

---

## Check yourself

1. Why must `play_move` copy the observation?
2. Why does the rule "win" come before "block"?
3. Which starting columns are possible for a horizontal line of four, and
   why?

<details>
<summary>Answers</summary>

1. The agent tries many moves on the same position; without a copy, each
   trial would leave a token on the real board.
2. Winning ends the game at once; blocking only matters if the game goes
   on.
3. Columns 0 to 3: a line starting at column 4 would need columns 4 to 7,
   and the board stops at 6.

</details>
