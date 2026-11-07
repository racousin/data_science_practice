# Testing the Agent

In the tournament, one crash or one slow move loses a whole match, and one
illegal move loses a game. Tests catch those mistakes before your opponents do. This
lesson turns the checks of module 7 into a test strategy for the project:
tests for the helpers, scenario tests for the agent, timing, and many games
against the random player.

<!-- notes: 30 minutes. The key idea is that a test that cannot fail is
useless: the practice exercise runs the students' tests against broken
versions of drop_row ("mutants"). The mutant that ignores the opponent's
channel catches almost everyone the first time. Locally, tests run with
`python -m pytest`; in Colab, `!python -m pytest -q`. -->

---

## Test functions

A test is a function whose name starts with `test_` and that uses `assert`.
`pytest` finds every such function in the files named `test_*.py` and runs
it: a test passes if it raises nothing.

```python
# test_connect4.py
from connect4 import drop_row, from_text

def test_drop_row_empty_column():
    board = from_text(".......", ".......", ".......",
                      ".......", ".......", ".......")
    assert drop_row(board, 3) == 5
```

```bash
python -m pytest -q      # 1 passed
```

Put the helpers in a module `connect4.py` and the tests in
`test_connect4.py`: the agent file then imports the same tested code.

---

## Positions drawn as text

The `from_text` drawing of *The Game* makes a test read like the situation
it checks:

```python
def test_vertical_four_wins():
    board = from_text(".......",
                      ".......",
                      "O......",
                      "O......",
                      "O..X...",
                      "OXXX...")
    assert is_winning(board, 1)          # four O in column 0
    assert not is_winning(board, 0)      # X has only three
```

Test both answers, `True` and `False`, and the edges of the board: a line
that ends in the last column or the top row is where off-by-one bugs hide.

---

## A test must be able to fail

A test that passes on correct code proves little: it must also **fail on
wrong code**. One way to judge your tests is to run them against
deliberately broken versions of the function, called **mutants**: a scan in
the wrong direction, a forgotten channel, a loop that stops one row early.
Good tests fail on every mutant.

| mutant of `drop_row` | caught by a test with |
|---|---|
| scans from the top | an empty column (expects row 5) |
| ignores the opponent's tokens | a column holding `O` tokens |
| never checks row 0 | a column with only the top cell free |

---

## Practice: tests that catch a broken drop_row

`drop_row(observation, col)` returns the row (0 at the top, 5 at the
bottom) where a token dropped in column `col` lands, or `None` if the
column is full. Write `test_` functions that check it; do not write
`drop_row` itself, the check provides it. Your tests are run against a
correct `drop_row`, where they must all pass, and against the three
broken versions of the table above, where at least one test must fail for
each. The starter gives `empty_board()` and a first test; add tests for a
column holding tokens of both players, a column with a single free cell at
the top, and a full column.

```mlarena:exercise id={{pfz-12-project-connect-four}} key=test-drop-row
```

---

## Scenario tests for the agent

Test the agent's decisions on positions where the right move is known:

```python
def test_agent_wins_when_it_can():
    board = from_text(".......", ".......", ".......",
                      ".......", "OOO....", "XXX....")
    agent = Agent()
    mask = [1] * 7
    assert agent.choose_action(board, action_mask=mask) == 3

def test_agent_never_plays_a_full_column():
    ...   # a board with full columns: the move must have mask 1
```

Also test the position where it must block, and one where every column but
one is full.

---

## Timing every move

The limit is 0.25 s per move, measured by the platform on a machine slower
than a recent laptop: aim for less than 0.1 s. What matters is the
**slowest** move, not the average.

```python
import time

durations = []
for board in test_positions:
    start = time.perf_counter()
    agent.choose_action(board, action_mask=mask_of(board))
    durations.append(time.perf_counter() - start)
print(f"slowest move: {max(durations):.3f} s")
```

`time.perf_counter()` reads a clock in seconds: the difference between two
readings is the time spent in between.

---

## Many games against the random player

A rule-based agent should beat the random agent in at least 90 games out
of 100. Play with the PettingZoo loop of *The Game*, **alternating the
seats** so that each agent starts half of the games, and count the results:

```python
wins = 0
for game in range(100):
    first, second = (mine, rnd) if game % 2 == 0 else (rnd, mine)
    winner = play_game(first, second)       # the PettingZoo loop
    wins += winner is mine
print(f"{wins} wins out of 100")
```

Without alternating, the result mixes the agent's strength with the
advantage of playing first.

---

## Check yourself

1. Why is a test that passes on correct code not enough?
2. Which board would catch a `drop_row` that only looks at channel 0?
3. Why measure the maximum time per move rather than the mean?

<details>
<summary>Answers</summary>

1. It must also fail on wrong code; otherwise it would pass whatever the
   code does.
2. A column holding opponent tokens (`O`): the broken version sees them as
   empty cells.
3. A single slow move loses the match; a good average does not prevent it.

</details>
