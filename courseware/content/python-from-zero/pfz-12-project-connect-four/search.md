# Looking Ahead: Search

Rules look one move ahead. A **search** looks several moves ahead: it
imagines every move, every reply, every answer to the reply, and picks the
move that leads to the best position even if the opponent plays well. This
lesson presents minimax, adapts it to Connect Four within the time limit,
and ends with submitting your player to the course's Connect Four
tournament.

<!-- notes: 40 minutes, plus the submission. Do the nested-list practice
before touching the board: once minimax on a tree is clear, the board
version only adds "children = the boards after each valid move". The
delicate point is time: 0.25 s round trip on a slower machine, and one
overrun loses the match. Iterative deepening with a budget around 0.08 s is
the safe pattern. Have each group submit once only: every run of the submit
cell creates a submission. -->

---

## The game tree

From a position, each valid move leads to a new position; from each of
those, each reply leads to another, and so on. These positions form a
**tree**: the current position is the root, the moves are the branches,
and the positions where we stop looking are the **leaves**.

Give each leaf a value from my point of view: high is good for me, low is
good for the opponent. The question is then: which branch should I take,
knowing that the opponent chooses the replies?

---

## Minimax

On my turn I choose the move with the **maximum** value; on the opponent's
turn, they choose the move with the **minimum** value. The value of a
position is computed from the leaves upwards:

- a leaf has its own value;
- a position where I move is worth the **max** of its children;
- a position where the opponent moves is worth the **min** of its children.

The two players alternate at each level. With a tree written as nested
lists, `[[3, 5], [2, 9]]` (I move at the root, the opponent below), the
opponent would answer 3 in the left branch and 2 in the right one: I take
the left branch, worth **3**.

---

## A function that calls itself

A tree of lists has lists inside lists, to any depth: no fixed number of
nested loops can walk it. A function can instead **call itself** on each
child, which is called **recursion**. This one adds up every leaf:

```python
def total(node):
    if not isinstance(node, list):
        return node                          # a leaf: its own value
    return sum([total(child) for child in node])

total([[3, 5], [2, 9]])                      # 19
total(7)                                     # 7
```

On a list, `total` calls itself on each child; on a number, it returns at
once, which is what makes the calls stop. `isinstance(node, list)` tells a
list from a number.

---

## Practice: minimax on a tree of lists

Write `minimax(node, maximizing)`. A `node` is either a number (a leaf's
value) or a list of child nodes. `maximizing` is `True` when the player
to move at this node takes the maximum, `False` when they take the
minimum; it flips at each level. Return the minimax value of the node. For
example, `minimax([[3, 5], [2, 9]], True)` returns `3`, and
`minimax(7, True)` returns `7`. As `total` above, the function calls
itself on each child, with `maximizing` flipped.

```mlarena:exercise id={{pfz-12-project-connect-four}} key=minimax-tree
```

---

## Practice: predict a minimax value

I move at the root of the tree `[[4, 8], [6, 1], [7, 5]]`, the opponent
moves at the level below, and the numbers are the leaves. What is the
minimax value of the root? Answer with a number.

```mlarena:exercise id={{pfz-12-project-connect-four}} key=minimax-value
```

---

## Minimax on the board

On the board, the children of a position are the boards after each valid
move. A full game tree is far too large, so the search stops at a **depth**
and scores the position there with an **evaluation function**:

```python
def minimax(obs, depth, maximizing):
    if is_winning(obs, 0):
        return 1000
    if is_winning(obs, 1):
        return -1000
    moves = valid_moves(obs)
    if depth == 0 or not moves:
        return evaluate(obs)
    channel = 0 if maximizing else 1
    values = [minimax(play_move(obs, col, channel), depth - 1,
                      not maximizing) for col in moves]
    return max(values) if maximizing else min(values)
```

The agent plays the column whose child has the best value.

---

## An evaluation function

`evaluate` guesses who is better off in an unfinished position. A common
choice looks at every window of four cells (horizontal, vertical,
diagonal) and adds points:

| window holds | points |
|---|---|
| 3 of mine and 1 empty | +5 |
| 2 of mine and 2 empty | +2 |
| 3 of the opponent's and 1 empty | −4 |
| a token of each player | 0 (nobody can use it) |

Add a small bonus for each of my tokens in the centre column. A better
evaluation lets a shallow search play well.

---

## Pruning and the time limit

Each extra level multiplies the work by up to 7: depth 4 already means
about 2,400 positions. **Alpha-beta pruning** skips the branches that
cannot change the result (as soon as the opponent has a reply worse for me
than a move I already have, the rest of that branch is irrelevant); it
gives the same answer, much faster.

The limit is 0.25 s per move. **Iterative deepening** stays safe: search at
depth 1, then 2, then 3, and so on, keep the best move of the last search
that finished, and stop before a time budget (about 0.08 s) is used up.
Each level can cost up to 7 times the previous one, so start a new depth
only if it can still finish within the budget:

```python
start = time.perf_counter()
best, depth = moves[0], 1
while depth <= 42:
    t0 = time.perf_counter()
    best = best_move(observation, depth)     # one full search
    took = time.perf_counter() - t0
    depth += 1
    if time.perf_counter() - start + 7 * took > 0.08:
        break                                # the next depth would not fit
```

---

## Preparing agent.py

The platform receives **one file** `agent.py` (up to 10 files are allowed,
but one is simplest). It must contain everything the agent uses: the
helpers, the evaluation, the search and the `Agent` class. Before
submitting:

1. run your tests on the exact code of `agent.py`;
2. play 100 games against the random player, seats alternating: expect
   95 wins or more;
3. check the slowest move over those games: under 0.1 s, to keep a margin
   below the 0.25 s limit;
4. check that it imports only the standard library and NumPy.

---

## Submitting to the tournament

The tournament is the challenge
[Connect Four — Python from Zero](/challenges/connect-four-python-from-zero);
its page has the full contract. Create an API key on ML-Arena (**Profile →
API Keys**) and keep it in Colab's **Secrets** panel under the name
`MLARENA_API_KEY`: never paste it in a cell. Write your file with a cell
whose first line is `%%writefile agent.py`: Colab saves the rest of the cell
in the file `agent.py`. Then, in another cell:

```python
!pip install -q mlarena-sdk
import mlarena
from google.colab import userdata

CHALLENGE_ID = ...     # the number given on the challenge page
client = mlarena.connect(api_key=userdata.get("MLARENA_API_KEY"))
client.submit(challenge_id=CHALLENGE_ID, files=["agent.py"],
              submission_name="my-team-minimax")
```

The challenge page gives `CHALLENGE_ID` in the same submission cell. Follow the
matches in the **Submissions** tab and your rank in the **Leaderboard**
tab; the ELO rating keeps moving for several hours.

---

## Check yourself

1. In minimax, who takes the minimum, and why?
2. Why does the search stop at a depth instead of playing every game to the
   end?
3. Why keep the move of the last *finished* search in iterative deepening?

<details>
<summary>Answers</summary>

1. The opponent: the values are from my point of view, and the opponent
   chooses the replies that are worst for me.
2. The tree grows by a factor of up to 7 per level; it cannot be explored
   in 0.25 s. The evaluation function scores the positions where it stops.
3. An interrupted search has not compared all the moves: its best move so
   far may be a bad one.

</details>
