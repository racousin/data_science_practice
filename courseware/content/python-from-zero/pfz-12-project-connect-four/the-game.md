# The Game

The last module is a project: you program a **Connect Four player** in
Python and enter it in the course's Connect Four tournament on ML-Arena,
where it plays the players of the other students. This lesson presents the
game, the board exactly as your program receives it, and the contract your
player must follow.

<!-- notes: 30 minutes. Present the project, not the solution: the code comes
in the next three lessons. Check that everyone has an ML-Arena account and an
API key (Profile -> API Keys) before the search lesson, where they submit.
The single hardest point of the whole project is the observation: row 0 at
the top, and channel 0 is always "the player to move", not "player_0". Spend
time on it here. Frequent question: "do we need AI?" No: a well-written
minimax beats most agents; reinforcement learning is outside the project. -->

---

## The project

You build the player in three levels, each tested before the next:

1. **Random**: a legal column at random. The baseline to beat.
2. **Rule-based**: win if you can, otherwise block the opponent, otherwise
   prefer the centre (lesson *A Rule-Based Agent*).
3. **Search**: look several moves ahead with minimax (lesson *Looking
   Ahead: Search*).

The module's check, *Check — Game Helpers*, grades the small board functions
every level relies on. The tournament ranks your final player against
the other players; it does not count in the module's check.

---

## The rules

- A vertical grid of **6 rows × 7 columns**. Two players drop a token in
  turn into a column; the token falls to the **lowest free cell**.
- The first player to line up **four tokens** wins: horizontally,
  vertically, or on one of the two diagonals.
- A full column can no longer be played. A full grid without a line of four
  is a **draw**.

A game lasts at most 42 moves. The player who starts has a small advantage,
which is why the tournament draws the seats at random for every game: over
a match, each player starts about as often as the other.

---

## The board your program sees

Your program never sees a picture: it receives the **observation**, a NumPy
array of shape `(6, 7, 2)` with values 0 or 1.

- `observation[:, :, 0]`: the tokens of the player **to move** (you);
- `observation[:, :, 1]`: the tokens of the **opponent**;
- row `0` is the **top** row, row `5` the bottom; column `0` is on the left.

```python
observation[5, 3, 0]   # 1 if I have a token at the bottom of column 3
observation[5, 3, 1]   # 1 if the opponent has one there
observation[0, 3]      # array([0, 0], dtype=int8): the top cell of column 3 is empty
```

The view is always that of the player to move: the same code works whether
you started the game or not.

---

## Drawing boards as text

Tests and examples are easier to read with boards drawn as text: six strings
of seven characters, `X` for my tokens, `O` for the opponent's, `.` for
empty. This function builds the observation from such a drawing:

```python
import numpy as np

def from_text(*rows):
    obs = np.zeros((6, 7, 2), dtype=np.int8)
    for r, line in enumerate(rows):
        for c, ch in enumerate(line):
            if ch == "X":
                obs[r, c, 0] = 1
            elif ch == "O":
                obs[r, c, 1] = 1
    return obs
```

---

## Practice: from the observation to a grid

Many players first turn the observation into a single 6 × 7 grid. Write
`to_grid(observation)`: it returns a 6 × 7 grid (a list of lists or a NumPy
array) where each cell holds `0` if it is empty, `1` if it holds my token
(channel 0), `2` if it holds the opponent's token (channel 1). Row 0 of the
grid is row 0 of the observation. For example, for the bottom row
`.XOXXO.`, `to_grid(observation)[5]` is `[0, 1, 2, 1, 1, 2, 0]`. A
NumPy one-liner exists, but loops are fine.

```mlarena:exercise id={{pfz-12-project-connect-four}} key=to-grid
```

---

## Practice: where does the token land?

A player drops a token into a column that is completely empty. In which row
of the observation does the token end up?

```mlarena:exercise id={{pfz-12-project-connect-four}} key=landing-row
```

---

## The contract: an Agent class

On ML-Arena you do not run the game: you hand in a file `agent.py`, and the
platform calls your class.

```python
class Agent:
    def setup(self, observation_space, action_space):
        return True                  # once, before the first game

    def reset(self, env_player_name, episode_index):
        return True                  # before every game: your seat may change

    def choose_action(self, observation, reward=0.0, terminated=False,
                      truncated=False, info=None, action_mask=None):
        ...                          # return a legal column (int)
```

`action_mask` holds 7 values: `action_mask[c] == 1` when column `c` is not
full. Playing a full column loses the game (−1). Crashing, returning
something that is not a column number, or taking more than **0.25 s** for a
move stops the match, and it counts as a loss.

---

## A random agent

The simplest valid player picks a column at random among the legal ones:

```python
import random
class Agent:
    def setup(self, observation_space, action_space):
        return True

    def reset(self, env_player_name, episode_index):
        return True

    def choose_action(self, observation, reward=0.0, terminated=False,
                      truncated=False, info=None, action_mask=None):
        legal = [c for c in range(7) if action_mask[c] == 1]
        return random.choice(legal)
```

`random.choice(items)` returns one item of the list, drawn at random; the
module `random` is part of the standard library.

---

## Playing a game on your computer

The tournament runs the game with the PettingZoo library
(`pip install "pettingzoo[classic]"`). You can run a game the same way:

```python
from pettingzoo.classic import connect_four_v3

env = connect_four_v3.env()
env.reset(seed=0)
players = {"player_0": Agent(), "player_1": Agent()}
for name in env.agent_iter():
    obs, reward, terminated, truncated, info = env.last()
    action = None
    if not (terminated or truncated):
        action = players[name].choose_action(
            obs["observation"], action_mask=obs["action_mask"])
    env.step(action)
```

`env.last()` returns what the player to move sees; `env.step(column)` plays.

---

## The tournament

The course's Connect Four tournament is the challenge
[Connect Four — Python from Zero](/challenges/connect-four-python-from-zero).
Its page details the contract, the limits and how to submit.

- A **match** is 10 games, the seats drawn at random for each game; each
  game gives +1 to the winner, −1 to the loser, 0 for a draw.
- The ranking is an **ELO** rating: every agent starts at 1200; beating a
  higher-rated agent brings more points than beating a weaker one.
- New matches are played regularly: the rating keeps moving after you
  submit.

You submit once your player is tested, at the end of the lesson *Looking
Ahead: Search*.

---

## Check yourself

1. What does `observation[0, 6, 1] == 1` mean?
2. Why must `reset` not assume that your agent plays first?
3. What happens if your agent returns a column whose `action_mask` value is
   0?

<details>
<summary>Answers</summary>

1. The opponent has a token in the top cell of the rightmost column (so
   that column is full).
2. The seat is drawn at random for each game: `reset` tells you which seat
   you have, and the observation is always from the point of view of the
   player to move.
3. The move is illegal: the game is lost.

</details>
