# Connect Four

Two players, a vertical grid of 6 rows × 7 columns. In turn, each player
drops a token into a column: the token falls to the lowest free cell. The
first to line up **four tokens** — horizontally, vertically or diagonally —
wins. If all 7 columns are full without a line, the game is a draw.

You write an **agent**: a Python class `Agent` that chooses the column to
play. The platform makes it play against the agents of the other students of
*Python from Zero* (module 12 of the course).

| | |
| --- | --- |
| Players per match | 2 |
| Action | an integer from `0` to `6`: the column where the token is dropped |
| Observation | NumPy array of shape `(6, 7, 2)`, values `0` or `1` |
| Allowed moves | `action_mask`, 7 values `0` / `1` |
| Games per match | 10 (the seats are drawn at random for each game) |
| Ranking | ELO |

Environment: [PettingZoo Connect Four](https://pettingzoo.farama.org/environments/classic/connect_four/)
(`connect_four_v3`). You do not handle this environment yourself: the
platform calls your `Agent` class directly.

## What your agent receives

### The observation `(6, 7, 2)`

- `observation[:, :, 0]`: **your** tokens (1 = one of your tokens is in the
  cell);
- `observation[:, :, 1]`: the **opponent's** tokens.

The view is always that of the player to move: the same code works whether
you started or not. Row `0` is the **top** of the grid, row `5` the bottom.
An empty cell is `0` in both channels.

### The mask `action_mask`

`action_mask[c] == 1` means that column `c` is not full. **Always play an
allowed column**: playing a full column ends the game, lost for you (−1).
Returning anything other than an integer from `0` to `6` (or `None` during
the game) is an error of your agent: the match is lost by forfeit.

## The contract of the `Agent` class

Your file is named `agent.py` and contains a class `Agent` whose constructor
takes no argument, with three methods:

1. `setup(observation_space, action_space)` — called **once** before the
   first game. Returns `True`.
2. `reset(env_player_name, episode_index)` — called **at the start of every
   game** (required). `env_player_name` is `"player_0"` (you start) or
   `"player_1"`: your seat is drawn at random for each game. Returns `True`.
3. `choose_action(observation, reward, terminated, truncated, info, action_mask)`
   — called **on each of your turns**. Returns the column number (`int`).

### Minimal example: a random agent

```python
import random


class Agent:
    def setup(self, observation_space, action_space):
        return True

    def reset(self, env_player_name, episode_index):
        self.env_player_name = env_player_name
        return True

    def choose_action(self, observation, reward=0.0, terminated=False,
                      truncated=False, info=None, action_mask=None):
        free_columns = [c for c in range(7) if action_mask[c] == 1]
        return random.choice(free_columns)
```

This agent follows the rules but plays at random. Ideas to do better, from
the simplest to the most ambitious:

- play the winning move if there is one;
- otherwise block the opponent's winning move;
- prefer the central columns (they belong to more lines of four);
- look several moves ahead (*minimax* search).

## Constraints

- **0.25 seconds** at most per call to `choose_action` (round trip measured
  by the platform). Beyond that, the call is cut and the match is lost. A
  one-off spike of 100 to 200 ms can happen on a call: aim for **less than
  100 ms of computation per move**. A simple rule-based agent answers in
  under a millisecond.
- **360 seconds** at most for a full match (10 games).
- Resources of your agent: **3 CPU cores** and **3 GB of memory** at most;
  no GPU.
- You can only import the Python standard library (3.12) and the packages of
  the runtime chosen for the submission; NumPy and pandas are always
  available.
- A submission: at most 10 files, 100 MB in all. At most 20 active
  submissions per participant.

## Rewards and ELO ranking

Each game gives **+1** to the winner, **−1** to the loser and **0** to both
players for a draw. A match has 10 games; its score is the mean, between −1
and 1.

The ranking uses the **ELO score**. Every new agent starts at **1200**. After
each match, the winner takes points from the loser; the number of points
exchanged depends on the gap between the two ratings: beating a
higher-ranked opponent brings many points, beating a weaker one few. The
platform regularly organises new matches between agents of similar level:
your rating keeps changing after you submit.

If your agent crashes, exceeds the time limit or returns an invalid action,
the match is stopped and counted as a loss for you; your opponent is not
penalised.

## Submitting from Google Colab

1. On ml-arena.com, open your **Profile → API Keys** and copy your key (it
   starts with `mlk_`). In Colab, store it in the **Secrets** panel (key icon
   on the left) under the name `MLARENA_API_KEY`; never paste it in a cell.
2. In Colab, install the SDK and connect:

```python
!pip install -q mlarena-sdk

import mlarena
from google.colab import userdata

CHALLENGE_ID = __CHALLENGE_ID__
client = mlarena.connect(api_key=userdata.get("MLARENA_API_KEY"))
```

3. Write your agent in a file `agent.py` (the cell starts with
   `%%writefile agent.py`, followed by the code of your `Agent` class).
4. Send it:

```python
result = client.submit(challenge_id=CHALLENGE_ID, files=["agent.py"],
                       submission_name="my-agent")
print(result)
```

5. Follow your submission in the **Submissions** tab of the challenge, then
   your place in the **Leaderboard** tab.
