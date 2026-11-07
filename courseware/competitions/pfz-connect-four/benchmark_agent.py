"""Benchmark agent — Connect Four, Python from Zero.

Simple rules, in order:
  1. win at once if a winning move exists;
  2. else block a winning move of the opponent;
  3. else play the most central free column (3, 2, 4, 1, 5, 0, 6),
     drawing at random among the columns at the same distance from the centre.

Observation: array (6, 7, 2). observation[:, :, 0] = my tokens,
observation[:, :, 1] = the opponent's tokens; row 0 is the top row.
action_mask: 7 values, 1 if the column is not full.
"""
import random

ROWS, COLS = 6, 7


def drop_row(board, col):
    """Row where a token played in `col` lands (None if the column is full)."""
    for row in range(ROWS - 1, -1, -1):
        if board[row][col] == 0:
            return row
    return None


def is_win(board, player, row, col):
    """True if placing `player` at (row, col) lines up four tokens."""
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        count = 1
        for sign in (1, -1):
            r, c = row + sign * dr, col + sign * dc
            while 0 <= r < ROWS and 0 <= c < COLS and board[r][c] == player:
                count += 1
                r, c = r + sign * dr, c + sign * dc
        if count >= 4:
            return True
    return False


class Agent:
    def __init__(self):
        self.env_player_name = ""

    def setup(self, observation_space, action_space):
        return True

    def reset(self, env_player_name, episode_index):
        self.env_player_name = env_player_name
        return True

    def choose_action(self, observation, reward=0.0, terminated=False,
                      truncated=False, info=None, action_mask=None):
        if terminated or truncated:
            return None
        # Board: 1 = me, 2 = opponent, 0 = empty.
        board = [[0] * COLS for _ in range(ROWS)]
        for r in range(ROWS):
            for c in range(COLS):
                if observation[r][c][0]:
                    board[r][c] = 1
                elif observation[r][c][1]:
                    board[r][c] = 2
        legal = [c for c in range(COLS) if action_mask[c]]

        for player in (1, 2):  # 1: win, 2: block
            for col in legal:
                row = drop_row(board, col)
                if is_win(board, player, row, col):
                    return col

        best = min(abs(col - 3) for col in legal)
        return random.choice([col for col in legal if abs(col - 3) == best])
