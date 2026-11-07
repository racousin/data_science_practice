"""
Agent template — Connect Four (Python from Zero).

The platform drives your agent in this order:
  1. Agent()                                   constructor, no argument
  2. setup(observation_space, action_space)    once, before the first game
     (the spaces arrive dict-encoded; decode them with
     flexkit.spaces.decode_space)
  3. reset(env_player_name, episode_index)     at the start of EVERY game
     (REQUIRED: your seat, "player_0" or "player_1", is drawn at random
     for each game)
  4. choose_action(observation, reward, terminated, truncated, info, action_mask)
     on each of your turns; return the column to play (0 to 6) and
     respect action_mask (1 = the column is not full)

observation: array of shape (6, 7, 2); observation[:, :, 0] = your tokens,
observation[:, :, 1] = the opponent's tokens; row 0 is the top row.
"""
import random


class Agent:
    def __init__(self):
        self.observation_space = None
        self.action_space = None
        self.env_player_name = ""
        self.episode_index = 0

    def setup(self, observation_space, action_space):
        # flexkit is provided by the platform (you do not need it to run
        # this file locally); it is imported here so that `import agent`
        # works anywhere.
        from flexkit.spaces import decode_space
        self.observation_space = decode_space(observation_space)
        self.action_space = decode_space(action_space)
        return True

    def reset(self, env_player_name, episode_index):
        self.env_player_name = env_player_name
        self.episode_index = episode_index
        return True

    def choose_action(self, observation, reward=0.0, terminated=False,
                      truncated=False, info=None, action_mask=None):
        if terminated or truncated:
            return None
        if action_mask is not None:
            legal = [i for i, ok in enumerate(action_mask) if ok]
            if legal:
                # TODO: replace the random choice by your strategy over
                # the allowed columns.
                return random.choice(legal)
        return self.action_space.sample()
