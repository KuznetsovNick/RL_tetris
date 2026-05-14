from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.wrappers import FlattenObservation, TimeLimit

import tetris_gymnasium.envs  # registers tetris_gymnasium/Tetris

ENV_ID = "tetris_gymnasium/Tetris"


class SurvivalReward(gym.Wrapper):
    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        reward = 0.0 if terminated else 1.0
        return obs, reward, terminated, truncated, info


class DictToBoardObservation(gym.ObservationWrapper):
    def __init__(self, env: gym.Env):
        super().__init__(env)
        board = env.observation_space.sample()["board"]
        self.observation_space = spaces.Box(0, 255, shape=board.shape, dtype=np.uint8)

    def observation(self, observation):
        board = observation["board"].astype(np.uint8).copy()
        mask = observation["active_tetromino_mask"].astype(np.uint8)
        board[mask > 0] = np.maximum(board[mask > 0], 2)
        return board


def make_env(seed: int = 0, max_episode_steps: int = 2000, render_mode: str | None = None) -> gym.Env:
    env = gym.make(ENV_ID, render_mode=render_mode)
    env = DictToBoardObservation(env)
    env = FlattenObservation(env)
    env = SurvivalReward(env)
    env = TimeLimit(env, max_episode_steps=max_episode_steps)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    return env


def make_env_thunk(seed: int, **kwargs):
    def _thunk():
        return make_env(seed=seed, **kwargs)
    return _thunk
