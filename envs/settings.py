"""Road settings A, B, C from the SafeDrive proposal, and an environment factory.

Maps use only straight (S) and curved (C) blocks, so there are no intersections
or roundabouts. Each seed changes the curve shapes, so one block string still
gives many different roads. Setting C uses a different block string AND a seed
range that is never used in training.
"""
from functools import partial

import gymnasium as gym
import numpy as np
from metadrive.envs import MetaDriveEnv

SPEED_CAP_M_S = 15.0  # provisional cap from the proposal (10-15 m/s), finalized after calibration

SETTINGS = {
    "A": dict(map="SCS", traffic_density=0.05, accident_prob=0.0, start_seed=0, num_scenarios=200),
    "B": dict(map="SCCSC", traffic_density=0.15, accident_prob=0.5, start_seed=0, num_scenarios=200),
    "C": dict(map="CSCSCC", traffic_density=0.10, accident_prob=0.5, start_seed=1000, num_scenarios=100),
}

# Fixed evaluation seeds, so every controller runs on exactly the same episodes.
# The first 50 per setting were used up to Dec 1; 50-99 (A, B) and 1050-1099 (C) were added for the
# final 100-road evaluation and had never been run before. Checkpoint selection uses 100-119 (A, B).
EVAL_SEEDS = {
    "A": list(range(0, 100)),
    "B": list(range(0, 100)),
    "C": list(range(1000, 1100)),
}


class CompatWrapper(gym.Wrapper):
    """MetaDrive's reset() takes no `options` argument; newer Gymnasium wrappers pass it."""

    def reset(self, seed=None, options=None):
        return self.env.reset(seed=seed)


class SpeedCapWrapper(gym.Wrapper):
    """If the car is faster than the cap, throttle is limited to 0 (coast or brake)."""

    def __init__(self, env, cap_m_s=SPEED_CAP_M_S):
        super().__init__(env)
        self.cap_m_s = cap_m_s

    def step(self, action):
        action = np.array(action, dtype=np.float32).copy()
        speed_m_s = self.env.unwrapped.agent.speed_km_h / 3.6
        if speed_m_s > self.cap_m_s and action[1] > 0:
            action[1] = 0.0
        return self.env.step(action)


def build_env(setting="A", speed_cap=True, extra_config=None):
    """Create one MetaDrive environment for a setting. Only one per process."""
    config = dict(SETTINGS[setting])
    config.update(
        random_agent_model=False,  # fixed ego vehicle type, so calibration stays valid
        log_level=50,              # quiet logs
    )
    if extra_config:
        config.update(extra_config)
    env = CompatWrapper(MetaDriveEnv(config))
    if speed_cap:
        env = SpeedCapWrapper(env)
    return env


def _make(setting, speed_cap):
    from stable_baselines3.common.monitor import Monitor
    return Monitor(build_env(setting, speed_cap))


def make_env(setting="A", speed_cap=True):
    """Returns a picklable function that builds the env (needed for SubprocVecEnv on Windows)."""
    return partial(_make, setting, speed_cap)
