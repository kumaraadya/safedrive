"""Phase 1 skeleton of the sampling-based MPC safety filter: road edges only.

Steps each control step (as in the proposal):
  1. Sample candidates: PPO's action, nearby actions, and recovery actions.
  2. Predict each over the horizon with the calibrated bicycle model (candidate held over the horizon).
  3. Reject candidates whose predicted path leaves the road (with a safety margin).
  4. Execute the safe candidate closest to PPO's action; if none is safe, use the recovery action.

Not yet included (Phase 2): moving traffic, static obstacles, the recoverability rollout,
and the road ahead beyond the current lane (paths are checked against the current lane only).

Lane frame (checked in MetaDrive 0.4.3): lane.local_coordinates(p) -> (longitudinal, lateral);
lateral decreases toward the left edge. Positive steering turns left.
"""
import numpy as np

from control.bicycle import DT, load_params, rollout

W_STEER, W_THROTTLE = 1.0, 0.5   # weights for "closest to PPO's action"


class RoadEdgeFilter:
    def __init__(self, horizon_s=2.0, n_samples=40, margin_m=1.5, check_every=5, seed=0):
        self.params = load_params()
        self.H = int(round(horizon_s / DT))
        self.n_samples = n_samples
        self.margin = margin_m        # ~half the car width (0.93 m) + model error; tune from bicycle_error.json
        self.check_every = check_every
        self.rng = np.random.default_rng(seed)

    def _candidates(self, ppo_action, steer_to_center):
        noise = self.rng.normal(0, [0.3, 0.4], size=(self.n_samples, 2))
        near = np.clip(ppo_action + noise, -1, 1)
        recovery = np.array([[steer_to_center, -0.3], [steer_to_center, 0.0], [0.0, -0.5]])
        return np.vstack([ppo_action[None], near, np.clip(recovery, -1, 1)])

    def __call__(self, env, ppo_action):
        """Returns (action_to_execute, changed). `env` is the unwrapped MetaDriveEnv."""
        agent = env.agent
        lane = agent.lane
        ppo_action = np.clip(np.asarray(ppo_action, dtype=float), -1, 1)
        lat0 = lane.local_coordinates(agent.position)[1]
        left_edge = lat0 - agent.dist_to_left_side + self.margin
        right_edge = lat0 + agent.dist_to_right_side - self.margin
        steer_to_center = float(np.clip(0.3 * lat0, -0.5, 0.5))  # lateral > 0 means right of center: steer left

        cands = self._candidates(ppo_action, steer_to_center)
        state = np.array([agent.position[0], agent.position[1], agent.heading_theta, agent.speed_km_h / 3.6])
        held = np.repeat(cands[:, None, :], self.H, axis=1)          # hold each candidate over the horizon
        paths = rollout(state, held, self.params)                     # (N, H, 4)

        safe = np.ones(len(cands), dtype=bool)
        for k in range(self.check_every - 1, self.H, self.check_every):
            for i in np.flatnonzero(safe):
                lat = lane.local_coordinates(paths[i, k, :2])[1]
                if not (left_edge <= lat <= right_edge):
                    safe[i] = False
        if safe[0]:
            return ppo_action, False
        if not safe.any():
            return cands[-3], True                                     # best-effort recovery action
        d = W_STEER * (cands[:, 0] - ppo_action[0]) ** 2 + W_THROTTLE * (cands[:, 1] - ppo_action[1]) ** 2
        d[~safe] = np.inf
        return cands[int(np.argmin(d))], True
