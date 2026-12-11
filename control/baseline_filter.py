"""Simple baseline safety filter (no prediction model), for comparison with the MPC filter.

Two rules, checked every control step:
  1. Time-to-collision braking: if an object ahead in the car's path will be reached in less
     than `ttc_s` seconds at the current closing speed, brake.
  2. Edge clamp: if the car is within `edge_m` metres of a road edge, it may not steer further
     toward that edge (steering toward it is set to a gentle correction away from it).
"""
import numpy as np

EGO_HALF_WIDTH = 0.93


class BaselineFilter:
    name = "baseline_filter"

    def __init__(self, ttc_s=2.0, edge_m=0.8, brake=-0.5, corridor_m=1.6, radius=50.0):
        self.ttc_s, self.edge_m, self.brake = ttc_s, edge_m, brake
        self.corridor_m, self.radius = corridor_m, radius
        self.no_safe_count = 0

    def _min_ttc(self, env, agent):
        ego = np.array(agent.position[:2], dtype=float)
        h = agent.heading_theta
        fwd, left = np.array([np.cos(h), np.sin(h)]), np.array([-np.sin(h), np.cos(h)])
        v_ego = agent.speed_km_h / 3.6
        best = np.inf
        for obj in env.engine.get_objects().values():
            if obj is agent or not hasattr(obj, "position"):
                continue
            rel = np.array(obj.position[:2], dtype=float) - ego
            ahead, side = float(rel @ fwd), float(rel @ left)
            if ahead <= 0 or ahead > self.radius or abs(side) > self.corridor_m + EGO_HALF_WIDTH:
                continue
            v_obj = float(np.asarray(getattr(obj, "velocity", (0.0, 0.0))[:2]) @ fwd)
            closing = v_ego - v_obj
            gap = ahead - float(getattr(obj, "LENGTH", 1.0)) / 2 - float(agent.LENGTH) / 2
            if closing > 0.1:
                best = min(best, max(gap, 0.0) / closing)
        return best

    def __call__(self, env, ppo_action):
        agent = env.agent
        a = np.clip(np.asarray(ppo_action, dtype=float).reshape(2), -1, 1).copy()
        changed = False
        if self._min_ttc(env, agent) < self.ttc_s:
            a[1] = min(a[1], self.brake)
            changed = True
        # steering > 0 turns left, so near the LEFT edge block positive steering, near the RIGHT edge block negative
        if agent.dist_to_left_side - EGO_HALF_WIDTH < self.edge_m and a[0] > 0:
            a[0] = -0.1
            changed = True
        if agent.dist_to_right_side - EGO_HALF_WIDTH < self.edge_m and a[0] < 0:
            a[0] = 0.1
            changed = True
        return a, changed
