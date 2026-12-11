"""Sampling-based model predictive (MPC) safety filter: the SafeDrive method.

Every control step:
  1. Sample candidate actions: PPO's action, actions near it, and a few recovery-style actions.
  2. Predict each one with the calibrated bicycle model (understeer, lateral-acceleration limit
     and steering lag; see control/bicycle.py): the candidate is held for
     `hold_s` seconds, then a recovery controller (lane-centering steering + braking) runs for
     `recovery_s` seconds. The recovery part is the recoverability check: a candidate is only
     approved if the car can still slow down safely afterwards.
  3. Predict other road users: vehicles at constant velocity and heading, cones/barriers static.
     Their safety margin grows with prediction time (`margin_growth` m per second), because other
     drivers may brake or change lanes, which constant velocity cannot foresee.
  4. Reject candidates whose predicted path leaves the road (front, middle and rear of the car,
     with a margin) or comes too close to any predicted object.
  5. Execute the safe candidate closest to PPO's action (weighted steering/throttle distance,
     plus a small penalty for extra braking). If PPO's own action is safe, it passes unchanged.
     If no candidate is safe (logged as a "no safe action" step), rank the candidates by
     (a) how late predicted actual contact or leaving the road happens, (b) the fewest margin
     violations, (c) the largest gap kept to objects, (d) closeness to PPO's action.
     Braking blindly instead caused rear-end collisions with following traffic in early tests.

Vehicles directly behind the ego car in its own lane are not used as constraints: MetaDrive's
traffic follows the IDM car-following model and brakes for the car in front, so predicting them at
constant velocity made almost every action look unsafe. Vehicles behind in a neighbouring lane do
not brake for us, so they stay.

Changes after Phase 2 (fallback="severity", rear="same_lane"; fallback="latest", rear="all" gives the
Phase 2 filter exactly):
  - Phase 2's no-safe rule ("latest first margin violation") tied whenever an obstacle was already
    inside the margin, and then picked the action closest to PPO's, often full throttle into a stopped
    car or barrier. The ranking in step 5 fixes this, and a hard-brake candidate was added.
  - Barriers are modelled as a 2.0 m x 0.3 m bar (three small circles), not one 2 m disc, which
    predicted contact about 1 m too early.
  - Vehicles behind in neighbouring lanes are now constraints (side collisions during lane changes).
"""
import numpy as np

from control.bicycle import DT, load_params, step
from control.lanes import LaneSet, wrap
from envs.settings import SPEED_CAP_M_S

W_STEER, W_THROTTLE, W_BRAKE = 1.0, 0.5, 0.2
RECOVERY_THROTTLE = -0.3          # about -4.3 m/s^2 with the calibrated model (within the 4-5 m/s^2 plan)
EGO_HALF_WIDTH = 0.93             # MetaDrive default vehicle: 4.5 m x 1.85 m


def recovery_steer(lat, heading_err, curvature, v, params):
    """Lane-centering steering: feed-forward for the lane's curve + feedback on lateral and heading error."""
    ff = curvature * (1 + params.get("k_us", 0.0) * v ** 2) / params["k_steer"]
    fb = 0.12 * lat - 0.9 * heading_err                 # lat > 0 (right of center) -> steer left (+)
    return np.clip(ff + fb, -0.6, 0.6)


class MPCFilter:
    name = "mpc_filter"

    def __init__(self, hold_s=0.5, recovery_s=1.5, n_samples=24, check_every=2,
                 edge_margin=0.4, object_margin=0.6, margin_growth=0.8, seed=0, check_rear=False,
                 traffic_model="cv", fallback="severity", rear="same_lane"):
        self.params = load_params()
        self.alpha = self.params.get("steer_alpha", 1.0)
        self.d = 0.0                               # steering currently in effect (first-order lag state)
        self.hold = max(1, int(round(hold_s / DT)))
        self.recover = int(round(recovery_s / DT))
        self.n_samples = n_samples
        self.check_every = check_every
        self.edge_margin = edge_margin            # metres kept from the outer road edge (beyond the car's half width)
        self.object_margin = object_margin
        self.margin_growth = margin_growth
        self.check_rear = check_rear
        self.traffic_model = traffic_model        # "cv": straight line at constant velocity; "lane": along own lane
        self.fallback = fallback                  # "severity" (final) or "latest" (Phase 2) when nothing is safe
        self.rear = rear                          # "same_lane" (final): ignore only followers in our lane; "all" (Phase 2)
        self.rng = np.random.default_rng(seed)
        self.no_safe_count = 0
        self.reject_road = 0                      # diagnostics: why PPO's own action was rejected
        self.reject_object = 0

    def reset(self, seed=None):
        """Call at the start of every episode. Seeding the candidate sampling with the episode's
        seed makes every (setting, seed) episode exactly reproducible, in evaluation and in videos."""
        self.d = 0.0
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    # ---------- inputs from the simulator ----------
    def _lanes(self, agent):
        nav = agent.navigation
        return LaneSet([nav.current_ref_lanes, nav.next_ref_lanes])

    def _objects(self, env, agent, times, radius=60.0):
        """Predicted circles for every nearby object at the given times.

        Returns positions (K, M, 2), a moving flag (M,) and radii (M,). Vehicles are three circles
        along the body. With traffic_model="cv" a vehicle moves in a straight line at its current
        velocity; with "lane" it moves at its current speed along its own lane (and into the next
        lane of its route), which follows the curve on curved roads.
        """
        ego = np.array(agent.position[:2], dtype=float)
        h = agent.heading_theta
        fwd = np.array([np.cos(h), np.sin(h)])
        left = np.array([-fwd[1], fwd[0]])
        tracks, moving, radii = [], [], []
        for obj in env.engine.get_objects().values():
            if obj is agent or not hasattr(obj, "position"):
                continue
            pos = np.array(obj.position[:2], dtype=float)
            if np.linalg.norm(pos - ego) > radius:
                continue
            if not self.check_rear and np.dot(pos - ego, fwd) < -2.0:
                # Followers in our lane brake for us (IDM), so they are not constraints. Vehicles behind
                # in a neighbouring lane do not brake for us, so they stay (Phase 2 ignored them too).
                if self.rear == "all" or abs(np.dot(pos - ego, left)) < 2.0:
                    continue
            vel = np.array(getattr(obj, "velocity", (0.0, 0.0))[:2], dtype=float)
            speed = float(np.linalg.norm(vel))
            name = type(obj).__name__
            if "Vehicle" in name:
                L, W = float(obj.LENGTH), float(obj.WIDTH)
                cen, head = None, None
                if self.traffic_model == "lane" and speed > 0.5:
                    cen, head = self._along_lane(obj, pos, speed, times)
                if cen is None:                                  # straight line, constant velocity
                    cen = pos[None] + vel[None] * times[:, None]
                    head = np.full(len(times), obj.heading_theta)
                d = np.stack([np.cos(head), np.sin(head)], axis=1)           # (K, 2)
                for off in (-L / 3, 0.0, L / 3):                             # three circles along the vehicle
                    tracks.append(cen + off * d); moving.append(speed > 0.5); radii.append(W / 2)
            elif "Barrier" in name and self.fallback != "latest":
                # A barrier is a 2.0 m x 0.3 m bar lying across its heading: three small circles along
                # the bar (Phase 2 used one 2 m disc, which predicted contact about 1 m too early).
                th = obj.heading_theta
                across = np.array([-np.sin(th), np.cos(th)])
                for off in (-0.67, 0.0, 0.67):
                    tracks.append(np.repeat((pos + off * across)[None], len(times), axis=0))
                    moving.append(False); radii.append(0.35)
            else:                                                            # cones, warning signs (and Phase 2 barriers)
                size = max(getattr(obj, "top_down_length", 0.8), getattr(obj, "top_down_width", 0.8))
                tracks.append(np.repeat(pos[None], len(times), axis=0)); moving.append(False); radii.append(size / 2)
        if not tracks:
            return np.zeros((len(times), 0, 2)), np.zeros(0, dtype=bool), np.zeros(0)
        return np.stack(tracks, axis=1), np.array(moving), np.array(radii)

    @staticmethod
    def _along_lane(obj, pos, speed, times):
        """Centers (K, 2) and headings (K,) moving at `speed` along the vehicle's lane, or (None, None)."""
        try:
            lane = obj.lane
            s0, lat = lane.local_coordinates(pos)
            nxt = getattr(obj.navigation, "next_ref_lanes", None) or []
        except Exception:
            return None, None
        cen, head = [], []
        for t in times:
            s, ln = s0 + speed * t, lane
            if s > ln.length and nxt:                    # continue into the same lane index of the next road
                s -= ln.length
                ln = nxt[min(lane.index[2], len(nxt) - 1)]
            cen.append(ln.position(s, lat))
            head.append(ln.heading_theta_at(s))
        return np.array(cen, dtype=float)[:, :2], np.array(head, dtype=float)

    # ---------- prediction ----------
    def _candidates(self, ppo_action, keep_lane_steer):
        near = np.clip(ppo_action + self.rng.normal(0, [0.25, 0.35], size=(self.n_samples, 2)), -1, 1)
        grid = np.array([[s, t] for s in (-0.3, -0.1, 0.1, 0.3) for t in (0.0, RECOVERY_THROTTLE)])
        keep = np.array([[keep_lane_steer, 0.0], [keep_lane_steer, RECOVERY_THROTTLE], [keep_lane_steer, 0.3]]
                        + ([[keep_lane_steer, -1.0]] if self.fallback != "latest" else []))   # hard brake (final)
        return np.vstack([ppo_action[None], near, grid, np.clip(keep, -1, 1)])

    def _rollout(self, state, cands, lanes):
        """Returns predicted states (N, T, 5): hold the candidate, then recover."""
        N = len(cands)
        s = np.repeat(state[None], N, axis=0)
        out = []
        for k in range(self.hold + self.recover):
            if k < self.hold:
                act = cands.copy()
            else:
                lat, lane_h, curv = lanes.nearest(s[:, :2])
                steer = recovery_steer(lat, wrap(s[:, 2] - lane_h), curv, s[:, 3], self.params)
                act = np.stack([steer, np.full(N, RECOVERY_THROTTLE)], axis=1)
            act[:, 1] = np.where(s[:, 3] > SPEED_CAP_M_S, np.minimum(act[:, 1], 0.0), act[:, 1])  # speed cap, as in the env
            s = step(s, act, self.params)
            out.append(s)
        return np.stack(out, axis=1)

    def _violations(self, paths, lanes, objs, ego_len):
        """Returns (road_bad, obj_bad, hard, clearance).

        road_bad / obj_bad / hard are (N, K) booleans at the checked time steps. road_bad and obj_bad
        use the safety margins; `hard` marks predicted actual contact or leaving the road (no margins).
        clearance (N,) is the smallest predicted gap to any object in metres. `hard` and clearance
        rank the candidates when none is safe."""
        N, T, _ = paths.shape
        ks = np.arange(self.check_every - 1, T, self.check_every)
        xy = paths[:, ks, :2]                                                 # (N, K, 2)
        h = paths[:, ks, 2]
        fwd = np.stack([np.cos(h), np.sin(h)], axis=-1)                       # (N, K, 2)
        road_bad = np.zeros((N, len(ks)), dtype=bool)
        hard = np.zeros((N, len(ks)), dtype=bool)
        if len(lanes):
            for off in (-ego_len / 3, 0.0, ego_len / 3):                      # rear, middle, front of the car
                road_bad |= ~lanes.road_check(xy + off * fwd, EGO_HALF_WIDTH + self.edge_margin)
                hard |= ~lanes.road_check(xy + off * fwd, EGO_HALF_WIDTH)
        hit = np.zeros((N, len(ks)), dtype=bool)
        clearance = np.full(N, np.inf)
        obj_xy, moving, radii = objs                                          # (K, M, 2), (M,), (M,)
        if len(radii):
            t = (ks + 1) * DT                                                 # (K,)
            margin = self.object_margin + self.margin_growth * t[:, None] * moving[None]   # (K, M)
            for off in (-ego_len / 3, 0.0, ego_len / 3):
                ego_c = xy + off * fwd                                        # (N, K, 2)
                d = np.linalg.norm(ego_c[:, :, None, :] - obj_xy[None], axis=-1)   # (N, K, M)
                hit |= (d < EGO_HALF_WIDTH + radii[None, None] + margin[None]).any(axis=-1)
                gap = d - (EGO_HALF_WIDTH + radii[None, None])
                hard |= (gap < 0).any(axis=-1)
                clearance = np.minimum(clearance, gap.min(axis=(1, 2)))
        return road_bad, hit, hard, clearance

    # ---------- the filter ----------
    def __call__(self, env, ppo_action):
        """Returns (action_to_execute, changed). `env` is the unwrapped MetaDriveEnv."""
        action, changed = self._choose(env, ppo_action)
        self.d += self.alpha * (float(action[0]) - self.d)       # track the steering in effect
        return action, changed

    def _choose(self, env, ppo_action):
        agent = env.agent
        ppo_action = np.clip(np.asarray(ppo_action, dtype=float).reshape(2), -1, 1)
        state = np.array([agent.position[0], agent.position[1], agent.heading_theta,
                          agent.speed_km_h / 3.6, self.d])
        lanes = self._lanes(agent)
        lat, lane_h, curv = lanes.nearest(state[None, :2])
        keep_steer = float(recovery_steer(lat, wrap(state[2] - lane_h), curv, state[3], self.params)[0])

        cands = self._candidates(ppo_action, keep_steer)
        paths = self._rollout(state, cands, lanes)
        times = (np.arange(self.check_every - 1, paths.shape[1], self.check_every) + 1) * DT
        road_bad, obj_bad, hard, clearance = self._violations(paths, lanes, self._objects(env, agent, times), float(agent.LENGTH))
        bad = road_bad | obj_bad
        safe = ~bad.any(axis=1)

        if safe[0]:
            return ppo_action, False
        self.reject_road += int(road_bad[0].any())
        self.reject_object += int(obj_bad[0].any())
        cost = (W_STEER * (cands[:, 0] - ppo_action[0]) ** 2
                + W_THROTTLE * (cands[:, 1] - ppo_action[1]) ** 2
                + W_BRAKE * np.maximum(0.0, ppo_action[1] - cands[:, 1]))
        if not safe.any():
            self.no_safe_count += 1
            K = bad.shape[1]
            if self.fallback == "latest":                           # Phase 2 rule
                first_bad = np.argmax(bad, axis=1)                  # index of the first margin violation
                keep = first_bad == first_bad.max()
            else:
                # Once an obstacle is inside the margin, every candidate violates at the first check,
                # so "latest margin violation" ties and the action closest to PPO's wins, even if it
                # drives into the obstacle. Rank instead by: latest predicted actual contact, then
                # the fewest margin violations, then the largest gap kept to objects (to 0.1 m), then
                # closeness to PPO's action.
                first_hard = np.where(hard.any(axis=1), np.argmax(hard, axis=1), K)
                keep = first_hard == first_hard.max()
                n_bad = bad.sum(axis=1)
                keep &= n_bad == n_bad[keep].min()
                gap = np.round(np.minimum(clearance, 5.0), 1)          # gaps beyond 5 m count as equal
                keep &= gap == gap[keep].max()
            cost[~keep] = np.inf
            return cands[int(np.argmin(cost))], True
        cost[~safe] = np.inf
        return cands[int(np.argmin(cost))], True
