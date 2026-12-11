"""Log driving data for calibrating the bicycle model.

Phase 2 version: covers the speeds and steering the trained policy actually uses (up to the
15 m/s cap with strong steering), not just slow random driving. Each episode accelerates to a
random target speed and follows its lane with a simple lane-keeping controller, adding
random steering pulses (up to 0.8 for 0.2-0.8 s) and random throttle/brake changes. The
lane-keeping keeps the car on the road, so the data covers the conditions the filter predicts.
Leaving the road does not end the episode.

Run from the safedrive folder:  python -m control.collect_rollouts --episodes 60
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from control.lanes import LaneSet, wrap
from envs.settings import build_env


def lane_keep(agent):
    nav = agent.navigation
    lanes = LaneSet([nav.current_ref_lanes, nav.next_ref_lanes])
    lat, h, k = lanes.nearest(np.array(agent.position[:2], dtype=float)[None])
    v = agent.speed_km_h / 3.6
    ff = k[0] * (1 + 0.01 * v ** 2) / 0.29        # curve feed-forward (approximate gains)
    return float(np.clip(ff + 0.15 * lat[0] - 1.0 * wrap(agent.heading_theta - h[0]), -1, 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=60)
    p.add_argument("--setting", default="A")
    p.add_argument("--steps", type=int, default=400)
    args = p.parse_args()

    env = build_env(args.setting, speed_cap=False,
                    extra_config=dict(traffic_density=0.0, out_of_road_done=False,
                                      on_continuous_line_done=False, horizon=args.steps))
    rng = np.random.default_rng(0)
    rows = []
    for ep in range(args.episodes):
        obs, info = env.reset(seed=ep)
        target = rng.uniform(5, 16)
        steer, throttle, pulse_left, done, t, pulse = 0.0, 1.0, 0, False, 0, 0.0
        while not done and t < args.steps:
            a = env.unwrapped.agent
            v = a.speed_km_h / 3.6
            if pulse_left > 0:
                pulse_left -= 1
            else:
                pulse = 0.0
                steer = lane_keep(a)
                if rng.random() < 0.08:                   # start a steering pulse
                    pulse, pulse_left = float(rng.uniform(-0.8, 0.8)), int(rng.integers(2, 8))
                    steer = float(np.clip(steer + pulse, -1, 1))
            if t % 15 == 0:
                if v < target - 1:
                    throttle = float(rng.choice([0.5, 1.0]))
                elif rng.random() < 0.3:
                    throttle = float(rng.choice([-1.0, -0.6, -0.3, -0.1]))
                else:
                    throttle = float(rng.choice([0.0, 0.2, 0.4]))
            rows.append(dict(episode=ep, t=t, x=a.position[0], y=a.position[1],
                             heading=a.heading_theta, speed=v, steer=steer, throttle=throttle,
                             on_road=bool(min(a.dist_to_left_side, a.dist_to_right_side) > 0.93)))
            obs, reward, terminated, truncated, info = env.step([steer, throttle])
            done = terminated or truncated
            t += 1
    env.close()
    out = Path("results/rollouts.csv")
    out.parent.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} steps from {args.episodes} episodes to {out} "
          f"(speed up to {df.speed.max():.1f} m/s)")


if __name__ == "__main__":
    main()
