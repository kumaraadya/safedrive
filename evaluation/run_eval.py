"""Evaluate controllers on fixed seeds and save one CSV row per episode.

Final comparison (3 PPO seeds x 3 filter sampling seeds), run from the safedrive folder:
  python -m evaluation.run_eval --policy ppo --models results/ppo_seed0.zip results/ppo_seed1_best.zip results/ppo_seed2_best.zip --filters none baseline mpc --filter-seeds 0 1 2 --settings A B C --n 50 --jobs 12 --tag final

Phase 2 main comparison (one PPO policy; these flags reproduce the Phase 2 numbers exactly):
  python -m evaluation.run_eval --policy ppo --filters none baseline mpc --settings A B C --n 50 --jobs 9 --tag main --reuse-env --fallback latest --rear all

Other examples:
  python -m evaluation.run_eval --policy ppo --filters mpc --hold 2.0 --settings A B C --n 50 --jobs 3 --tag hold2
  python -m evaluation.run_eval --policy noisy --filters none mpc --settings A --n 10 --tag noisy
Then summarize:  python -m evaluation.summarize

By default every episode gets a freshly built simulator, so an episode's result does not depend on
which episodes ran before it (MetaDrive keeps some state between episodes). Episodes are split into
chunks that run in parallel processes (MetaDrive allows one simulator per process).
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from envs.settings import EVAL_SEEDS, build_env


class NoisyDriver:
    """A deliberately unsafe test driver: steady throttle, random-walk steering."""

    def __init__(self, seed=0):
        self.rng, self.steer = np.random.default_rng(seed), 0.0

    def predict(self, obs, deterministic=True):
        self.steer = float(np.clip(0.95 * self.steer + self.rng.normal(0, 0.15), -1, 1))
        return np.array([self.steer, 0.6], dtype=np.float32), None


def make_filter(name, hold_s=0.5, **mpc_options):
    if name == "none":
        return None
    if name == "baseline":
        from control.baseline_filter import BaselineFilter
        return BaselineFilter()
    if name == "mpc":
        from control.mpc_filter import MPCFilter
        return MPCFilter(hold_s=hold_s, **mpc_options)
    if name == "road_edge":  # Phase 1 skeleton, kept for reference
        from control.safety_filter import RoadEdgeFilter
        return RoadEdgeFilter()
    raise ValueError(name)


def make_policy(policy, model_path):
    if policy == "ppo":
        from stable_baselines3 import PPO
        return PPO.load(model_path, device="cpu")
    if policy == "noisy":
        return NoisyDriver()
    return None


def safety_metrics(env, radius=60.0):
    """Smallest gap (m) between our car and any vehicle or obstacle, and the time-to-collision (s)
    with the nearest object ahead in our lane, at this moment. Bodies are approximated by circles,
    as in the filter. Returns (gap, ttc); inf when nothing is near or nothing is closing in."""
    e = env.unwrapped
    ag = e.agent
    p = np.array(ag.position[:2], dtype=float)
    h = ag.heading_theta
    f = np.array([np.cos(h), np.sin(h)])
    left = np.array([-f[1], f[0]])
    L, W = float(getattr(ag, "LENGTH", 4.5)), float(getattr(ag, "WIDTH", 1.85))
    ego = [p + o * f for o in (-L / 3, 0.0, L / 3)]
    v_ego = ag.speed_km_h / 3.6
    gap, ttc = np.inf, np.inf
    for obj in e.engine.get_objects().values():
        if obj is ag or not hasattr(obj, "position"):
            continue
        q = np.array(obj.position[:2], dtype=float)
        if np.linalg.norm(q - p) > radius:
            continue
        name = type(obj).__name__
        th = getattr(obj, "heading_theta", 0.0)
        if "Vehicle" in name:
            oL, r = float(obj.LENGTH), float(obj.WIDTH) / 2
            d = np.array([np.cos(th), np.sin(th)])
            circles = [q + o * d for o in (-oL / 3, 0.0, oL / 3)]
            half_len = oL / 2
        elif "Barrier" in name:
            across = np.array([-np.sin(th), np.cos(th)])
            circles, r, half_len = [q + o * across for o in (-0.67, 0.0, 0.67)], 0.35, 0.15
        else:
            size = max(getattr(obj, "top_down_length", 0.8), getattr(obj, "top_down_width", 0.8))
            circles, r, half_len = [q], size / 2, size / 2
        gap = min(gap, min(np.linalg.norm(a - b) for a in ego for b in circles) - W / 2 - r)
        rel = q - p
        ahead, lateral = float(rel @ f), float(rel @ left)
        if ahead > 0 and abs(lateral) < 2.0:                     # in our lane, in front of us
            v_obj = float(np.array(getattr(obj, "velocity", (0.0, 0.0))[:2], dtype=float) @ f)
            closing = v_ego - v_obj
            if closing > 0.1:
                ttc = min(ttc, max(ahead - L / 2 - half_len, 0.0) / closing)
    return gap, ttc


def run_episodes(policy, model_path, setting, filter_name, seeds, hold_s=0.5, filter_seed=0,
                 fresh_env=True, mpc_options=None):
    """Runs in its own process. Returns one dict per episode."""
    mpc_options = mpc_options or {}
    env = build_env(setting)
    model = make_policy(policy, model_path)
    safety_filter = make_filter(filter_name, hold_s, **mpc_options)
    label = policy if filter_name == "none" else f"{policy}+{filter_name}"
    model_name = Path(model_path).stem if policy == "ppo" else policy
    rows = []
    for i, seed in enumerate(seeds):
        if fresh_env and i > 0:                      # independent of the episodes before it
            env.close()
            env = build_env(setting)
        obs, info = env.reset(seed=seed)
        if hasattr(safety_filter, "reset"):
            safety_filter.reset(seed + 100_000 * filter_seed)   # filter_seed 0 = the Phase 2 sampling
        speeds, steers, filter_ms, interventions, done = [], [], [], 0, False
        min_gap, min_ttc = np.inf, np.inf
        no_safe0 = getattr(safety_filter, "no_safe_count", 0)
        while not done:
            action = model.predict(obs, deterministic=True)[0] if model is not None else env.action_space.sample()
            if safety_filter is not None:
                t0 = time.perf_counter()
                action, changed = safety_filter(env.unwrapped, action)
                filter_ms.append((time.perf_counter() - t0) * 1000)
                interventions += int(changed)
            obs, reward, terminated, truncated, info = env.step(action)
            speeds.append(env.unwrapped.agent.speed_km_h / 3.6)
            steers.append(float(np.asarray(action).reshape(2)[0]))
            try:                                  # a metric must never stop an evaluation
                g, t = safety_metrics(env)
                min_gap, min_ttc = min(min_gap, g), min(min_ttc, t)
            except Exception:
                pass
            done = terminated or truncated
        crashed = bool(info.get("crash_vehicle") or info.get("crash_object") or info.get("crash_building"))
        off_road = bool(info.get("out_of_road"))
        n = len(speeds)
        rows.append(dict(
            setting=setting, seed=seed, controller=label, filter=filter_name, model=model_name,
            filter_seed=filter_seed if filter_name == "mpc" else 0,
            hold_s=hold_s if filter_name == "mpc" else np.nan,
            recovery_s=mpc_options.get("recovery_s", 1.5) if filter_name == "mpc" else np.nan,
            n_samples=mpc_options.get("n_samples", 24) if filter_name == "mpc" else np.nan,
            traffic_model=mpc_options.get("traffic_model", "cv") if filter_name == "mpc" else "",
            fallback=mpc_options.get("fallback", "severity") if filter_name == "mpc" else "",
            rear=mpc_options.get("rear", "same_lane") if filter_name == "mpc" else "",
            success=bool(info.get("arrive_dest")) and not crashed and not off_road,
            crashed=crashed, off_road=off_road,
            timeout=not (bool(info.get("arrive_dest")) or crashed or off_road),
            route_completion=float(info.get("route_completion", np.nan)),
            avg_speed_m_s=float(np.mean(speeds)), episode_length=n,
            steer_change=float(np.mean(np.abs(np.diff(steers)))) if n > 1 else 0.0,
            intervention_rate=interventions / n if safety_filter is not None else np.nan,
            no_safe_rate=(getattr(safety_filter, "no_safe_count", 0) - no_safe0) / n if safety_filter is not None else np.nan,
            filter_ms_mean=float(np.mean(filter_ms)) if filter_ms else np.nan,
            filter_ms_p95=float(np.percentile(filter_ms, 95)) if filter_ms else np.nan,
            min_clearance_m=float(min_gap) if np.isfinite(min_gap) else np.nan,
            min_ttc_s=float(min_ttc) if np.isfinite(min_ttc) else np.nan,   # NaN: never closing in on anything
        ))
        r = rows[-1]
        print(f"{model_name:>14} {label:>14} f{filter_seed} | {setting} | seed {seed:4d}: success={r['success']!s:5} crash={r['crashed']!s:5} "
              f"off_road={r['off_road']!s:5} completion={r['route_completion']:.2f}", flush=True)
    env.close()
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="ppo", choices=["random", "noisy", "ppo"])
    p.add_argument("--model", default="results/ppo_seed0.zip")
    p.add_argument("--models", nargs="+", default=None, help="several PPO models (e.g. one per training seed)")
    p.add_argument("--settings", nargs="+", default=["A", "B", "C"])
    p.add_argument("--filters", nargs="+", default=["none"], choices=["none", "baseline", "mpc", "road_edge"])
    p.add_argument("--filter-seeds", nargs="+", type=int, default=[0],
                   help="MPC filter: sampling seeds to average over (0 = the Phase 2 sampling)")
    p.add_argument("--n", type=int, default=20, help="episodes per setting (up to 100 with the fixed seed lists)")
    p.add_argument("--hold", type=float, default=0.5, help="MPC filter: seconds each candidate is held before recovery")
    p.add_argument("--recovery", type=float, default=1.5, help="MPC filter: seconds of the recovery rollout")
    p.add_argument("--samples", type=int, default=24, help="MPC filter: random candidates per step (plus 12 fixed)")
    p.add_argument("--traffic", default="cv", choices=["cv", "lane"],
                   help="MPC filter: predict other vehicles in a straight line (cv) or along their lane (lane)")
    p.add_argument("--fallback", default="severity", choices=["severity", "latest"],
                   help="MPC filter, when no candidate is safe: 'severity' (final) or 'latest' (Phase 2)")
    p.add_argument("--rear", default="same_lane", choices=["same_lane", "all"],
                   help="MPC filter: ignore vehicles behind only in our lane (final) or all of them (Phase 2)")
    p.add_argument("--reuse-env", action="store_true",
                   help="one simulator per process for all its episodes, in order (the Phase 2 behavior)")
    p.add_argument("--chunk", type=int, default=10, help="episodes per parallel task (fresh-env mode)")
    p.add_argument("--jobs", type=int, default=1, help="parallel processes")
    p.add_argument("--tag", default=None, help="name for the output CSV (results/eval_<tag>.csv)")
    args = p.parse_args()

    models = args.models or [args.model]
    mpc_options = dict(recovery_s=args.recovery, n_samples=args.samples, traffic_model=args.traffic,
                       fallback=args.fallback, rear=args.rear)
    jobs = []
    for m in models:
        for s in args.settings:
            seeds = EVAL_SEEDS[s][: args.n]
            # Phase 2 mode keeps every (setting, filter) in one process, in order, so results match exactly.
            chunks = [seeds] if args.reuse_env else [seeds[i:i + args.chunk] for i in range(0, len(seeds), args.chunk)]
            for f in args.filters:
                for fs in (args.filter_seeds if f == "mpc" else [0]):
                    for c in chunks:
                        jobs.append((args.policy, m, s, f, c, args.hold, fs, not args.reuse_env, mpc_options))
    print(f"{len(jobs)} tasks, {sum(len(j[4]) for j in jobs)} episodes, {args.jobs} processes")
    t0 = time.time()
    rows = []
    if args.jobs > 1:
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn")) as ex:
            for result in ex.map(run_episodes, *zip(*jobs)):
                rows += result
    else:
        for j in jobs:
            rows += run_episodes(*j)

    tag = args.tag or f"{args.policy}_{'_'.join(args.filters)}"
    out = Path("results") / f"eval_{tag}.csv"
    out.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved {out} ({len(rows)} episodes, {(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
