"""Record a top-down video of one episode (works without a screen).

Examples (run from the safedrive folder):
  python -m scripts.record_video --setting A --policy random --out media/A_random.mp4
  python -m scripts.record_video --setting B --policy ppo --model results/ppo_seed0.zip --out media/B_ppo.mp4
"""
import argparse
from pathlib import Path

import imageio
import numpy as np

from envs.settings import SETTINGS, build_env


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--setting", default="A", choices=["A", "B", "C"])
    p.add_argument("--policy", default="random", choices=["random", "ppo", "idm"])
    p.add_argument("--model", default="results/ppo_seed0.zip")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--out", default="media/video.mp4")
    args = p.parse_args()

    extra = None
    if args.policy == "idm":  # MetaDrive's built-in rule-based driver, good for a "simulator works" clip
        from metadrive.policy.idm_policy import IDMPolicy
        extra = dict(agent_policy=IDMPolicy)
    env = build_env(args.setting, extra_config=extra)
    model = None
    if args.policy == "ppo":
        from stable_baselines3 import PPO
        model = PPO.load(args.model)

    seed = args.seed if args.seed is not None else SETTINGS[args.setting]["start_seed"]
    obs, info = env.reset(seed=seed)
    frames = []
    for _ in range(args.steps):
        if model is not None:
            action, _ = model.predict(obs, deterministic=True)
        else:
            action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        frame = env.unwrapped.render(mode="topdown", screen_size=(600, 600), window=False,
                                     text={"Setting": args.setting, "Policy": args.policy,
                                           "Speed km/h": f"{env.unwrapped.agent.speed_km_h:.0f}"})
        frames.append(np.asarray(frame))
        if terminated or truncated:
            break
    env.close()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".gif":
        imageio.mimsave(out, frames, duration=0.1)
    else:
        imageio.mimsave(out, frames, fps=10)
    print(f"Saved {len(frames)} frames to {out}. "
          f"Route completion {info.get('route_completion', float('nan')):.2f}, "
          f"arrived={info.get('arrive_dest')}, crash={info.get('crash')}, off-road={info.get('out_of_road')}")


if __name__ == "__main__":
    main()
