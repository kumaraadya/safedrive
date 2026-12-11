"""Side-by-side video: the same PPO policy on the same road, without and with a safety filter.

Example (run from the safedrive folder):
  python -m scripts.record_compare --setting B --seed 3 --filter mpc --out media/B_compare_seed3.mp4
  python -m scripts.record_compare --setting C --seed 1003 --model results/ppo_seed1_best.zip --traffic lane --out media/C_final.mp4
Use the same --model and filter options as the evaluation run you want to match. For the Phase 2
evaluation (run with --reuse-env), add --replay-eval.

Left: PPO alone. Right: PPO + filter; the frame border turns orange on steps where the filter
changed PPO's action. Each side stops (frozen on its last frame, with the outcome written on it)
when its episode ends. To find interesting seeds, look in your evaluation CSV for seeds where the
two conditions ended differently.
"""
import argparse
import io
from pathlib import Path

import imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from envs.settings import EVAL_SEEDS, build_env
from evaluation.run_eval import make_filter, make_policy

ORANGE = (230, 120, 30)


def font(size):
    try:
        return ImageFont.load_default(size=size)      # Pillow 10.1+
    except TypeError:
        return ImageFont.load_default()


def outcome(info):
    if info.get("crash_vehicle") or info.get("crash_object") or info.get("crash_building"):
        return "CRASH"
    if info.get("out_of_road"):
        return "OFF ROAD"
    if info.get("arrive_dest"):
        return "ARRIVED"
    return "TIME LIMIT"


def warm_up(env, model, flt, seeds):
    """Play the episodes the evaluation ran before this seed, in the same simulator.

    MetaDrive keeps some internal state from one episode to the next, so an episode only
    replays exactly if the simulator has gone through the same earlier episodes first.
    """
    for i, s in enumerate(seeds, 1):
        obs, info = env.reset(seed=s)
        if hasattr(flt, "reset"):
            flt.reset(s)
        done = False
        while not done:
            action = model.predict(obs, deterministic=True)[0]
            if flt is not None:
                action, _ = flt(env.unwrapped, action)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        print(f"  replayed earlier episode {i}/{len(seeds)}", end="\r", flush=True)
    if seeds:
        print()


def run(setting, seed, policy, model_path, filter_name, max_steps, hold_s, match_eval=False,
        filter_seed=0, mpc_options=None):
    env = build_env(setting)
    model = make_policy(policy, model_path)
    flt = make_filter(filter_name, hold_s, **(mpc_options or {}))
    if match_eval and seed in EVAL_SEEDS[setting]:
        earlier = EVAL_SEEDS[setting][: EVAL_SEEDS[setting].index(seed)]
        name = "PPO alone" if flt is None else f"PPO + {filter_name} filter"
        print(f"{name}: replaying {len(earlier)} earlier evaluation episodes so the video matches the evaluation...")
        warm_up(env, model, flt, earlier)
    obs, info = env.reset(seed=seed)
    if hasattr(flt, "reset"):
        flt.reset(seed + 100_000 * filter_seed)          # same sampling seed as run_eval
    label = "PPO alone" if flt is None else f"PPO + {filter_name} filter"
    frames, changed_flags = [], []
    for _ in range(max_steps):
        action = model.predict(obs, deterministic=True)[0]
        changed = False
        if flt is not None:
            action, changed = flt(env.unwrapped, action)
        obs, reward, terminated, truncated, info = env.step(action)
        frame = env.unwrapped.render(mode="topdown", screen_size=(560, 560), window=False,
                                     text={"Seed": seed, "Speed km/h": f"{env.unwrapped.agent.speed_km_h:.0f}"})
        buf = io.BytesIO()                       # PNG-compressed so it can be sent back from the worker process
        Image.fromarray(np.asarray(frame).astype(np.uint8)).save(buf, format="PNG")
        frames.append(buf.getvalue())
        changed_flags.append(changed)
        if terminated or truncated:
            break
    env.close()
    return frames, changed_flags, outcome(info), float(info.get("route_completion", 0.0)), label


def decorate(frame, title, changed, final_text=None):
    im = Image.open(io.BytesIO(frame)).convert("RGB")
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 44], fill=(20, 33, 61))
    d.text((14, 10), title, fill=(255, 255, 255), font=font(24))
    if changed:
        d.rectangle([0, 44, im.width - 1, im.height - 1], outline=ORANGE, width=10)
        d.text((18, im.height - 40), "FILTER CORRECTED ACTION", fill=ORANGE, font=font(22))
    if final_text:
        d.rectangle([0, im.height // 2 - 30, im.width, im.height // 2 + 30], fill=(20, 33, 61))
        d.text((im.width // 2, im.height // 2), final_text, fill=(255, 255, 255), font=font(28), anchor="mm")
    return np.asarray(im)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--setting", default="B", choices=["A", "B", "C"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--policy", default="ppo", choices=["ppo", "noisy"])
    p.add_argument("--model", default="results/ppo_seed0.zip")
    p.add_argument("--filter", default="mpc", choices=["mpc", "baseline"])
    p.add_argument("--hold", type=float, default=0.5)
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--out", default="media/compare.mp4")
    p.add_argument("--filter-seed", type=int, default=0, help="MPC filter sampling seed (as in run_eval)")
    p.add_argument("--recovery", type=float, default=1.5)
    p.add_argument("--samples", type=int, default=24)
    p.add_argument("--traffic", default="cv", choices=["cv", "lane"])
    p.add_argument("--fallback", default="severity", choices=["severity", "latest"])
    p.add_argument("--rear", default="same_lane", choices=["same_lane", "all"])
    p.add_argument("--replay-eval", action="store_true",
                   help="only for evaluations run with --reuse-env (Phase 2): replay the earlier evaluation "
                        "episodes first so the video matches. Not needed for the default fresh-simulator evaluation.")
    args = p.parse_args()
    mpc_options = dict(recovery_s=args.recovery, n_samples=args.samples, traffic_model=args.traffic,
                       fallback=args.fallback, rear=args.rear)

    # Each side runs in its own process, like one evaluation worker, so the two do not affect each other.
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    with ctx.Pool(2) as pool:
        common = (args.setting, args.seed, args.policy, args.model)
        left_job = pool.apply_async(run, common + ("none", args.max_steps, args.hold, args.replay_eval))
        right_job = pool.apply_async(run, common + (args.filter, args.max_steps, args.hold, args.replay_eval,
                                                    args.filter_seed, mpc_options))
        left, _, out_l, rc_l, lab_l = left_job.get()
        right, flags, out_r, rc_r, lab_r = right_job.get()
    n = max(len(left), len(right))
    frames = []
    for i in range(n):
        li = decorate(left[min(i, len(left) - 1)], f"Setting {args.setting}: {lab_l}", False,
                      f"{out_l}  (route {rc_l:.0%})" if i >= len(left) - 1 else None)
        ri = decorate(right[min(i, len(right) - 1)], f"Setting {args.setting}: {lab_r}",
                      flags[min(i, len(right) - 1)] and i < len(right) - 1,
                      f"{out_r}  (route {rc_r:.0%})" if i >= len(right) - 1 else None)
        gap = np.full((li.shape[0], 12, 3), 255, dtype=np.uint8)
        frames.append(np.concatenate([li, gap, ri], axis=1))
    frames += [frames[-1]] * 20                      # hold the final frame for 2 seconds
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out, frames, fps=10, macro_block_size=1)
    print(f"Saved {out}: left PPO alone -> {out_l} (route {rc_l:.0%}); "
          f"right PPO + {args.filter} filter -> {out_r} (route {rc_r:.0%}); "
          f"filter corrected {sum(flags)} of {len(flags)} steps")


if __name__ == "__main__":
    main()
