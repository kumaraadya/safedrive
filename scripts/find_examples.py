"""Paired, episode-by-episode comparison: where the MPC filter fixed PPO's failure, where it broke a
success, and where it still failed. Also prints the counts per setting.

Run from the safedrive folder, after an evaluation:
  python -m scripts.find_examples --tag main
  python -m scripts.find_examples --tag final --model ppo_seed1_best --filter-seed 0
  python -m scripts.find_examples --tag final --counts-only      # counts for every model and filter seed
"""
import argparse

import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--tag", default="main")
p.add_argument("--model", default=None, help="PPO model name (file name without .zip); default: the first one")
p.add_argument("--filter-seed", type=int, default=0)
p.add_argument("--counts-only", action="store_true")
args = p.parse_args()

df = pd.read_csv(f"results/eval_{args.tag}.csv")
if "model" not in df:
    df["model"] = "ppo_seed0"
if "filter_seed" not in df:
    df["filter_seed"] = 0


def outcome(crashed, off_road, success):
    return "crash" if crashed else "off-road" if off_road else "arrived" if success else "time limit"


def paired(model, fseed):
    d = df[df["model"] == model]
    base = d[d["filter"] == "none"].set_index(["setting", "seed"])
    mpc = d[(d["filter"] == "mpc") & (d["filter_seed"] == fseed)].set_index(["setting", "seed"])
    return pd.merge(base, mpc, left_index=True, right_index=True, suffixes=("_none", "_mpc"))


if args.counts_only:
    rows = []
    for model in sorted(df["model"].unique()):
        for fs in sorted(df.loc[df["filter"] == "mpc", "filter_seed"].unique()):
            b = paired(model, fs)
            for s, g in b.groupby(level="setting"):
                rows.append(dict(model=model, filter_seed=fs, setting=s, episodes=len(g),
                                 fixed=int((~g.success_none & g.success_mpc).sum()),
                                 broke=int((g.success_none & ~g.success_mpc).sum())))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    print("\nTotals per setting (all models and filter seeds):")
    print(t.groupby("setting")[["episodes", "fixed", "broke"]].sum().to_string())
    raise SystemExit

model = args.model or sorted(df["model"].unique())[0]
both = paired(model, args.filter_seed)
print(f"Model {model}, filter seed {args.filter_seed}\n")

print("Filter fixed it (PPO alone failed, PPO + MPC filter arrived):")
for (s, seed), r in both.iterrows():
    if (not r.success_none) and r.success_mpc:
        print(f"  Setting {s}, seed {seed}: PPO alone -> "
              f"{outcome(r.crashed_none, r.off_road_none, False)} at {r.route_completion_none:.0%} of the route")

print("\nFilter still failed:")
for (s, seed), r in both.iterrows():
    if not r.success_mpc:
        print(f"  Setting {s}, seed {seed}: PPO + MPC -> "
              f"{outcome(r.crashed_mpc, r.off_road_mpc, False)} at {r.route_completion_mpc:.0%} "
              f"(PPO alone: {'arrived' if r.success_none else 'failed'})")

print("\nCounts per setting:")
for s, g in both.groupby(level="setting"):
    print(f"  {s}: fixed {int((~g.success_none & g.success_mpc).sum())}, "
          f"broke {int((g.success_none & ~g.success_mpc).sum())}, of {len(g)} episodes")
