"""Summary table of one evaluation CSV (or all of them).

Run from the safedrive folder:
  python -m evaluation.summarize                 # every results/eval_*.csv
  python -m evaluation.summarize --tag main      # only results/eval_main.csv
  python -m evaluation.summarize --tag final     # several PPO seeds / filter seeds: mean ± std across runs

A "run" is one PPO model with one filter sampling seed. With several runs per controller, each
number is the mean over runs, and the ± columns give the standard deviation across runs.
Saves results/summary_<tag or all>.csv and prints the table.
"""
import argparse
from pathlib import Path

import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--tag", default=None)
p.add_argument("--by-model", action="store_true", help="also print one row per PPO model")
args = p.parse_args()

if args.tag:
    files = [Path("results") / f"eval_{args.tag}.csv"]
else:
    files = sorted(f for f in Path("results").glob("eval_*.csv"))
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
for col in ["timeout", "intervention_rate", "no_safe_rate", "filter_ms_mean", "filter_ms_p95", "steer_change",
            "min_clearance_m", "min_ttc_s"]:
    if col not in df:
        df[col] = float("nan")
if "model" not in df:
    df["model"] = "ppo_seed0"
if "filter_seed" not in df:
    df["filter_seed"] = 0

METRICS = dict(success="success", crash="crashed", off_road="off_road", timeout="timeout",
               route_completion="route_completion", speed_m_s="avg_speed_m_s", steer_change="steer_change",
               interventions="intervention_rate", no_safe="no_safe_rate", filter_ms="filter_ms_mean",
               filter_ms_p95="filter_ms_p95", min_clear_m="min_clearance_m", min_ttc_s="min_ttc_s")
SPREAD = ["success", "crash", "off_road", "route_completion"]

# 1. one row per run (model x filter seed)
per_run = (df.groupby(["setting", "controller", "model", "filter_seed"], sort=True)
             .agg(episodes=("seed", "count"), **{k: (v, "mean") for k, v in METRICS.items()})
             .reset_index())
# 2. mean (and std) across runs
g = per_run.groupby(["setting", "controller"], sort=True)
summary = g.agg(runs=("model", "count"), episodes=("episodes", "sum"),
                **{k: (k, "mean") for k in METRICS}).reset_index()
if summary["runs"].max() > 1:
    std = g[SPREAD].std(ddof=1).reset_index().rename(columns={k: f"{k}_sd" for k in SPREAD})
    summary = summary.merge(std, on=["setting", "controller"])
    order = ["setting", "controller", "runs", "episodes"]
    for k in METRICS:
        order.append(k)
        if k in SPREAD:
            order.append(f"{k}_sd")
    summary = summary[order]
summary = summary.round(3)

out = Path("results") / f"summary_{args.tag or 'all'}.csv"
summary.to_csv(out, index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
print(summary.to_string(index=False))
if args.by_model:
    bym = (per_run.groupby(["setting", "controller", "model"], sort=True)[list(METRICS)].mean().round(3).reset_index())
    print("\nPer PPO model (mean over filter seeds):")
    print(bym[["setting", "controller", "model", "success", "crash", "off_road", "route_completion",
               "speed_m_s", "interventions"]].to_string(index=False))
    bym.to_csv(Path("results") / f"summary_{args.tag or 'all'}_by_model.csv", index=False)
print(f"\nSaved {out}")
