"""Pick the best checkpoint of a PPO training run, on validation roads (not the test roads).

Run from the safedrive folder after training, e.g.:
  python -m scripts.select_checkpoint --seed 1 --jobs 8

Every checkpoint in results/ckpt/ppo_seed<N>_*_steps.zip and the final results/ppo_seed<N>.zip is
driven (PPO alone, no filter) on validation seeds 100-119 of Settings A and B. These are training
seeds, but not the evaluation seeds (0-99), so the test results stay untouched by this choice.
Score: mean success over A and B; ties broken by route completion. The winner is copied to
results/ppo_seed<N>_best.zip and the table is saved to results/checkpoints_seed<N>.csv.
"""
import argparse
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pandas as pd

from evaluation.run_eval import run_episodes

VAL_SEEDS = list(range(100, 120))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True, help="training seed whose checkpoints to compare")
    p.add_argument("--min-steps", type=int, default=300_000, help="skip checkpoints earlier than this")
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()

    ckpts = []
    for f in Path("results/ckpt").glob(f"ppo_seed{args.seed}_*_steps.zip"):
        steps = int(re.search(r"_(\d+)_steps", f.name).group(1))
        if steps >= args.min_steps:
            ckpts.append((steps, f))
    final = Path(f"results/ppo_seed{args.seed}.zip")
    if final.exists():
        ckpts.append((max([s for s, _ in ckpts], default=0) + 1, final))   # sorts last
    if not ckpts:
        raise SystemExit(f"No checkpoints found for seed {args.seed} in results/ckpt")
    ckpts.sort()
    print(f"Comparing {len(ckpts)} checkpoints of seed {args.seed} on validation seeds "
          f"{VAL_SEEDS[0]}-{VAL_SEEDS[-1]} of A and B ...")

    jobs = [("ppo", str(f), s, "none", VAL_SEEDS[i:i + 10]) for _, f in ckpts for s in ("A", "B")
            for i in range(0, len(VAL_SEEDS), 10)]
    rows = []
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn")) as ex:
        for r in ex.map(run_episodes, *zip(*jobs)):
            rows += r
    df = pd.DataFrame(rows)
    names = {Path(f).stem: ("final" if f == final else f"{s:,}") for s, f in ckpts}
    table = (df.pivot_table(index="model", columns="setting", values=["success", "route_completion"], aggfunc="mean")
               .round(3))
    table.columns = [f"{v}_{s}" for v, s in table.columns]
    table["score"] = (table["success_A"] + table["success_B"]) / 2
    table["completion"] = (table["route_completion_A"] + table["route_completion_B"]) / 2
    table["steps"] = [names[m] for m in table.index]
    table = table.loc[[Path(f).stem for _, f in ckpts]]                     # training order
    best = table.sort_values(["score", "completion"], ascending=False).index[0]
    out = Path(f"results/checkpoints_seed{args.seed}.csv")
    table.to_csv(out)
    pd.set_option("display.width", 200)
    print(table[["steps", "success_A", "success_B", "route_completion_A", "route_completion_B", "score"]].to_string())
    src = next(f for _, f in ckpts if Path(f).stem == best)
    dst = Path(f"results/ppo_seed{args.seed}_best.zip")
    shutil.copy(src, dst)
    print(f"\nBest: {best} ({names[best] if names[best] == 'final' else names[best] + ' steps'}) -> copied to {dst}. Table saved to {out}")


if __name__ == "__main__":
    main()
