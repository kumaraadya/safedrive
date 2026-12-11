"""Rebuild every table and figure in the final report from the evaluation CSVs.

Run from the safedrive folder (no simulator needed, takes a few seconds):
    python -m scripts.make_report_figures

Inputs (written by evaluation.run_eval and scripts.select_checkpoint):
    results/eval_final100.csv        main evaluation: 3 PPO models x {none, baseline, mpc x 3 filter seeds}
                                     x settings A, B, C x 100 roads = 4,500 episodes
    results/eval_final_p2filter.csv  Phase 2 filter rules on the first 50 roads (filter seed 0)
    results/eval_abl_*.csv           ablations (ppo_seed0, filter seed 0, first 50 roads)
    results/checkpoints_seed{1,2}.csv  validation scores used to pick the best checkpoints
Outputs:
    results/report/tables/*.md and *.csv, results/report/figures/*.png
"""
import argparse
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

CTRL = {"ppo": "PPO alone", "ppo+baseline": "+ baseline filter", "ppo+mpc": "+ MPC filter (ours)"}
SETTINGS = {"A": "A (trained, easy)", "B": "B (trained, hard)", "C": "C (unseen)"}
ABLATIONS = [("final", "Final: hold 0.5 s, recovery 1.5 s, 24 samples"),
             ("abl_hold2", "Hold each candidate 2.0 s (proposal)"),
             ("abl_rec10", "Recovery 1.0 s"),
             ("abl_rec25", "Recovery 2.5 s"),
             ("abl_s8", "8 random samples"),
             ("abl_s48", "48 random samples"),
             ("abl_lane", "Traffic predicted along its lane")]


def load(path):
    d = pd.read_csv(path)
    for c in ["success", "crashed", "off_road", "timeout"]:
        d[c] = d[c].astype(str).str.lower().eq("true")
    return d


def write(df, name, out, floatfmt=None):
    df.to_csv(out / f"{name}.csv", index=False)
    try:
        md = df.to_markdown(index=False, floatfmt=floatfmt) if floatfmt else df.to_markdown(index=False)
    except ImportError:                         # tabulate not installed
        md = df.to_string(index=False)
    (out / f"{name}.md").write_text(md + "\n", encoding="utf-8")
    print(f"\n## {name}\n{md}")


def pct(x):
    return round(100 * x, 1)


def mcnemar_exact(a, b):
    """Two-sided exact McNemar p-value for paired booleans a, b (same episodes)."""
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    n, k = n01 + n10, min(n01, n10)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    args = p.parse_args()
    res = Path(args.results)
    tab = res / "report" / "tables"
    fig = res / "report" / "figures"
    tab.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)

    d = load(res / "eval_final100.csv")
    d["roads"] = np.where(d.seed % 1000 < 50, "first 50", "new 50")

    # ---- Table: main results (mean over 3 PPO models; MPC also over 3 filter seeds) ----
    rows = []
    for s in "ABC":
        for c in CTRL:
            g = d[(d.setting == s) & (d.controller == c)]
            by_model = g.groupby("model").success.mean()
            rows.append({"Setting": s, "Controller": CTRL[c],
                         "Success %": pct(g.success.mean()), "Success sd %": pct(by_model.std()),
                         "Crash %": pct(g.crashed.mean()), "Off-road %": pct(g.off_road.mean()),
                         "Timeout %": pct(g.timeout.mean()),
                         "Route completion": round(g.route_completion.mean(), 2),
                         "Speed m/s": round(g.avg_speed_m_s.mean(), 2),
                         "Interventions %": pct(g.intervention_rate.mean()) if c != "ppo" else np.nan,
                         "No-safe steps %": pct(g.no_safe_rate.mean()) if c == "ppo+mpc" else np.nan,
                         "Steer change": round(g.steer_change.mean(), 3),
                         "Episodes": len(g)})
    main_t = pd.DataFrame(rows)
    write(main_t, "table_main_results", tab)

    # ---- Table: success per PPO model ----
    pm = d.groupby(["setting", "model", "controller"]).success.mean().mul(100).round(1).unstack("controller")
    pm = pm.rename(columns=CTRL).reset_index()
    write(pm, "table_success_per_model", tab)

    # ---- Table: success rules from the proposal ----
    sp = d.groupby(["setting", "controller"]).avg_speed_m_s.mean().unstack()
    rc = d.groupby(["setting", "controller"]).route_completion.mean().unstack()
    m = d[d.controller == "ppo+mpc"]
    rules = pd.DataFrame({"Setting": list("ABC"),
                          "Route completion alone": rc["ppo"].round(2).values,
                          "Route completion with MPC": rc["ppo+mpc"].round(2).values,
                          "Speed change with MPC %": ((sp["ppo+mpc"] / sp["ppo"] - 1) * 100).round(1).values,
                          "Speed change with baseline %": ((sp["ppo+baseline"] / sp["ppo"] - 1) * 100).round(1).values,
                          "Filter time mean ms (14 parallel runs)": m.groupby("setting").filter_ms_mean.mean().round(1).values,
                          "Filter time p95 ms (14 parallel runs)": m.groupby("setting").filter_ms_p95.mean().round(1).values})
    write(rules, "table_success_rules", tab)

    # ---- Table: paired comparison, road by road (per filter seed) ----
    key = ["setting", "model", "seed"]
    alone = d[d.controller == "ppo"].set_index(key).success
    rows = []
    for s in "ABC":
        a = alone.loc[s]
        r = {"Setting": s, "PPO-alone failures (of 300)": int((~a).sum()),
             "PPO-alone successes": int(a.sum())}
        fixed, broke = [], []
        for fs in sorted(m.filter_seed.unique()):
            f = m[(m.setting == s) & (m.filter_seed == fs)].set_index(["model", "seed"]).success
            j = pd.concat([a, f], axis=1, keys=["a", "f"]).dropna()
            fixed.append(int((~j.a.astype(bool) & j.f.astype(bool)).sum()))
            broke.append(int((j.a.astype(bool) & ~j.f.astype(bool)).sum()))
        b = d[(d.setting == s) & (d.controller == "ppo+baseline")].set_index(["model", "seed"]).success
        jb = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
        r.update({"MPC fixed (per filter seed)": " / ".join(map(str, fixed)),
                  "MPC broke (per filter seed)": " / ".join(map(str, broke)),
                  "Baseline fixed": int((~jb.a.astype(bool) & jb.b.astype(bool)).sum()),
                  "Baseline broke": int((jb.a.astype(bool) & ~jb.b.astype(bool)).sum())})
        rows.append(r)
    write(pd.DataFrame(rows), "table_paired_counts", tab)

    # ---- Table: first 50 roads vs. the 50 roads added for the final run ----
    old_new = (d.groupby(["setting", "controller", "roads"]).success.mean().mul(100).round(1)
               .unstack(["controller", "roads"]))
    old_new.columns = [f"{CTRL[c]} {r}" for c, r in old_new.columns]
    old_new = old_new.reset_index()
    rc_on = d[d.controller == "ppo"].groupby(["setting", "roads"]).route_completion.mean().round(2).unstack()
    old_new["PPO-alone route completion first 50"] = rc_on["first 50"].values
    old_new["PPO-alone route completion new 50"] = rc_on["new 50"].values
    try:                                   # Welch t-test on per-road MPC success (needs scipy)
        from scipy.stats import ttest_ind
        road = d[d.controller == "ppo+mpc"].groupby(["setting", "roads", "seed"]).success.mean()
        old_new["MPC first vs new, Welch p"] = [round(ttest_ind(road.loc[(s, "first 50")], road.loc[(s, "new 50")],
                                                               equal_var=False).pvalue, 3) for s in old_new.setting]
    except ImportError:
        print("(scipy not installed: Welch p-values skipped)")
    write(old_new, "table_first_vs_new_roads", tab)

    # ---- Table: closest gap and time-to-collision on drives both PPO alone and the filter finished ----
    pa = d[d.controller == "ppo"].set_index(key)[["success", "min_clearance_m", "min_ttc_s"]]
    rows = []
    for c in ["ppo+baseline", "ppo+mpc"]:
        f = d[d.controller == c].set_index(key)[["success", "min_clearance_m", "min_ttc_s"]]
        j = f.join(pa, rsuffix="_alone")
        both = j[j.success & j.success_alone]
        rows.append({"Filter": CTRL[c], "Paired drives (both succeeded)": len(both),
                     "Median closest gap, filter m": round(both.min_clearance_m.median(), 2),
                     "Median closest gap, alone m": round(both.min_clearance_m_alone.median(), 2),
                     "Filter gap larger %": pct((both.min_clearance_m > both.min_clearance_m_alone).mean()),
                     "Gap < 0.5 m, filter %": pct((both.min_clearance_m < 0.5).mean()),
                     "Gap < 0.5 m, alone %": pct((both.min_clearance_m_alone < 0.5).mean()),
                     "Median min TTC, filter s": round(both.min_ttc_s.median(), 2),
                     "Median min TTC, alone s": round(both.min_ttc_s_alone.median(), 2)})
    write(pd.DataFrame(rows), "table_clearance_ttc", tab)

    # ---- Table: Phase 2 filter rules vs. final filter (same 3 models, first 50 roads, filter seed 0) ----
    p2 = res / "eval_final_p2filter.csv"
    if p2.exists():
        q = load(p2)
        ref = m[(m.filter_seed == 0) & (m.seed % 1000 < 50)]
        t = pd.DataFrame({"Setting": list("ABC"),
                          "Phase 2 filter success %": q.groupby("setting").success.mean().mul(100).round(1).values,
                          "Final filter success %": ref.groupby("setting").success.mean().mul(100).round(1).values,
                          "Phase 2 off-road %": q.groupby("setting").off_road.mean().mul(100).round(1).values,
                          "Final off-road %": ref.groupby("setting").off_road.mean().mul(100).round(1).values,
                          "Phase 2 speed m/s": q.groupby("setting").avg_speed_m_s.mean().round(2).values,
                          "Final speed m/s": ref.groupby("setting").avg_speed_m_s.mean().round(2).values})
        write(t, "table_phase2_vs_final", tab)

    # ---- Table: ablations (ppo_seed0, filter seed 0, first 50 roads per setting) ----
    rows = []
    ref = m[(m.model == "ppo_seed0") & (m.filter_seed == 0) & (m.seed % 1000 < 50)].set_index(["setting", "seed"]).success
    for tag, label in ABLATIONS:
        if tag == "final":
            a = m[(m.model == "ppo_seed0") & (m.filter_seed == 0) & (m.seed % 1000 < 50)]
        else:
            f = res / f"eval_{tag}.csv"
            if not f.exists():
                continue
            a = load(f)
        s = a.groupby("setting").success.mean().mul(100).round(1)
        pval = None
        if tag != "final":
            j = pd.concat([ref, a.set_index(["setting", "seed"]).success], axis=1, keys=["r", "a"]).dropna()
            pval = float("%.3g" % mcnemar_exact(j.r.astype(bool).values, j.a.astype(bool).values))
        rows.append({"Variant": label, "Mean success %": round(100 * a.success.mean(), 1),
                     "A %": s.get("A"), "B %": s.get("B"), "C %": s.get("C"),
                     "p vs. final (exact McNemar, paired)": pval,
                     "Mean off-road %": round(100 * a.off_road.mean(), 1),
                     "Filter time ms": round(a.filter_ms_mean.mean(), 1), "Episodes": len(a)})
    write(pd.DataFrame(rows), "table_ablations", tab)

    # ---- Figures ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    colors = {"ppo": "#8a8f99", "ppo+baseline": "#4f74b0", "ppo+mpc": "#e07a24"}

    # Figure: success rate per setting and controller, error bars = sd across the 3 PPO models
    fig1, ax = plt.subplots(figsize=(3.5, 2.2), dpi=300)
    w = 0.26
    for i, c in enumerate(CTRL):
        sub = main_t[main_t.Controller == CTRL[c]]
        x = np.arange(3) + (i - 1) * w
        ax.bar(x, sub["Success %"], w, color=colors[c], label=CTRL[c],
               yerr=sub["Success sd %"], capsize=2, error_kw={"lw": 0.7})
        for xi, v, e in zip(x, sub["Success %"], sub["Success sd %"].fillna(0)):
            ax.text(xi, v + e + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(range(3))
    ax.set_xticklabels([SETTINGS[s] for s in "ABC"])
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 115)
    ax.legend(frameon=False, fontsize=6.5, loc="upper right")
    fig1.tight_layout()
    fig1.savefig(fig / "fig_success.png")

    # Figure: validation score of each saved checkpoint (seeds 1 and 2)
    fig2, ax = plt.subplots(figsize=(3.5, 1.9), dpi=300)
    for sd, mk, col in [(1, "o", "#4f74b0"), (2, "s", "#e07a24")]:
        f = res / f"checkpoints_seed{sd}.csv"
        if f.exists():
            c = pd.read_csv(f)
            c = c[c.steps.astype(str) != "final"]          # the end-of-training model duplicates the last checkpoint
            steps = c.steps.astype(str).str.replace(",", "").astype(int) / 1e6
            o = np.argsort(steps.values)
            ax.plot(steps.values[o], 100 * c.success_A.values[o], marker=mk, ms=3, lw=1, color=col, label=f"seed {sd}: Setting A")
            ax.plot(steps.values[o], 100 * c.success_B.values[o], marker=mk, ms=3, lw=1, ls="--", color=col, mfc="white", label=f"seed {sd}: Setting B")
    ax.set_xlabel("Training steps (millions)")
    ax.set_ylabel("Validation success (%)")
    ax.set_ylim(-5, 100)
    ax.legend(frameon=False, fontsize=6, ncol=2)
    fig2.tight_layout()
    fig2.savefig(fig / "fig_checkpoints.png")
    print(f"\nFigures written to {fig}, tables to {tab}")


if __name__ == "__main__":
    main()
