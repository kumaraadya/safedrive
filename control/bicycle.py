"""Bicycle model with understeer and a lateral-acceleration limit, calibrated on MetaDrive data.

Model (dt = 0.1 s, MetaDrive's default control interval):
    x'   = x + v cos(psi) dt
    y'   = y + v sin(psi) dt
    d'   = d + alpha * (steer - d)                 (steering responds with a first-order lag)
    psi' = psi + r dt,   r = clip( v * k_steer * d' / (1 + K_us * v^2),  -a_lat_max / v, +a_lat_max / v )
    v'   = max(0, v + accel(throttle, v) dt)
    accel = c0*thr+ + c1*thr+*v + c2*thr- + c3*v + c4   (thr+ = max(throttle,0), thr- = min(throttle,0))

Why not the plain kinematic model (K_us = 0, no limit, the Phase 1 version)? MetaDrive simulates
tyre physics: above about 10 m/s the car understeers and its lateral acceleration saturates near
7-8 m/s^2, while the kinematic model predicted up to 30 m/s^2. The safety filter then believed
hard steering would turn the car away from road edges and vehicles when it would not. The
steering also takes about 0.2 s to take effect, which the lag term models.

The state is (x, y, psi, v, d), where d is the steering currently in effect. Only samples where
the car is still on the road are used for fitting and testing.

Run from the safedrive folder:  python -m control.bicycle
It fits both models on 80% of the logged episodes, reports their 1 s / 2 s / 3 s position
error on the other 20%, saves the improved model to results/bicycle_params.json, and plots it.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

DT = 0.1
PARAMS_PATH = Path("results/bicycle_params.json")


def accel_features(throttle, v):
    tp, tn = np.maximum(throttle, 0), np.minimum(throttle, 0)
    return np.stack([tp, tp * v, tn, v, np.ones_like(v)], axis=-1)


def yaw_rate(v, steer, params):
    r = v * params["k_steer"] * steer / (1.0 + params.get("k_us", 0.0) * v ** 2)
    a_max = params.get("a_lat_max")
    if a_max is not None:
        lim = a_max / np.maximum(v, 0.5)
        r = np.clip(r, -lim, lim)
    return r


def step(state, action, params):
    """state: (..., 5) = x, y, psi, v, d.  action: (..., 2) = steer, throttle. Vectorized."""
    x, y, psi, v, d = np.moveaxis(state, -1, 0)
    steer, thr = np.moveaxis(action, -1, 0)
    d = d + params.get("steer_alpha", 1.0) * (steer - d)
    accel = accel_features(thr, v) @ np.asarray(params["accel"])
    return np.stack([x + v * np.cos(psi) * DT,
                     y + v * np.sin(psi) * DT,
                     psi + yaw_rate(v, d, params) * DT,
                     np.maximum(0.0, v + accel * DT),
                     d], axis=-1)


def rollout(state, actions, params):
    """Roll out a sequence of actions (H, 2) or a batch (N, H, 2). Returns states (..., H, 5)."""
    out = []
    s = np.broadcast_to(np.asarray(state, dtype=float), actions.shape[:-2] + (5,)).copy()
    for k in range(actions.shape[-2]):
        s = step(s, actions[..., k, :], params)
        out.append(s)
    return np.stack(out, axis=-2)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def add_steer_state(df, alpha):
    """Column `d`: the steering in effect before each step, under a first-order lag."""
    out = np.zeros(len(df))
    i = 0
    for _, e in df.groupby("episode", sort=False):
        d = 0.0
        for x in e["steer"].values:
            out[i] = d
            d = d + alpha * (x - d)
            i += 1
    df = df.copy()
    df["d"] = out
    return df


def _pairs(df):
    nxt = df.groupby("episode").shift(-1)
    ok = nxt["x"].notna() & (df["speed"] > 1.0)
    if "on_road" in df:
        ok &= df["on_road"].astype(bool) & nxt["on_road"].astype(bool)
    return df[ok], nxt[ok]


def fit_accel(d, n):
    acc = (n["speed"].values - d["speed"].values) / DT
    coef, *_ = np.linalg.lstsq(accel_features(d["throttle"].values, d["speed"].values), acc, rcond=None)
    return coef.tolist()


def fit_kinematic(df):
    """Phase 1 model: yaw rate = v * k * steer (no lag, no understeer)."""
    d, n = _pairs(df)
    r = wrap(n["heading"].values - d["heading"].values) / DT
    u = d["speed"].values * d["steer"].values
    return dict(k_steer=float(np.sum(u * r) / np.sum(u * u)), accel=fit_accel(d, n), dt=DT)


def fit(df):
    """Improved model: grid search over steering lag, understeer K_us and limit a_lat_max;
    least squares for k_steer."""
    best = None
    for alpha in (0.2, 0.3, 0.4, 0.5, 0.7, 1.0):
        d, n = _pairs(add_steer_state(df, alpha))
        r = wrap(n["heading"].values - d["heading"].values) / DT
        v = d["speed"].values
        st = d["d"].values + alpha * (d["steer"].values - d["d"].values)   # steering in effect during the step
        for k_us in np.linspace(0.0, 0.03, 16):
            u = v * st / (1 + k_us * v ** 2)
            k = float(np.sum(u * r) / np.sum(u * u))
            for a_max in np.arange(5.0, 10.01, 0.5):
                p = dict(k_steer=k, k_us=float(k_us), a_lat_max=float(a_max), steer_alpha=alpha)
                err = float(np.mean((yaw_rate(v, st, p) - r) ** 2))
                if best is None or err < best[0]:
                    best = (err, p)
    params = best[1]
    d, n = _pairs(df)
    params.update(accel=fit_accel(d, n), dt=DT)
    return params


def prediction_error(df, params, horizons=(10, 20, 30)):
    errs = {h: [] for h in horizons}
    df = add_steer_state(df, params.get("steer_alpha", 1.0))
    for _, ep in df.groupby("episode"):
        ep = ep.reset_index(drop=True)
        S = ep[["x", "y", "heading", "speed", "d"]].values
        A = ep[["steer", "throttle"]].values
        onr = ep["on_road"].values.astype(bool) if "on_road" in ep else np.ones(len(ep), bool)
        for i in range(0, len(ep) - max(horizons), 5):
            if not onr[i:i + max(horizons) + 1].all():      # only segments that stay on the road
                continue
            pred = rollout(S[i], A[i:i + max(horizons)], params)
            for h in horizons:
                errs[h].append(np.linalg.norm(pred[h - 1, :2] - S[i + h, :2]))
    return {f"{h * DT:.0f} s": dict(mean_m=float(np.mean(e)), p95_m=float(np.percentile(e, 95)), n=len(e))
            for h, e in errs.items()}


DEFAULT_PARAMS_PATH = Path(__file__).with_name("default_bicycle_params.json")


def load_params():
    """Your own calibration (results/bicycle_params.json) if it exists, else the packaged default."""
    path = PARAMS_PATH if PARAMS_PATH.exists() else DEFAULT_PARAMS_PATH
    return json.loads(path.read_text())


def main():
    df = pd.read_csv("results/rollouts.csv")
    episodes = df["episode"].unique()
    train = df[df["episode"].isin(episodes[: int(0.8 * len(episodes))])]
    test = df[~df["episode"].isin(train["episode"].unique())]

    kin = fit_kinematic(train)
    params = fit(train)
    PARAMS_PATH.write_text(json.dumps(params, indent=2))
    print("Improved model parameters:", json.dumps(params, indent=2))

    report = {}
    for name, p in [("kinematic (Phase 1)", kin), ("understeer + lateral limit (Phase 2)", params)]:
        err = prediction_error(test, p)
        report[name] = err
        print(f"Position prediction error on held-out episodes, {name}:")
        for k, v in err.items():
            print(f"  {k} ahead: mean {v['mean_m']:.2f} m, 95th percentile {v['p95_m']:.2f} m ({v['n']} samples)")
    Path("results/bicycle_error.json").write_text(json.dumps(report, indent=2))
    plot_example(test, kin, params)


def plot_example(df, kin, params, path="results/bicycle_prediction.png"):
    """One held-out episode: actual path vs. 2 s predictions of both models."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # the episode with the most high-speed steering
    def score(g):
        return float(((g["speed"] > 10) & (g["steer"].abs() > 0.4)).sum())
    ep = max((g for _, g in df.groupby("episode")), key=score)
    ep_k = add_steer_state(ep, 1.0).reset_index(drop=True)
    ep_n = add_steer_state(ep, params.get("steer_alpha", 1.0)).reset_index(drop=True)
    ep = ep_n
    S, A = ep[["x", "y", "heading", "speed", "d"]].values, ep[["steer", "throttle"]].values
    S_k = ep_k[["x", "y", "heading", "speed", "d"]].values
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.plot(S[:, 0], S[:, 1], color="#14213D", lw=2.2, label="actual path (MetaDrive)")
    for j, i in enumerate(range(0, len(ep) - 20, 25)):
        pk = rollout(S_k[i], A[i:i + 20], kin)
        pn = rollout(S[i], A[i:i + 20], params)
        ax.plot(pk[:, 0], pk[:, 1], ":", color="#B0413E", lw=1.6, label="kinematic model, 2 s" if j == 0 else None)
        ax.plot(pn[:, 0], pn[:, 1], "--", color="#2F6FDB", lw=1.6, label="understeer + limit model, 2 s" if j == 0 else None)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.axis("equal"); ax.legend(loc="best")
    ax.set_title("2-second predictions vs. actual path (held-out episode)")
    fig.tight_layout(); fig.savefig(path, dpi=150)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
