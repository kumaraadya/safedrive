"""Phase 1 check: versions, the three settings load, and the simulator steps.

Run from the safedrive folder:   python -m scripts.verify_setup
Output is also saved to results/verify_setup.txt (put a screenshot in the report).
"""
import platform
import sys
import time
from pathlib import Path

import numpy as np

RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)
lines = []


def log(msg=""):
    print(msg)
    lines.append(str(msg))


def main():
    import gymnasium
    import metadrive
    import stable_baselines3
    import torch
    from metadrive.envs import MetaDriveEnv

    from envs.settings import SETTINGS, build_env

    log("=== SafeDrive setup check ===")
    log(f"OS: {platform.platform()}")
    log(f"Python: {sys.version.split()[0]}")
    from metadrive.version import VERSION as md_version
    log(f"MetaDrive: {md_version}")
    log(f"Stable-Baselines3: {stable_baselines3.__version__}")
    log(f"PyTorch: {torch.__version__}")
    log(f"Gymnasium: {gymnasium.__version__}")

    (RESULTS / "default_config.txt").write_text(str(MetaDriveEnv.default_config()))
    log("Saved MetaDrive default config to results/default_config.txt")

    for name in ["A", "B", "C"]:
        env = build_env(name)
        obs, info = env.reset(seed=SETTINGS[name]["start_seed"])
        steps, t0 = 0, time.time()
        for _ in range(200):
            obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
            steps += 1
            if terminated or truncated:
                obs, info = env.reset()
        fps = steps / (time.time() - t0)
        log(f"Setting {name}: map={SETTINGS[name]['map']}, obs shape={obs.shape}, "
            f"action space={env.action_space}, {fps:.0f} steps/s (random actions)")
        env.close()

    log(f"Info keys: {sorted(info.keys())}")
    log("All checks passed.")
    (RESULTS / "verify_setup.txt").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
