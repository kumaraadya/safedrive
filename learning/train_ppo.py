"""Train PPO on Settings A and B (half the workers each), as in the proposal.

Run from the safedrive folder:
  python -m learning.train_ppo --steps 1000000 --n-envs 4 --seed 0
  python -m learning.train_ppo --steps 1000000 --n-envs 8 --seed 1 --lr-decay   (learning rate falls linearly to 0)
Watch training:  tensorboard --logdir results/tb
"""
import argparse
import time

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from envs.settings import make_env


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--n-envs", type=int, default=4, help="parallel simulators; use 4 on a laptop")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr-decay", action="store_true", help="decay the learning rate linearly from 3e-4 to 0")
    args = p.parse_args()

    half = max(1, args.n_envs // 2)
    fns = [make_env("A") for _ in range(half)] + [make_env("B") for _ in range(args.n_envs - half)]
    # MetaDrive allows one simulator per process, so each env gets its own process.
    env = VecMonitor(SubprocVecEnv(fns))

    lr = (lambda progress_remaining: 3e-4 * progress_remaining) if args.lr_decay else 3e-4
    model = PPO("MlpPolicy", env, n_steps=1024, batch_size=256, learning_rate=lr,
                gamma=0.99, tensorboard_log="results/tb", seed=args.seed, verbose=1)
    t0 = time.time()
    model.learn(total_timesteps=args.steps, tb_log_name=f"ppo_seed{args.seed}",
                callback=CheckpointCallback(save_freq=max(1, 100_000 // args.n_envs),
                                            save_path="results/ckpt", name_prefix=f"ppo_seed{args.seed}"))
    model.save(f"results/ppo_seed{args.seed}")
    print(f"Done: {args.steps} steps in {(time.time() - t0) / 60:.1f} min. Saved results/ppo_seed{args.seed}.zip")
    env.close()


if __name__ == "__main__":  # required on Windows for multiprocessing
    main()
