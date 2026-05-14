from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from env_utils import make_env_thunk


def build_vec_env(num_envs: int, seed: int, log_dir: Path, eval_env: bool = False):
    def _factory(rank: int):
        def _thunk():
            env = make_env_thunk(seed=seed + rank)()
            log_path = log_dir / ("eval" if eval_env else f"train_{rank}")
            log_path.mkdir(parents=True, exist_ok=True)
            return Monitor(env, filename=str(log_path / "monitor"))

        return _thunk

    thunks = [_factory(i) for i in range(num_envs)]
    if num_envs == 1:
        return DummyVecEnv(thunks)
    return SubprocVecEnv(thunks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-steps", type=int, default=500_000)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-dir", type=str, default="runs/ppo")
    parser.add_argument("--eval-freq", type=int, default=20_000)
    args = parser.parse_args()

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    vec_env = build_vec_env(args.num_envs, args.seed, log_dir)
    eval_env = build_vec_env(1, args.seed + 9999, log_dir, eval_env=True)

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=2.5e-4,
        n_steps=512,
        batch_size=512,
        n_epochs=4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(net_arch=[256, 256]),
        tensorboard_log=str(log_dir / "tb"),
        seed=args.seed,
        verbose=1,
    )

    eval_cb = EvalCallback(
        eval_env=eval_env,
        best_model_save_path=str(log_dir / "best"),
        log_path=str(log_dir / "eval_log"),
        eval_freq=max(args.eval_freq // args.num_envs, 1),
        n_eval_episodes=10,
        deterministic=True,
        render=False,
    )
    ckpt_cb = CheckpointCallback(
        save_freq=max(50_000 // args.num_envs, 1),
        save_path=str(log_dir / "ckpt"),
        name_prefix="ppo_tetris",
    )

    model.learn(total_timesteps=args.total_steps, callback=[eval_cb, ckpt_cb])
    model.save(log_dir / "final.zip")
    print(f"Saved final model to {log_dir / 'final.zip'}")


if __name__ == "__main__":
    main()
