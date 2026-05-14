from __future__ import annotations

import argparse
import csv
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from env_utils import make_env
from sac_discrete import DiscreteSAC, TBLogger


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-steps", type=int, default=500_000)
    parser.add_argument("--learning-starts", type=int, default=5_000)
    parser.add_argument("--update-every", type=int, default=4)
    parser.add_argument("--updates-per-step", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--buffer-size", type=int, default=200_000)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--target-entropy-ratio", type=float, default=0.98)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-dir", type=str, default="runs/sac")
    parser.add_argument("--log-interval", type=int, default=1000)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    tb = TBLogger(log_dir / "tb")

    env = make_env(seed=args.seed)
    obs_dim = int(np.prod(env.observation_space.shape))
    n_actions = env.action_space.n

    agent = DiscreteSAC(
        obs_dim=obs_dim,
        n_actions=n_actions,
        device=args.device,
        gamma=args.gamma,
        tau=args.tau,
        lr=args.lr,
        batch_size=args.batch_size,
        buffer_size=args.buffer_size,
        target_entropy_ratio=args.target_entropy_ratio,
        seed=args.seed,
    )

    monitor_path = log_dir / "monitor.csv"
    monitor = open(monitor_path, "w", newline="")
    writer = csv.writer(monitor)
    writer.writerow(["episode", "step", "return", "length", "wall_time"])

    obs, _ = env.reset(seed=args.seed)
    obs = obs.astype(np.float32)
    ep_return, ep_length, ep_idx = 0.0, 0, 0
    return_window = deque(maxlen=100)
    length_window = deque(maxlen=100)
    start_time = time.time()

    for step in range(1, args.total_steps + 1):
        if step < args.learning_starts:
            action = env.action_space.sample()
        else:
            action = agent.select_action(obs, deterministic=False)

        next_obs, reward, terminated, truncated, _ = env.step(action)
        next_obs = next_obs.astype(np.float32)
        done = terminated or truncated
        agent.buffer.add(obs, action, reward, next_obs, terminated)

        obs = next_obs
        ep_return += float(reward)
        ep_length += 1

        if done:
            ep_idx += 1
            return_window.append(ep_return)
            length_window.append(ep_length)
            writer.writerow([ep_idx, step, ep_return, ep_length, time.time() - start_time])
            monitor.flush()
            tb.log({"rollout/ep_return": ep_return, "rollout/ep_length": ep_length}, step)
            obs, _ = env.reset()
            obs = obs.astype(np.float32)
            ep_return, ep_length = 0.0, 0

        if step >= args.learning_starts and step % args.update_every == 0:
            for _ in range(args.updates_per_step):
                metrics = agent.update()
            if metrics and step % args.log_interval == 0:
                tb.log(metrics, step)

        if step % args.log_interval == 0:
            mean_ret = float(np.mean(return_window)) if return_window else 0.0
            mean_len = float(np.mean(length_window)) if length_window else 0.0
            sps = step / max(time.time() - start_time, 1e-6)
            print(
                f"step={step:>7d}  ep={ep_idx:>5d}  "
                f"mean_return(100)={mean_ret:7.2f}  "
                f"mean_length(100)={mean_len:7.2f}  sps={sps:6.0f}"
            )
            tb.log({"rollout/mean_return_100": mean_ret, "rollout/mean_length_100": mean_len}, step)

    agent.save(log_dir / "final.pt")
    monitor.close()
    tb.close()
    print(f"Saved final SAC agent to {log_dir / 'final.pt'}")


if __name__ == "__main__":
    main()
