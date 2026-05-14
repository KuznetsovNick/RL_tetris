from __future__ import annotations

import argparse

import numpy as np

from env_utils import make_env


def evaluate(agent_kind: str, model_path: str, episodes: int, seed: int, render: bool):
    render_mode = "human" if render else None
    env = make_env(seed=seed, render_mode=render_mode)
    obs_dim = int(np.prod(env.observation_space.shape))
    n_actions = env.action_space.n

    if agent_kind == "ppo":
        from stable_baselines3 import PPO

        model = PPO.load(model_path, device="cpu")

        def act(o):
            a, _ = model.predict(o, deterministic=True)
            return int(a)

    elif agent_kind == "sac":
        from sac_discrete import DiscreteSAC

        agent = DiscreteSAC(obs_dim=obs_dim, n_actions=n_actions, device="cpu")
        agent.load(model_path)

        def act(o):
            return agent.select_action(o.astype(np.float32), deterministic=True)
    else:
        raise ValueError(agent_kind)

    lengths, returns = [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        ep_len, ep_ret = 0, 0.0
        while not done:
            action = act(obs)
            obs, r, terminated, truncated, _ = env.step(action)
            ep_len += 1
            ep_ret += float(r)
            done = terminated or truncated
        lengths.append(ep_len)
        returns.append(ep_ret)
        print(f"  episode {ep + 1:>3d}/{episodes}: length={ep_len}  return={ep_ret:.1f}")

    print(
        f"\n[{agent_kind}] mean length = {np.mean(lengths):.2f} ± {np.std(lengths):.2f}  "
        f"(min={np.min(lengths)}, max={np.max(lengths)})  episodes={episodes}"
    )
    return np.array(lengths)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--agent", choices=["ppo", "sac"], required=True)
    p.add_argument("--model", required=True, help="Path to model file (.zip for PPO, .pt for SAC)")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--render", action="store_true")
    args = p.parse_args()

    evaluate(args.agent, args.model, args.episodes, args.seed, args.render)


if __name__ == "__main__":
    main()
