from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter


def _mlp(in_dim: int, hidden: Tuple[int, ...], out_dim: int) -> nn.Sequential:
    layers = []
    last = in_dim
    for h in hidden:
        layers += [nn.Linear(last, h), nn.ReLU()]
        last = h
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


class CategoricalPolicy(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden=(256, 256)):
        super().__init__()
        self.net = _mlp(obs_dim, hidden, n_actions)

    def forward(self, obs: torch.Tensor):
        logits = self.net(obs)
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        return probs, log_probs

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        probs, _ = self.forward(obs)
        if deterministic:
            return probs.argmax(dim=-1)
        return torch.distributions.Categorical(probs=probs).sample()


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden=(256, 256)):
        super().__init__()
        self.net = _mlp(obs_dim, hidden, n_actions)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


@dataclass
class ReplayBuffer:
    capacity: int
    obs_dim: int

    def __post_init__(self):
        self.obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity,), dtype=np.int64)
        self.rewards = np.zeros((self.capacity,), dtype=np.float32)
        self.dones = np.zeros((self.capacity,), dtype=np.float32)
        self.idx = 0
        self.size = 0

    def add(self, o, a, r, no, d):
        i = self.idx
        self.obs[i] = o
        self.next_obs[i] = no
        self.actions[i] = a
        self.rewards[i] = r
        self.dones[i] = float(d)
        self.idx = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            self.obs[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_obs[idx],
            self.dones[idx],
        )


class DiscreteSAC:
    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        device: str = "cpu",
        gamma: float = 0.99,
        tau: float = 0.005,
        lr: float = 3e-4,
        alpha_lr: float = 3e-4,
        hidden=(256, 256),
        target_entropy_ratio: float = 0.98,
        buffer_size: int = 200_000,
        batch_size: int = 256,
        seed: int = 0,
    ):
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        self.device = torch.device(device)
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.n_actions = n_actions

        self.policy = CategoricalPolicy(obs_dim, n_actions, hidden).to(self.device)
        self.q1 = QNetwork(obs_dim, n_actions, hidden).to(self.device)
        self.q2 = QNetwork(obs_dim, n_actions, hidden).to(self.device)
        self.q1_target = QNetwork(obs_dim, n_actions, hidden).to(self.device)
        self.q2_target = QNetwork(obs_dim, n_actions, hidden).to(self.device)
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())
        for p in self.q1_target.parameters():
            p.requires_grad = False
        for p in self.q2_target.parameters():
            p.requires_grad = False

        self.policy_opt = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.q1_opt = torch.optim.Adam(self.q1.parameters(), lr=lr)
        self.q2_opt = torch.optim.Adam(self.q2.parameters(), lr=lr)

        self.target_entropy = -target_entropy_ratio * math.log(1.0 / n_actions)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=alpha_lr)

        self.buffer = ReplayBuffer(buffer_size, obs_dim)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def _to_tensor(self, x, dtype=torch.float32):
        return torch.as_tensor(x, dtype=dtype, device=self.device)

    @torch.no_grad()
    def select_action(self, obs: np.ndarray, deterministic: bool = False) -> int:
        o = self._to_tensor(obs).unsqueeze(0)
        a = self.policy.act(o, deterministic=deterministic)
        return int(a.item())

    def update(self) -> dict:
        if self.buffer.size < self.batch_size:
            return {}

        obs, act, rew, next_obs, done = self.buffer.sample(self.batch_size)
        obs_t = self._to_tensor(obs)
        next_obs_t = self._to_tensor(next_obs)
        act_t = self._to_tensor(act, dtype=torch.long).unsqueeze(-1)
        rew_t = self._to_tensor(rew).unsqueeze(-1)
        done_t = self._to_tensor(done).unsqueeze(-1)

        with torch.no_grad():
            next_probs, next_log_probs = self.policy(next_obs_t)
            q1_next = self.q1_target(next_obs_t)
            q2_next = self.q2_target(next_obs_t)
            q_next = torch.min(q1_next, q2_next)
            v_next = (next_probs * (q_next - self.alpha * next_log_probs)).sum(
                dim=-1, keepdim=True
            )
            target = rew_t + self.gamma * (1.0 - done_t) * v_next

        q1_pred = self.q1(obs_t).gather(1, act_t)
        q2_pred = self.q2(obs_t).gather(1, act_t)
        q1_loss = F.mse_loss(q1_pred, target)
        q2_loss = F.mse_loss(q2_pred, target)

        self.q1_opt.zero_grad(set_to_none=True)
        q1_loss.backward()
        self.q1_opt.step()

        self.q2_opt.zero_grad(set_to_none=True)
        q2_loss.backward()
        self.q2_opt.step()

        probs, log_probs = self.policy(obs_t)
        with torch.no_grad():
            q1_v = self.q1(obs_t)
            q2_v = self.q2(obs_t)
            q_v = torch.min(q1_v, q2_v)
        policy_loss = (probs * (self.alpha.detach() * log_probs - q_v)).sum(dim=-1).mean()

        self.policy_opt.zero_grad(set_to_none=True)
        policy_loss.backward()
        self.policy_opt.step()

        with torch.no_grad():
            entropy = -(probs * log_probs).sum(dim=-1)
        alpha_loss = -(self.log_alpha * (self.target_entropy - entropy).detach()).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()

        with torch.no_grad():
            for p, tp in zip(self.q1.parameters(), self.q1_target.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
            for p, tp in zip(self.q2.parameters(), self.q2_target.parameters()):
                tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)

        return {
            "loss/q1": float(q1_loss.item()),
            "loss/q2": float(q2_loss.item()),
            "loss/policy": float(policy_loss.item()),
            "loss/alpha": float(alpha_loss.item()),
            "alpha": float(self.alpha.item()),
            "entropy": float(entropy.mean().item()),
        }

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "policy": self.policy.state_dict(),
                "q1": self.q1.state_dict(),
                "q2": self.q2.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu(),
            },
            path,
        )

    def load(self, path: str | Path):
        ckpt = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(ckpt["policy"])
        self.q1.load_state_dict(ckpt["q1"])
        self.q2.load_state_dict(ckpt["q2"])
        self.q1_target.load_state_dict(ckpt["q1"])
        self.q2_target.load_state_dict(ckpt["q2"])
        with torch.no_grad():
            self.log_alpha.copy_(ckpt["log_alpha"].to(self.device))


class TBLogger:
    def __init__(self, log_dir: str | Path):
        self.writer = SummaryWriter(log_dir=str(log_dir))

    def log(self, metrics: dict, step: int):
        for k, v in metrics.items():
            self.writer.add_scalar(k, v, step)

    def close(self):
        self.writer.close()
