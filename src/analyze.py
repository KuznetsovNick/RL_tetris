from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _smooth(y: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(y) < window:
        return y
    kernel = np.ones(window) / window
    return np.convolve(y, kernel, mode="same")


def load_sac_seed(seed_dir: Path):
    csv_path = seed_dir / "monitor.csv"
    if not csv_path.exists():
        return np.array([]), np.array([])
    steps, lens = [], []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            steps.append(int(row["step"]))
            lens.append(int(row["length"]))
    return np.array(steps), np.array(lens)


def load_ppo_seed(seed_dir: Path, n_envs: int):
    rows = []
    for monitor_csv in sorted(seed_dir.glob("train_*/monitor.monitor.csv")):
        cum = 0
        with open(monitor_csv) as f:
            first = f.readline()
            if not first.startswith("#"):
                f.seek(0)
            reader = csv.DictReader(f)
            for row in reader:
                length = int(float(row["l"]))
                cum += length
                rows.append((cum, length))
    if not rows:
        return np.array([]), np.array([])
    rows.sort(key=lambda t: t[0])
    per_env_steps, lens = zip(*rows)
    return np.array(per_env_steps) * n_envs, np.array(lens)


def aggregate_seeds(per_seed, n_bins: int = 100):
    valid = [(s, l) for s, l in per_seed if s.size > 0]
    if not valid:
        return None
    max_step = min(s.max() for s, _ in valid)
    grid = np.linspace(0, max_step, n_bins + 1)
    centers = 0.5 * (grid[:-1] + grid[1:])
    matrix = []
    for steps, lens in valid:
        idx = np.digitize(steps, grid) - 1
        idx = np.clip(idx, 0, n_bins - 1)
        means = np.full(n_bins, np.nan)
        for b in range(n_bins):
            mask = idx == b
            if mask.any():
                means[b] = lens[mask].mean()
        last = np.nan
        for i in range(n_bins):
            if np.isnan(means[i]):
                means[i] = last
            else:
                last = means[i]
        matrix.append(means)
    matrix = np.array(matrix)
    mean = np.nanmean(matrix, axis=0)
    std = np.nanstd(matrix, axis=0)
    return centers, mean, std


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--config",
        required=True,
        help="JSON file describing experiments to plot",
    )
    p.add_argument("--out", default="runs/analysis.png")
    p.add_argument("--smooth", type=int, default=5)
    p.add_argument("--title", default="Tetris-Gymnasium: PPO vs Discrete SAC")
    args = p.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    fig, ax = plt.subplots(figsize=(10, 6))

    print(f"\n{'experiment':30s}  seeds  final mean±std  best seed mean")
    print("-" * 75)

    for entry in cfg:
        label = entry["label"]
        kind = entry["kind"]
        glob = entry["glob"]
        n_envs = entry.get("n_envs", 1)

        seed_dirs = sorted(Path().glob(glob))
        per_seed = []
        finals = []
        for sd in seed_dirs:
            if kind == "ppo":
                steps, lens = load_ppo_seed(sd, n_envs)
            else:
                steps, lens = load_sac_seed(sd)
            if lens.size:
                per_seed.append((steps, lens))
                finals.append(lens[-100:].mean() if lens.size >= 100 else lens.mean())

        if not per_seed:
            print(f"{label:30s}  (no data at {glob})")
            continue

        agg = aggregate_seeds(per_seed)
        if agg is None:
            continue
        centers, mean, std = agg
        mean_s = _smooth(mean, args.smooth)
        std_s = _smooth(std, args.smooth)
        line, = ax.plot(centers, mean_s, label=label, linewidth=2)
        ax.fill_between(centers, mean_s - std_s, mean_s + std_s, alpha=0.2, color=line.get_color())

        finals = np.array(finals)
        print(
            f"{label:30s}  {len(per_seed):>5d}  "
            f"{finals.mean():7.2f} ± {finals.std():6.2f}   {finals.max():7.2f}"
        )

    ax.set_xlabel("global environment steps")
    ax.set_ylabel("episode length (mean ± std across seeds)")
    ax.set_title(args.title)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    print(f"\nSaved plot to {out_path}")


if __name__ == "__main__":
    main()
