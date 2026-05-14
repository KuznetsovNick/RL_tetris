#!/usr/bin/env bash
# Run the experiment plan in two parallel batches.
#
# Usage:
#   bash run_experiments.sh ppo    # in terminal A
#   bash run_experiments.sh sac    # in terminal B
#
# All runs use 250k env steps and 3 seeds.

set -e
STEPS=250000
SEEDS=(0 1 2)

cd "$(dirname "$0")"

run_ppo () {  # $1 = log_dir, $2 = n_envs, $3 = seed
  python3 -u src/train_ppo.py \
    --total-steps "$STEPS" \
    --num-envs "$2" \
    --seed "$3" \
    --log-dir "$1"
}

run_sac () {  # $1 = log_dir, $2 = ratio, $3 = seed
  python3 -u src/train_sac.py \
    --total-steps "$STEPS" \
    --learning-starts 2000 \
    --update-every 2 \
    --updates-per-step 1 \
    --target-entropy-ratio "$2" \
    --seed "$3" \
    --log-dir "$1"
}

phase="${1:-help}"

case "$phase" in
  ppo)
    # E1.PPO baseline (n_envs=8) + E3 ablation (n_envs=1)
    for s in "${SEEDS[@]}"; do
      echo "=== E1.PPO  n_envs=8  seed=$s ==="
      run_ppo "runs/E1_ppo/seed_$s" 8 "$s"
    done
    for s in "${SEEDS[@]}"; do
      echo "=== E3.PPO  n_envs=1  seed=$s ==="
      run_ppo "runs/E3_ppo_n1/seed_$s" 1 "$s"
    done
    ;;

  sac)
    # E1.SAC baseline (ratio=0.5) + E2 ablation (0.98, 0.2)
    for s in "${SEEDS[@]}"; do
      echo "=== E1.SAC  ratio=0.5   seed=$s ==="
      run_sac "runs/E1_sac/seed_$s" 0.5 "$s"
    done
    for s in "${SEEDS[@]}"; do
      echo "=== E2.SAC  ratio=0.98  seed=$s ==="
      run_sac "runs/E2_sac_r098/seed_$s" 0.98 "$s"
    done
    for s in "${SEEDS[@]}"; do
      echo "=== E2.SAC  ratio=0.2   seed=$s ==="
      run_sac "runs/E2_sac_r02/seed_$s" 0.2 "$s"
    done
    ;;

  *)
    echo "Usage: $0 {ppo|sac}"
    exit 1
    ;;
esac

echo "DONE: $phase"
