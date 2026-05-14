# Tetris-Gymnasium: PPO vs Discrete SAC

Сравнение PPO и Discrete SAC на задаче выживания в [Tetris-Gymnasium](https://github.com/Max-We/Tetris-Gymnasium).
Награда: `+1` за каждый шаг, `0` на терминальном (см. `SurvivalReward` в [src/env_utils.py](src/env_utils.py)).

Содержательное описание экспериментов, графики и выводы — в [report.md](report.md).

## Структура

```
src/
  env_utils.py     # обёртки среды
  sac_discrete.py  # Discrete SAC (Christodoulou, 2019)
  train_ppo.py     # обучение PPO (stable-baselines3)
  train_sac.py     # обучение Discrete SAC
  evaluate.py      # детерминированная оценка
  analyze.py       # агрегирование сидов и графики
configs/           # JSON-описания экспериментов для analyze.py
run_experiments.sh # запуск всех прогонов
```

## Установка

```bash
pip install -r requirements.txt
```

## Запуск

```bash
bash run_experiments.sh ppo   # E1_ppo + E3_ppo_n1, 3 сида
bash run_experiments.sh sac   # E1_sac + E2_sac_r098 + E2_sac_r02, 3 сида
```

Графики по сохранённым прогонам:

```bash
python src/analyze.py --config configs/E1_baseline.json     --out runs/E1_baseline.png
python src/analyze.py --config configs/E2_sac_ablation.json --out runs/E2_sac_ablation.png
python src/analyze.py --config configs/E3_ppo_envs.json     --out runs/E3_ppo_envs.png
```

Оценка обученной политики:

```bash
python src/evaluate.py --agent ppo --model runs/E1_ppo/seed_0/best/best_model.zip --episodes 20
python src/evaluate.py --agent sac --model runs/E1_sac/seed_0/final.pt            --episodes 20
```
